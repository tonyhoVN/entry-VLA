#!/usr/bin/env python3
"""Add the frozen F2G-Pose shape feature (entry_vla.models.f2g_embed) to a RoboTwin entry cache, in a copy of it.

For every sample: the cached detection box of --camera (default head, the cross-view anchor) is segmented again with
SAM 2.1 (same box -> same mask as when the cache was built; the stored mask_px is checked), and F2G-Pose embeds that
single view (frame-0 RGB, metric depth, K, mask) into its 1024-d global feature. The F2G pose/size/completed-shape
heads are evaluated once for diagnostics only (f2g_* keys); they are not entry-model inputs.

The source cache is copied to --out first (npz + index.json); only the copy is modified. Train on it with
  train_entry_diffusion.py --cache <out> --point-encoder f2g
--frame object: the same encoder on the same head-view points and pixels, but with the points in the object frame of
the cached F2G pose (p_O = R_COᵀ (p_cam - t_CO)); source = the object-frame cache (build_object_frame_cache.py), so the
feature, the cloud and the targets share one frame. The camera-frame feature is kept as geo_feat_camera.

  python scripts/entry_model/embed_f2g_features.py --config configs/entry_model/robotwin_place_mug_cardbox_f2g.yaml
  ... --dry-run    # check the source cache, frame-0 files, boxes and weight paths; no models
"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.utils.cli_config import apply_yaml_defaults  # noqa: E402

FRAME0 = "{root}/{task}/{episode}/frame0_rgbd.npz"


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML; its geo: section sets defaults")
    ap.add_argument("--source", default="data/entry_train/robotwin_place_mug_cardbox_s2gt", help="cache to copy")
    ap.add_argument("--out", default="data/entry_train/robotwin_place_mug_cardbox_s2gt_f2g")
    ap.add_argument("--camera", default="head", help="single view F2G embeds (its cached detection box)")
    ap.add_argument("--repo", default="ext/F2G-Pose")
    ap.add_argument("--checkpoint", default="ext/F2G-Pose/weights/f2g-pose.pt")
    ap.add_argument("--radio-repository", default="ext/RADIO")
    ap.add_argument("--radio-checkpoint", default="ext/F2G-Pose/weights/radio-v2.5-l_half.pth.tar")
    ap.add_argument("--segmenter", default=None, help="default: the source cache's detector segmenter")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0, help="F2G point sampling seed")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = all (small values for a smoke test)")
    ap.add_argument("--frame", default="camera", choices=["camera", "object"],
                    help="camera: F2G's own input (camera frame minus median); object: the same points in the object "
                         "frame of the cached F2G pose (f2g_R_cam_obj, f2g_t_cam_obj_m; e.g. the _objf cache)")
    ap.add_argument("--force", action="store_true", help="re-embed samples that already have geo_feat")
    ap.add_argument("--dry-run", action="store_true")
    apply_yaml_defaults(ap, "geo")
    return ap


def head_box(z, camera):
    d = json.loads(str(z["detections"])).get(camera)
    return None if not isinstance(d, dict) else d


def main():
    a = build_parser().parse_args()
    src_index = json.load(open(os.path.join(a.source, "index.json")))
    eps = src_index["episodes"][:a.max_samples or None]
    seg_name = a.segmenter or src_index["detector"]["segmenter"]
    frame0 = [FRAME0.format(root=src_index["frame0"], task=e["task"], episode=e["episode"]) for e in eps]
    boxes = [head_box(np.load(os.path.join(a.source, e["file"])), a.camera) for e in eps]
    paths = {k: getattr(a, k) for k in ("repo", "checkpoint", "radio_repository", "radio_checkpoint")}
    check = {"samples": len(eps), "missing_frame0": sorted({f for f in frame0 if not os.path.exists(f)}),
             "no_box_on_camera": [e["file"] for e, b in zip(eps, boxes) if b is None],
             "paths_missing": [f"{k}={v}" for k, v in paths.items() if not os.path.exists(v)],
             "segmenter": seg_name, "camera": a.camera, "source": a.source, "out": a.out}
    if a.dry_run:
        print(json.dumps({"dry_run": True, **check}, indent=1))
        return
    if check["missing_frame0"] or check["paths_missing"]:
        raise SystemExit(json.dumps(check))
    if os.path.abspath(a.out) == os.path.abspath(a.source):
        raise SystemExit("--out must differ from --source (the source cache is never modified)")
    if not os.path.exists(os.path.join(a.out, "index.json")):
        shutil.copytree(a.source, a.out, dirs_exist_ok=True)

    from entry_vla.data.robotwin_entry import load_frame0
    from entry_vla.models.f2g_embed import F2GEmbedder
    from entry_vla.perception.segmentation import make_segmenter
    emb = F2GEmbedder(a.repo, a.checkpoint, a.radio_repository, a.radio_checkpoint, device=a.device, seed=a.seed)
    seg = make_segmenter(seg_name, a.device)
    index = json.load(open(os.path.join(a.out, "index.json")))
    t0, failures, times, views = time.time(), [], [], {}
    for i, (e, f0, box) in enumerate(zip(eps, frame0, boxes)):
        path = os.path.join(a.out, e["file"])
        z = dict(np.load(path))
        if "geo_feat" in z and str(z.get("geo_frame", "camera")) == a.frame and not a.force:
            continue
        if a.frame == "object" and "f2g_R_cam_obj" not in z:
            raise SystemExit(f"{e['file']}: --frame object needs the cached F2G pose (run --frame camera first)")
        if box is None:
            failures.append({"file": e["file"], "reason": f"no {a.camera} detection in the cache"})
            continue
        if f0 not in views:
            views = {f0: load_frame0(f0)}
        v = views[f0][a.camera]
        t1 = time.perf_counter()
        mask = np.asarray(seg.segment(v.rgb, np.asarray(box["bbox_xyxy"])), bool)
        T_CO = None
        if a.frame == "object":                       # the cached pose: the same frame as the cache's targets
            T_CO = np.eye(4)
            T_CO[:3, :3], T_CO[:3, 3] = z["f2g_R_cam_obj"], z["f2g_t_cam_obj_m"]
        try:
            out = emb.embed(v.rgb, np.where(v.valid, v.depth_m, 0.0), v.K, mask & v.valid,
                            diagnostics=a.frame == "camera", T_CO=T_CO)
        except ValueError as err:
            failures.append({"file": e["file"], "reason": str(err)})
            print(f"[{i + 1}/{len(eps)}] {e['file']} F2G failed: {err}", flush=True)
            continue
        times.append(time.perf_counter() - t1)
        z.update(geo_model=np.array(emb.provenance["model"]), geo_camera=np.array(a.camera),
                 geo_mask_px=np.int32(mask.sum()), geo_frame=np.array(a.frame))
        if a.frame == "camera":
            z.update(geo_feat=out["feature"].astype(np.float32), f2g_size_m=out["size_m"],
                     f2g_R_cam_obj=out["R_cam_obj"], f2g_t_cam_obj_m=out["t_cam_obj_m"],
                     f2g_shape_cam_m=out["shape_cam_m"], f2g_observed_center_cam_m=out["observed_center_cam_m"])
        else:
            z.update(geo_feat=out["feature_object"].astype(np.float32),
                     geo_feat_camera=out["feature"].astype(np.float32))
        np.savez_compressed(path + ".tmp.npz", **z)
        os.replace(path + ".tmp.npz", path)
        f = z["geo_feat"]
        print(f"[{i + 1}/{len(eps)}] {e['file']} {e['object']!r:28.28s} mask {int(mask.sum())} px "
              f"(cache {box['mask_px']}) {a.frame}-frame feature |f| {float(np.linalg.norm(f)):.1f}"
              + (f", F2G size {np.round(out['size_m'], 3).tolist()} m" if a.frame == "camera" else
                 f", cos to camera-frame feature {float(f @ out['feature'] / np.linalg.norm(f) / np.linalg.norm(out['feature'])):.3f}")
              + f", {times[-1]:.2f}s", flush=True)
    rel = lambda p: os.path.relpath(p) if not os.path.isabs(p) else p  # noqa: E731
    index["geo"] = {**emb.provenance, "camera": a.camera, "segmenter": seg_name, "seed": a.seed, "frame": a.frame,
                    "repo": rel(a.repo), "checkpoint_path": rel(a.checkpoint),
                    "radio_repository": rel(a.radio_repository), "radio_checkpoint_path": rel(a.radio_checkpoint),
                    "source_cache": a.source, "failures": failures,
                    "embed_s_median": round(float(np.median(times)), 3) if times else None,
                    "note": "single view (the cross-view anchor camera); diagnostics f2g_* never feed the model"}
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=1)
    print(json.dumps({"embedded": len(times), "failures": failures, "median_s": index["geo"]["embed_s_median"],
                      "elapsed_s": round(time.time() - t0, 1), "out": a.out}))


if __name__ == "__main__":
    main()

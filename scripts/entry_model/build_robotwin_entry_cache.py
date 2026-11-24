#!/usr/bin/env python3
"""Build the entry-pose diffusion cache from RoboTwin skill libraries (entry_vla.data.robotwin_entry).

One npz per single-arm library skill (frame-0 object cloud from Qwen3-VL + SAM 2.1 masks, views merged; crops;
text "<arm> arm: <VLA instruction>"; entry TCP target in the canonical object frame) + index.json with an
episode-level split (--val-episodes / --test-episodes: RoboTwin episode indices = scene seeds). The index is read by
scripts/entry_model/embed_vlm_features.py and train_entry_diffusion.py; each sample's "group" is task/kind/arm.

  python scripts/entry_model/build_robotwin_entry_cache.py --config configs/entry_model/robotwin_place_mug_cardbox.yaml
  ... --dry-run          # list skills, entry frames, splits and missing inputs; no models, images or writes
"""

import argparse
import collections
import json
import os
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.data.robotwin_entry import (DETECTORS, UNAVAILABLE, episode_split, list_skill_entries,  # noqa: E402
                                           load_frame0, make_grounder, skill_sample)
from entry_vla.utils.cli_config import apply_yaml_defaults  # noqa: E402


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML; its cache: section sets defaults")
    ap.add_argument("--task", default="place_mug_cardbox")
    ap.add_argument("--libraries", default="data/entry_process/fr3duo_soft/skill_library_s2gt")
    ap.add_argument("--tag", default="qwen38_skill_v1", help="library tag, or a comma list (one sample per tag)")
    ap.add_argument("--states", default="data/entry_process/fr3duo_soft/robotwin_states")
    ap.add_argument("--frame0", default="data/entry_process/fr3duo_soft/robotwin_frame0_rgbd")
    ap.add_argument("--cache", default="data/entry_train/robotwin_place_mug_cardbox_s2gt")
    ap.add_argument("--frame-rule", default="library_entry",
                    choices=["library_entry", "pre_contact_stop", "first_vla_frame"])
    ap.add_argument("--labels", nargs="+", default=["grounded", "accepted", "needs_review"])
    ap.add_argument("--kinds", nargs="*", default=None, help="skill kinds to keep (default all single-arm kinds)")
    ap.add_argument("--val-episodes", type=int, nargs="*", default=[14, 16, 18])
    ap.add_argument("--test-episodes", type=int, nargs="*", default=[11, 13, 17])
    ap.add_argument("--cloud-cams", nargs="+", default=["head", "left_wrist", "right_wrist"])
    ap.add_argument("--crop-cams", nargs="+", default=["head", "skill_wrist"])
    ap.add_argument("--text-template", default="{arm} arm: {instruction}")
    ap.add_argument("--grounding-template", default="move the gripper to the {object}")
    ap.add_argument("--anchor-cam", default="head", help="cross-view check anchor ('' = off)")
    ap.add_argument("--max-anchor-dist-m", type=float, default=0.05,
                    help="reject a camera's detection whose 3D mask centroid lies farther than this outside the anchor cloud's box")
    ap.add_argument("--n-points", type=int, default=2048)
    ap.add_argument("--crop-size", type=int, default=224)
    ap.add_argument("--voxel-m", type=float, default=0.005)
    ap.add_argument("--detector", default="qwen_sam", choices=list(DETECTORS),
                    help="qwen_sam: local Qwen3-VL (--vlm) boxes; qwen38_sam: boxes from a vLLM server (--server-*); "
                         "SAM 2.1 masks in both. Crop/text features stay on the embed model either way")
    ap.add_argument("--vlm", default="Qwen/Qwen3-VL-4B-Instruct", help="qwen_sam detector model")
    ap.add_argument("--server-url", default="http://localhost:8000/v1", help="qwen38_sam: vLLM OpenAI-compatible URL")
    ap.add_argument("--server-model", default=None, help="qwen38_sam: served model id (default: ask the server)")
    ap.add_argument("--box-scale", default="norm1000", choices=["norm1000", "pixel"],
                    help="qwen38_sam: bbox_2d convention of the served model (checked on frame-0 images)")
    ap.add_argument("--server-timeout", type=float, default=120.0)
    ap.add_argument("--server-max-tokens", type=int, default=512)
    ap.add_argument("--server-extra-body", default='{"chat_template_kwargs": {"enable_thinking": false}}',
                    help="qwen38_sam: JSON merged into each request")
    ap.add_argument("--segmenter", default="sam2.1")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = all (small values for a smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    apply_yaml_defaults(ap, "cache")
    return ap


def detector_entry(a, grounder=None):
    """index.json "detector" settings that make_grounder() and predict_robotwin_entry.py rebuild the detector from."""
    if a.detector == "qwen_sam":
        return {"kind": "qwen_sam", "name": "qwen3vl_sam2.1_frame0", "vlm": a.vlm}
    server = {"base_url": a.server_url, "model": getattr(grounder, "model", None) or a.server_model,
              "box_scale": a.box_scale, "timeout": a.server_timeout, "max_tokens": a.server_max_tokens,
              "seed": a.seed, "extra_body": json.loads(a.server_extra_body)}
    return {"kind": "qwen38_sam", "name": "qwen38_server_sam2.1_frame0", "vlm": None, "server": server}


def latency_summary(entries):
    """Per-camera detector call time (s) over the cached samples: median / p90 / max / n."""
    by_cam = collections.defaultdict(list)
    for e in entries:
        for cam, t in (e.get("locate_s") or {}).items():
            by_cam[cam].append(t)
    allt = [t for v in by_cam.values() for t in v]
    stat = lambda v: {"median": round(float(np.median(v)), 3), "p90": round(float(np.percentile(v, 90)), 3),  # noqa: E731
                      "max": round(float(np.max(v)), 3), "n": len(v)}
    return {"per_camera": {c: stat(v) for c, v in by_cam.items()}, "all": stat(allt)} if allt else {}


def arm_counts(rows):
    """{split: {arm: number of episodes}} (an episode's arm = the arms of its samples)."""
    eps = {(r["split"], r["episode"], r["arm"]) for r in rows}
    return {s: dict(collections.Counter(a for s2, _, a in eps if s2 == s)) for s in ("train", "val", "test")}


def build(a, grounder=None, segmenter=None):
    rows, skipped = list_skill_entries(a.libraries, a.states, a.frame0, a.task, a.tag, a.frame_rule, a.labels, a.kinds)
    if a.max_samples:
        rows = rows[:a.max_samples]
    for r in rows:
        r["split"] = episode_split(r["episode_index"], a.val_episodes, a.test_episodes)
        r["group"] = f"{r['task']}/{r['kind']}/{r['arm']}"
    summary = {"samples": len(rows), "skipped": len(skipped),
               "split": dict(collections.Counter(r["split"] for r in rows)),
               "group": dict(collections.Counter(r["group"] for r in rows)),
               "episodes": dict(collections.Counter(r["split"] for r in {(r["episode"], r["split"]): r for r in rows}.values())),
               "arms_by_split": arm_counts(rows),
               "missing_frame0": sorted({r["episode"] for r in rows if not os.path.exists(r["frame0"])}),
               "frame_rule": dict(collections.Counter(r["frame_rule"] for r in rows)),
               "detector": detector_entry(a),
               "unavailable": UNAVAILABLE}
    if a.dry_run:
        for r in rows:
            print(f"{r['split']:5s} {r['episode']} {r['skill_id']:>4s} {r['arm']:5s} {r['skill']:8s} {r['kind']:6s} "
                  f"frame {r['entry_frame']:4d} ({r['frame_rule']}) {r['object_role']}={r['object']!r}")
        for s in skipped:
            print("skip", json.dumps(s))
        print(json.dumps(summary, indent=1))
        return summary
    index = {"format": "entry_vla.entry_diffusion_cache/1", "source": "robotwin_skill_library", "task": a.task,
             "libraries": a.libraries, "tag": a.tag, "states": a.states, "frame0": a.frame0,
             "label": {"frame_rule": a.frame_rule, "labels": a.labels, "pose": "measured TCP at the skill entry frame",
                       "quaternion_order_in_states": "wxyz"},
             "detector": detector_entry(a, grounder) | {"segmenter": a.segmenter,
                          "cloud_cams": a.cloud_cams, "crop_cams": a.crop_cams, "cloud_filter": "voxel",
                          "voxel_m": a.voxel_m, "views": "merged, not filtered", "grounding_template": a.grounding_template,
                          "anchor_cam": a.anchor_cam or None, "max_anchor_dist_m": a.max_anchor_dist_m},
             "text_template": a.text_template, "unavailable": UNAVAILABLE, "depth": "simulator render (RGB-D)",
             "split_rule": {"by": "episode", "val": a.val_episodes, "test": a.test_episodes},
             "params": {"n_points": a.n_points, "crop_size": a.crop_size}, "episodes": [], "skipped": list(skipped)}
    t0, cached_views = time.time(), {}
    for i, r in enumerate(rows):
        # several library tags (entry-radius variants): one file per (episode, skill, tag); a single tag keeps the
        # old file names so existing caches stay valid
        sfx = f"_{r['library_tag']}" if "," in a.tag else ""
        rel = os.path.join(a.task, f"{r['episode']}_{r['skill_id']}_{r['arm']}{sfx}.npz")
        path = os.path.join(a.cache, rel)
        if a.force or not os.path.exists(path):
            if not os.path.exists(r["frame0"]):
                index["skipped"].append({"episode": r["episode"], "skill_id": r["skill_id"], "reason": f"no {r['frame0']}"})
                continue
            if r["frame0"] not in cached_views:
                cached_views = {r["frame0"]: load_frame0(r["frame0"])}
            sd = zlib.crc32(f"{r['task']}/{r['episode']}/{r['skill_id']}/{a.seed}".encode())
            s = skill_sample(r, cached_views[r["frame0"]], grounder, segmenter, a.cloud_cams, a.crop_cams,
                             text_template=a.text_template, grounding_template=a.grounding_template,
                             n_points=a.n_points, crop_size=a.crop_size, voxel_m=a.voxel_m, seed=sd,
                             anchor_cam=a.anchor_cam or None, max_anchor_dist_m=a.max_anchor_dist_m)
            if s is None:
                index["skipped"].append({"episode": r["episode"], "skill_id": r["skill_id"],
                                         "reason": f"{r['object']!r} not detected, or no depth in its masks, at frame 0"})
                print(f"[{i + 1}/{len(rows)}] skip {rel} (not detected)", flush=True)
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez_compressed(path + ".tmp.npz", **s)
            os.replace(path + ".tmp.npz", path)
        z = np.load(path)
        dz = json.loads(str(z["detections"]))
        rejected = {c: d["rejected"] for c, d in dz.items() if isinstance(d, dict) and d.get("rejected")}
        missed = [c for c, d in dz.items() if d is None]
        if rejected or missed or "anchor_missing" in dz:
            index.setdefault("detection_failures", []).append(
                {"episode": r["episode"], "skill_id": r["skill_id"], "object": r["object"], "not_detected": missed,
                 "rejected": rejected, "anchor_missing": dz.get("anchor_missing")})
        index["episodes"].append({k: r[k] for k in ("task", "episode", "episode_index", "skill_id", "skill", "kind",
                                                    "arm", "object", "object_role", "entry_frame", "frame_rule",
                                                    "label", "split", "group", "library_tag")}
                                 | {"file": rel, "crop_cams": z["crop_cams"].tolist(),
                                    "locate_s": dz.get("locate_s")})
        print(f"[{i + 1}/{len(rows)}] {r['split']:5s} {rel} crops {z['crop_cams'].tolist()} "
              f"pts {int(z['n_obj_points_raw'])} |p_C| {float(np.linalg.norm(z['tgt_pos_C'])):.3f} m", flush=True)
    E = index["episodes"]
    index["sample_counts"] = {s: sum(e["split"] == s for e in E) for s in ("train", "val", "test")}
    index["episode_counts"] = {s: len({e["episode"] for e in E if e["split"] == s}) for s in ("train", "val", "test")}
    index["arms_by_split"] = arm_counts([e for e in E])
    index["detector_latency_s"] = latency_summary(E)   # samples cached by an earlier run carry their own timings
    os.makedirs(a.cache, exist_ok=True)
    json.dump(index, open(os.path.join(a.cache, "index.json"), "w"), indent=1)
    print(f"samples {index['sample_counts']}, episodes {index['episode_counts']}, arms {index['arms_by_split']}, {len(index['skipped'])} skipped, "
          f"{len(index.get('detection_failures', []))} samples with a missed/rejected camera, "
          f"detector call {index['detector_latency_s'].get('all')}, {time.time() - t0:.0f}s")
    return index


def main():
    a = build_parser().parse_args()
    grounder = segmenter = None
    if not a.dry_run:
        from entry_vla.perception.segmentation import make_segmenter
        det = detector_entry(a)
        if det["kind"] == "qwen38_sam" and det["server"]["model"] is None:
            det["server"].pop("model")
        grounder, segmenter = make_grounder(det, a.device), make_segmenter(a.segmenter, a.device)
    build(a, grounder, segmenter)


if __name__ == "__main__":
    main()

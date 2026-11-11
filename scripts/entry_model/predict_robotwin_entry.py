#!/usr/bin/env python3
"""Predict the entry pose of one skill in a RoboTwin scene from frame 0 only, with a model trained on
scripts/entry_model/build_robotwin_entry_cache.py data.

Inputs: frame-0 RGB-D (frame0_rgbd.npz from render_robotwin_frame0_rgbd.py at training time; the live simulator
observation at deployment), the arm, the skill's VLA instruction and its entry object name (grasp: the object; place:
the target). The detector settings, text template and camera lists are read from the training cache index, so they
match training. Pipeline: Qwen3-VL box + SAM 2.1 mask per camera -> merged object cloud (not filtered) + crops ->
frozen Qwen3-VL features (standardised with the checkpoint's training statistics) -> K DDIM samples -> ranked by
medoid score; world-frame candidates (quaternion xyzw) for the planner, medoid first.
Object-frame checkpoints (cache index "pose_frame": f2g_object, build_object_frame_cache.py): F2G-Pose estimates
T_WO from the geo camera, the cloud is moved into that frame, and the samples are mapped back with T_WO.

  python scripts/entry_model/predict_robotwin_entry.py --config configs/entry_model/robotwin_place_mug_cardbox.yaml \\
      --frame0 data/entry_process/fr3duo_soft/robotwin_frame0_rgbd/place_mug_cardbox/episode_0000017/frame0_rgbd.npz \\
      --arm right --skill pick_up --instruction "pick up the blue mug" --object "blue mug" --out runs/entry_pred/ep17_S1.json
  ... --dry-run    # check the checkpoint / cache paths and the camera lists; no model
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.utils.cli_config import apply_yaml_defaults  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML; its predict: section sets defaults")
    ap.add_argument("--ckpt", default="runs/entry_diffusion/robotwin_place_mug_cardbox_s2gt/best.pt")
    ap.add_argument("--frame0", required=True)
    ap.add_argument("--arm", required=True, choices=["left", "right"])
    ap.add_argument("--skill", required=True, help="library skill name, e.g. pick_up, place")
    ap.add_argument("--instruction", required=True, help="the skill's VLA instruction")
    ap.add_argument("--object", required=True, help="entry object: the grasped object, or the place target")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--ddim-steps", type=int, default=None)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refine-pose", choices=["auto", "always", "never"], default="auto",
                    help="F2G pose yaw/size fit to the object cloud: auto = as the checkpoint's cache was built; "
                         "always = for every entry object with an elongated footprint (fixes 90 deg swaps of a box "
                         "even if training used raw F2G poses); never = raw F2G pose")
    ap.add_argument("--dry-run", action="store_true")
    apply_yaml_defaults(ap, "predict")
    a = ap.parse_args()
    if not 1 <= a.samples <= 256 or not 1 <= a.top <= a.samples:
        raise SystemExit("need 1 <= --top <= --samples <= 256")
    from entry_vla.data.robotwin_entry import (load_frame0, make_grounder, model_text, resolve_cameras, skill_sample,
                                               text_template_of)
    from entry_vla.evaluation.entry_pose_eval import ranked_candidates
    import torch

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False) if os.path.exists(a.ckpt) else None
    if ck is None:
        if a.dry_run:
            print(json.dumps({"dry_run": True, "ckpt": f"missing: {a.ckpt}", "frame0_exists": os.path.exists(a.frame0)}))
            return
        raise SystemExit(f"missing checkpoint {a.ckpt}")
    targs, fn = ck["args"], ck["feat_norm"]
    index = json.load(open(os.path.join(targs["cache"], "index.json")))
    if index.get("source") != "robotwin_skill_library":
        raise SystemExit(f"{a.ckpt} was not trained on a RoboTwin skill-library cache")
    det = index["detector"]
    text_template = text_template_of(ck, index)          # the template this checkpoint was trained with (arm or not)
    row = {"arm": a.arm, "skill": a.skill, "vla_instruction": a.instruction, "object": a.object, "kind": None,
           "entry_frame": -1, "frame_rule": "prediction", "grip_open": np.nan, "skill_id": "query",
           "object_role": None, "T_WE": np.eye(4)}
    views = load_frame0(a.frame0) if os.path.exists(a.frame0) else None
    if a.dry_run:
        cams = {k: resolve_cameras(det[k], a.arm, views) for k in ("cloud_cams", "crop_cams")} if views else "no frame0"
        print(json.dumps({"dry_run": True, "ckpt_step": ck["step"], "cache": targs["cache"], "cameras": cams,
                          "detector": {k: det.get(k) for k in ("kind", "name", "vlm", "server")},
                          "feature_model": index["vlm"]["model_id"], "text": model_text(row, text_template), "text_template": text_template,
                          "point_encoder": ck["config"].get("point_encoder", "pointnet"),
                          "geo": {k: index.get("geo", {}).get(k) for k in ("camera", "checkpoint_path", "radio_checkpoint_path")}
                          if index.get("geo") else None, "pose_frame": index.get("pose_frame")}))
        return
    from entry_vla.models.entry_diffusion import EntryDiffusion, EntryDiffusionConfig
    from entry_vla.models.vlm_features import VLMFeatures
    from entry_vla.perception.segmentation import make_segmenter

    t0 = time.time()
    feat_id = index["vlm"]["model_id"]                    # frozen crop/text feature model the checkpoint expects
    grounder = make_grounder(det, a.device)
    segmenter = make_segmenter(det["segmenter"], a.device)
    s = skill_sample(row, views, grounder, segmenter, det["cloud_cams"], det["crop_cams"],
                     text_template=text_template, grounding_template=det["grounding_template"],
                     n_points=index["params"]["n_points"], crop_size=index["params"]["crop_size"],
                     voxel_m=det["voxel_m"], seed=a.seed, anchor_cam=det.get("anchor_cam"),
                     max_anchor_dist_m=det.get("max_anchor_dist_m", 0.05))
    if s is None:
        raise SystemExit(f"{a.object!r} not detected (or no depth in its masks) at frame 0")
    if det.get("kind", "qwen_sam") == "qwen_sam" and det["vlm"] == feat_id:
        vlm = VLMFeatures(grounder.model, grounder.processor, a.device)     # same frozen Qwen3-VL weights
    else:                                                                  # e.g. qwen38_sam: detector is a server
        vlm = VLMFeatures.load(feat_id, a.device)
    text = (vlm.text(str(s["instruction"])) - fn["mu_t"]) / fn["sd_t"]
    cf = vlm.crops(list(s["crops"]))[:targs["max_views"]]
    crop_feat = np.zeros((targs["max_views"], cf.shape[1]), np.float32)
    crop_feat[:len(cf)] = (cf - fn["mu_v"]) / fn["sd_v"]
    mask = np.arange(targs["max_views"]) < len(cf)
    point_encoder = ck["config"].get("point_encoder", "pointnet")
    pose_frame = index.get("pose_frame")                 # None: centroid frame | f2g_object: F2G object pose frame
    obj_points, geo_info, T_WO, f2g = s["obj_points"].copy(), None, None, None
    if point_encoder != "pointnet" or pose_frame:        # frozen F2G-Pose on the geo camera's view
        from entry_vla.models.f2g_embed import embedder_from_index
        geo = index["geo"]
        d = json.loads(str(s["detections"])).get(geo["camera"])
        if not isinstance(d, dict) or d.get("rejected"):
            raise SystemExit(f"no usable {geo['camera']} detection of {a.object!r} for F2G-Pose")
        v = views[geo["camera"]]
        gmask = np.asarray(segmenter.segment(v.rgb, np.asarray(d["bbox_xyxy"])), bool) & v.valid
        embedder = embedder_from_index(geo, a.device)
        f2g = embedder.embed(v.rgb, np.where(v.valid, v.depth_m, 0.0), v.K, gmask)
        geo_info = {"camera": geo["camera"], "mask_px": int(gmask.sum()), "f2g_size_m": f2g["size_m"].round(4).tolist()}
        if pose_frame:
            from entry_vla.data.object_frame import POSE_FRAME_KIND, T_WO_from_camera, points_to_object
            if pose_frame["kind"] != POSE_FRAME_KIND or pose_frame["camera"] != geo["camera"]:
                raise SystemExit(f"unsupported pose frame {pose_frame}")
            T_WO = T_WO_from_camera(views[pose_frame["camera"]].T_WC, f2g["R_cam_obj"], f2g["t_cam_obj_m"])
            from entry_vla.perception.skill_decompose import SKILLS        # same rule as robotwin_entry.entry_object
            role = "target" if SKILLS.get(a.skill, {}).get("kind") == "place" else "object"
            as_trained = bool(pose_frame.get("refine")) and role in (pose_frame.get("refine_roles") or [])
            refine = {"auto": as_trained, "always": True, "never": False}[a.refine_pose]
            geo_info["refine_pose"] = a.refine_pose
            geo_info["refine_as_trained"] = as_trained
            if refine:
                # rotate F2G's pose about its up axis so its long side lies along the cloud's long side and re-fit
                # centre and size to the cloud (a box whose long and short sides F2G swapped is turned 90 deg)
                from entry_vla.data.object_frame import refine_yaw_with_cloud
                T_WO, size_fit, info = refine_yaw_with_cloud(T_WO, f2g["size_m"], obj_points[:, :3] + s["centroid"])
                geo_info["yaw_correction_deg"] = info["yaw_correction_deg"]
                geo_info["refine_info"] = info
                if info.get("applied"):
                    geo_info["box_size_m"] = np.asarray(size_fit).round(4).tolist()   # cloud-fitted (x, y, z)
            obj_points[:, :3] = points_to_object(T_WO, obj_points[:, :3] + s["centroid"])
            geo_info["T_WO"] = T_WO.round(5).tolist()
    n_store = obj_points.shape[0]
    pts = obj_points[np.linspace(0, n_store - 1, targs["n_points"]).astype(int)]
    dev = torch.device(a.device)
    model = EntryDiffusion(EntryDiffusionConfig(**ck["config"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x)[None], dtype=dt, device=dev)  # noqa: E731
    batch = {"obj_points": T(pts), "centroid": T(s["centroid"]), "text_feat": T(text), "crop_feat": T(crop_feat),
             "crop_mask": T(mask, torch.bool)}
    if point_encoder != "pointnet":
        feat = f2g["feature"]
        if index["geo"].get("frame", "camera") == "object":     # re-encode the view in F2G's own object frame
            T_CO = np.eye(4)
            T_CO[:3, :3], T_CO[:3, 3] = f2g["R_cam_obj"], f2g["t_cam_obj_m"]
            feat = embedder.embed(
                v.rgb, np.where(v.valid, v.depth_m, 0.0), v.K, gmask, diagnostics=False, T_CO=T_CO)["feature_object"]
            geo_info["frame"] = "object"
        batch["geo_feat"] = T((feat - fn["mu_g"]) / fn["sd_g"])
    g = torch.Generator(device=dev).manual_seed(a.seed)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=targs.get("precision") == "bf16"):
        P, R = model.sample(batch, a.samples, a.ddim_steps or targs["ddim_steps"], targs["guidance"], g)
    P, R = P[0].float().cpu().numpy(), R[0].float().cpu().numpy()
    out = {"format": "entry_vla.entry_prediction/1", "backend": "robotwin", "frame0": os.path.abspath(a.frame0),
           "arm": a.arm, "skill": a.skill, "instruction": a.instruction, "object": a.object,
           "model_text": str(s["instruction"]), "text_template": text_template, "ckpt": os.path.abspath(a.ckpt), "frame": 0,
           "centroid_world": s["centroid"].astype(float).tolist(), "detections": json.loads(str(s["detections"])),
           "n_object_points": int(s["n_obj_points_raw"]), "samples": a.samples,
           # the merged object cloud the model saw (RoboTwin world, up to 2048 evenly spaced points), for plots
           "object_points_world": (s["obj_points"][np.linspace(0, len(s["obj_points"]) - 1,
                                                               min(2048, len(s["obj_points"]))).astype(int), :3]
                                   + s["centroid"]).round(4).tolist(),
           "sample_spread_m": float(np.linalg.norm(P - P.mean(0), axis=1).mean()),
           "candidates": ranked_candidates(P, R, s["centroid"], a.top, T_WO=T_WO), "quaternion_order": "xyzw",
           "pose_frame": (pose_frame or {}).get("kind", "centroid"),
           "detector": det.get("name"), "feature_model": feat_id,
           "point_encoder": point_encoder, "geo": geo_info,
           "note": "frame-0 detector+SAM2.1 object cloud (views merged, cross-view check, RGB-D) + diffusion; "
                   "no gripper head",
           "elapsed_s": round(time.time() - t0, 1),
           # time inside HTTP calls to a detector server (qwen38_sam: the Qwen3.8 server); None = local detector
           "server_s": (round(float(sum(grounder.latencies_s)), 3) if hasattr(grounder, "latencies_s") else None),
           "server_calls": len(getattr(grounder, "latencies_s", []))}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("centroid_world", "n_object_points", "sample_spread_m", "elapsed_s")}),
          "\ntop candidate", out["candidates"][0])


if __name__ == "__main__":
    main()

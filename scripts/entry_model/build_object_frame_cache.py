#!/usr/bin/env python3
"""Re-express a RoboTwin entry cache in the F2G-Pose object frame (entry_vla.data.object_frame), in a copy of it.

Source: a cache with F2G diagnostics (scripts/entry_model/embed_f2g_features.py: f2g_R_cam_obj, f2g_t_cam_obj_m of
the index geo camera). Per sample, with T_WO = T_WC(geo camera, frame 0) . T_CO(F2G):
  obj_points[:, :3]   centroid frame -> object frame  p_O = R_WOᵀ (p_W - t_WO)   (colour columns unchanged)
  tgt_pos_C, tgt_rot  entry pose relative to the object pose (position AND orientation); the keys keep their names
                      ("model-frame target"), the centroid-frame originals are kept as tgt_pos_centroid / tgt_rot_world
  T_WO                stored for mapping predictions back to the world
--refine-yaw: T_WO's rotation about its up axis, its size and centre are re-fitted to the merged cloud (F2G's
estimate can swap a box's long and short sides); the raw F2G pose is kept as T_WO_f2g
"centroid" stays the world centroid: it is not a model input in the object-frame runs (--no-centroid) and only picks
the nearest train demo for the baseline. Train with
  train_entry_diffusion.py --config configs/entry_model/robotwin_place_mug_cardbox_objf.yaml   (text + cloud only)

  python scripts/entry_model/build_object_frame_cache.py --config configs/entry_model/robotwin_place_mug_cardbox_objf.yaml
  ... --dry-run    # check the source cache has F2G poses and the frame-0 files exist; writes nothing
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.utils.cli_config import apply_yaml_defaults  # noqa: E402

FRAME0 = "{root}/{task}/{episode}/frame0_rgbd.npz"


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML; its objframe: section sets defaults")
    ap.add_argument("--source", default="data/entry_train/robotwin_place_mug_cardbox_s2gt_f2g")
    ap.add_argument("--out", default="data/entry_train/robotwin_place_mug_cardbox_s2gt_objf")
    ap.add_argument("--refine-yaw", action="store_true",
                    help="correct F2G's rotation about its up axis (and size, centre) with the merged object cloud: "
                         "object_frame.refine_yaw_with_cloud; raw F2G pose kept as T_WO_f2g")
    ap.add_argument("--refine-roles", default="target",
                    help="comma list of entry object roles (index object_role) to refine with --refine-yaw; default "
                         "target = the place box. Grasped objects (mug: F2G's yaw follows the handle) keep F2G's pose")
    ap.add_argument("--dry-run", action="store_true")
    apply_yaml_defaults(ap, "objframe")
    return ap


def main():
    a = build_parser().parse_args()
    from entry_vla.data.object_frame import (POSE_FRAME_KIND, T_WO_from_camera, points_to_object, pose_to_object,
                                             refine_yaw_with_cloud)
    from entry_vla.data.robotwin_entry import load_frame0
    index = json.load(open(os.path.join(a.source, "index.json")))
    if "geo" not in index:
        raise SystemExit(f"{a.source} has no F2G poses: run scripts/entry_model/embed_f2g_features.py first")
    if index.get("pose_frame"):
        raise SystemExit(f"{a.source} is already in the {index['pose_frame']['kind']} frame")
    cam = index["geo"]["camera"]
    eps = index["episodes"]
    frame0 = [FRAME0.format(root=index["frame0"], task=e["task"], episode=e["episode"]) for e in eps]
    missing = sorted({f for f in frame0 if not os.path.exists(f)})
    no_pose = [e["file"] for e in eps if "f2g_R_cam_obj" not in np.load(os.path.join(a.source, e["file"]))]
    check = {"samples": len(eps), "camera": cam, "missing_frame0": missing, "no_f2g_pose": no_pose,
             "source": a.source, "out": a.out}
    if a.dry_run:
        print(json.dumps({"dry_run": True, **check}, indent=1))
        return
    if missing or no_pose:
        raise SystemExit(json.dumps(check))
    if os.path.abspath(a.out) == os.path.abspath(a.source):
        raise SystemExit("--out must differ from --source (the source cache is never modified)")
    shutil.copytree(a.source, a.out, dirs_exist_ok=True)
    views, dist, yaws = {}, [], []
    for e, f0 in zip(eps, frame0):
        path = os.path.join(a.out, e["file"])
        z = dict(np.load(os.path.join(a.source, e["file"])))
        if f0 not in views:
            views = {f0: load_frame0(f0)}
        T_WO = T_WO_from_camera(views[f0][cam].T_WC, z["f2g_R_cam_obj"], z["f2g_t_cam_obj_m"])
        c = z["centroid"].astype(np.float64)
        extra = {}
        if a.refine_yaw:
            T_f2g = T_WO
            if e.get("object_role") in a.refine_roles.split(","):
                T_WO, size, info = refine_yaw_with_cloud(T_f2g, z["f2g_size_m"], z["obj_points"][:, :3] + c)
            else:
                size, info = z["f2g_size_m"].astype(np.float64), {"applied": False, "yaw_correction_deg": 0.0}
            extra = dict(T_WO_f2g=T_f2g.astype(np.float32), obj_size_m=size.astype(np.float32),
                         yaw_correction_deg=np.float32(info["yaw_correction_deg"]),
                         yaw_refine_applied=np.bool_(info["applied"]))
            yaws.append(info["yaw_correction_deg"])
        pts = z["obj_points"].copy()
        pts[:, :3] = points_to_object(T_WO, pts[:, :3] + c)
        p_O, R_O = pose_to_object(T_WO, z["tgt_pos_C"] + c, z["tgt_rot"])
        z.update(obj_points=pts.astype(np.float32), tgt_pos_C=p_O.astype(np.float32), tgt_rot=R_O.astype(np.float32),
                 tgt_pos_centroid=z["tgt_pos_C"], tgt_rot_world=z["tgt_rot"], T_WO=T_WO.astype(np.float32),
                 pose_frame=np.array(POSE_FRAME_KIND), **extra)
        np.savez_compressed(path + ".tmp.npz", **z)
        os.replace(path + ".tmp.npz", path)
        dist.append(float(np.linalg.norm(T_WO[:3, 3] - c)))
        print(f"{e['file']} {e['object']!r:24.24s} |t_WO - centroid| {dist[-1]:.3f} m, "
              f"object up . world z {T_WO[2, 1]:+.2f}" + (f", yaw corrected {yaws[-1]:+.1f} deg, size "
              f"{np.round(extra['obj_size_m'], 3).tolist()} m" if extra and extra["yaw_refine_applied"] else
              ", yaw kept (F2G footprint near-round)" if extra else ""), flush=True)
    index["pose_frame"] = {"kind": POSE_FRAME_KIND, "camera": cam, "source_cache": a.source,
                           "rule": "T_WO = T_WC(camera) . T_CO(F2G); p_O = R_WO^T (p_W - t_WO), R_OE = R_WO^T R_WE",
                           "keys": "obj_points xyz, tgt_pos_C, tgt_rot are object-frame; originals in "
                                   "tgt_pos_centroid / tgt_rot_world",
                           "t_WO_to_centroid_m_median": round(float(np.median(dist)), 4),
                           "refine": ("yaw_min_area_rect: rotation about F2G's up axis, size and centre re-fitted "
                                      "to the merged cloud for entry objects of roles " + a.refine_roles + " when F2G "
                                      "predicts an elongated footprint (aspect >= 1.25; object_frame.refine_yaw_with_cloud)") if a.refine_yaw else None,
                           "refine_roles": a.refine_roles.split(",") if a.refine_yaw else None,
                           "yaw_correction_deg": [round(float(y), 1) for y in yaws] if yaws else None}
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=1)
    print(json.dumps({"samples": len(eps), "out": a.out, **index["pose_frame"]}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Per-frame robot kinematics + camera calibration of one bimanual RLBench / DualRLBench episode, for rendering arm
masks in any env (run in the peract2 env: the pickles need rlbench). Writes <out>/kinematics.npz + kinematics.json.

  q/<arm>          (T, 7) joint_positions as saved (RLBench sim convention; configs/arm_masks.yaml maps to the URDF)
  fingers/<arm>    (T, 2) gripper_joint_positions (m)
  tcp/<arm>        (T, 3) gripper_pose position (RLBench tip, world)
  K/<cam>, T_WC/<cam>   (T, 3, 3), (T, 4, 4) positive-focal OpenCV camera (camera -> world), native image size
  depth/<cam>      (T, H, W) float16 metric depth (NaN invalid), only with --depth
kinematics.json: frames, image sizes, T_W_rail / slider from duo_layout.json (URDF root placement).

  python scripts/phase_split/export_rlbench_kinematics.py \\
      --episode data/raw/dual_rlbench_eval/right_pick_up_cup/all_variations/episodes/episode0 \\
      --out data/entry_process/rlbench_views/right_pick_up_cup/episode0
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.data.peract2_raw import demo_observations, load_pickle  # noqa: E402

ARMS = ("left", "right")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cameras", default="front,wrist_left,wrist_right")
    ap.add_argument("--depth", action="store_true", help="also store metric depth (occlusion of the tint by the scene)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    from PIL import Image
    from entry_vla.sim.peract2 import camera_from_misc
    obs = demo_observations(load_pickle(os.path.join(a.episode, "low_dim_obs.pkl")))
    cams = a.cameras.split(",")
    lay = json.load(open(os.path.join(a.episode, "duo_layout.json")))["layout_report"]["layout"]
    if a.dry_run:
        print(json.dumps({"frames": len(obs), "cameras": cams, "T_W_rail": lay["T_W_rail"]}))
        return
    arr, sizes = {}, {}
    for arm in ARMS:
        arr[f"q/{arm}"] = np.array([getattr(o, arm).joint_positions for o in obs], dtype=np.float64)
        arr[f"fingers/{arm}"] = np.array([getattr(o, arm).gripper_joint_positions for o in obs], dtype=np.float64)
        arr[f"tcp/{arm}"] = np.array([getattr(o, arm).gripper_pose[:3] for o in obs], dtype=np.float64)
    for cam in cams:
        Ks, Ts, Ds = [], [], []
        for i, o in enumerate(obs):
            d = None
            if a.depth:
                d = np.asarray(Image.open(os.path.join(a.episode, f"{cam}_depth", f"depth_{i:04d}.png")).convert("RGB"))
            c = camera_from_misc(cam, o.misc, None, d, "rgb24_linear_buffer")
            Ks.append(c.K)
            Ts.append(c.T_WC)
            if a.depth:
                Ds.append(np.where(c.depth_valid, c.depth, np.nan).astype(np.float16))
        arr[f"K/{cam}"], arr[f"T_WC/{cam}"] = np.array(Ks), np.array(Ts)
        if a.depth:
            arr[f"depth/{cam}"] = np.array(Ds)
        sizes[cam] = list(Image.open(os.path.join(a.episode, f"{cam}_rgb", "rgb_0000.png")).size)  # (W, H)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "kinematics.npz"), **arr)
    meta = {"format": "entry_vla.rlbench_kinematics/1", "episode": os.path.abspath(a.episode), "frames": len(obs),
            "cameras": cams, "image_size_wh": sizes, "camera_convention": "OpenCV, positive focal, T_WC camera->world",
            "joint_convention": "RLBench sim (see configs/arm_masks.yaml joint_offsets)", "depth": a.depth,
            "T_W_rail": lay["T_W_rail"], "slider": lay.get("slider", 0.0), "urdf_sha256": lay.get("urdf_sha256")}
    with open(os.path.join(a.out, "kinematics.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ("frames", "cameras", "image_size_wh", "T_W_rail")}))


if __name__ == "__main__":
    main()

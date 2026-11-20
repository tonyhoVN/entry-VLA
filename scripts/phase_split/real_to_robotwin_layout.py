#!/usr/bin/env python3
"""Processed real teleop episodes -> the RoboTwin data layout read by the SmolVLA skill exporter
(scripts/pi05/export_pi05_skill_lerobot.py) and the entry-pose cache builder (scripts/entry_model/
build_robotwin_entry_cache.py), so both run unchanged on real demos. Conda env (h5py, cv2); no ROS.

Input per bag folder <episodes>/<bag>/ (rosbag_real_episode.py, rosbag_real_frames.py, skill_refine.py):
  episode.npz   t, tcp/<arm> (T,4,4 in W), fingers/<arm> (T,2 m), gripper_cmd/<arm> (1 = open), K/*, T_WC/*
  frames.npz    JPEG RGB of ego / wrist_left / wrist_right per frame, frame-0 wrist depth (m)
  skill_library/<tag>/skill_library.json
Output under --out (bags sorted by name -> episode_0 .. episode_N-1; mapping in --out/index.json):
  libraries/<task>/episode_<i>/<tag>/skill_library.json      copy
  states/<task>/episode_<i>/states.npz                        tcp_pose/<arm> (T,7: xyz + quaternion WXYZ, W),
                                                              finger_qpos/<arm> (T,2), gripper_cmd/<arm>, sim_time_s
  states/<task>/episode_<i>/states.json                       save_path (-> the HDF5 below), seed (= i), bag, notes
  raw/<task>/data/episode_<i>.hdf5                            vision/cam_head/colors, cam_{left,right}_wrist/colors
                                                              (JPEG bytes per frame, RoboTwin's encoding)
  frame0/<task>/episode_<i>/frame0_rgbd.npz                   head (ego RGB; depth only if the bag has EGO depth,
                                                              else all-NaN, recorded as such),
                                                              left_wrist / right_wrist (RGB + depth m), K, T_WC
An arm without measured joints (right in these demos) keeps its assumed ready pose / open gripper; states.json says so.
Head = the real EGO RealSense (no depth topic recorded), so a cache built from this layout must not use head depth
(cloud_cams: wrists only; no head anchor check).

  ~/anaconda3/envs/entryvla/bin/python scripts/phase_split/real_to_robotwin_layout.py \\
      --episodes data/entry_process/real_dual_arm/place_mug_cardbox --tag qwen38_contact_radius_10cm \\
      --task place_mug_cardbox_real --out data/entry_process/real_dual_arm/robotwin_layout
"""

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from entry_vla.geometry.rotations import matrix_to_quat  # noqa: E402

ARMS = ("left", "right")
FRAME0_FORMAT = "entry_vla.robotwin_frame0_rgbd/1"      # = entry_vla.data.robotwin_entry.FRAME0_FORMAT
CAM_HDF5 = {"ego": "cam_head", "wrist_left": "cam_left_wrist", "wrist_right": "cam_right_wrist"}


def jpeg_frames(F, cam):
    """List of JPEG byte arrays of one camera from frames.npz."""
    buf, off = F[f"jpeg/{cam}"], F[f"jpeg_off/{cam}"]
    return [buf[off[i]:off[i + 1]] for i in range(len(off) - 1)]


def states_arrays(E):
    """RoboTwin states.npz fields from episode.npz (quaternion order WXYZ)."""
    out = {"sim_time_s": (E["t"] - E["t"][0]).astype(np.float64)}
    for arm in ARMS:
        T = E[f"tcp/{arm}"]
        q = matrix_to_quat(T[:, :3, :3], "wxyz")
        out[f"tcp_pose/{arm}"] = np.concatenate([T[:, :3, 3], q], 1)
        out[f"finger_qpos/{arm}"] = E[f"fingers/{arm}"].astype(np.float64)
        # recorded command (1 = open); an arm without a gripper topic is assumed open
        out[f"gripper_cmd/{arm}"] = (E[f"gripper_cmd/{arm}"] if f"gripper_cmd/{arm}" in E
                                     else np.ones(len(T))).astype(np.float64)
    return out


def frame0_arrays(E, F):
    """frame0_rgbd.npz fields: head (ego) RGB without depth, wrists with depth; T_WC / K of frame 0."""
    import cv2
    dec = lambda b: cv2.cvtColor(cv2.imdecode(b, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)  # noqa: E731
    out = {"format": np.array(FRAME0_FORMAT), "depth_units": np.array("m")}
    cams = []
    for name, src, K, T in (("head", "ego", "K/ego", "T_WC/ego"),
                            ("left_wrist", "wrist_left", "K/wrist_left", "T_WC/wrist_left"),
                            ("right_wrist", "wrist_right", "K/wrist_right", "T_WC/wrist_right")):
        rgb = dec(jpeg_frames(F, src)[0])
        key = "depth0/ego" if name == "head" else f"depth0/{name.split('_')[0]}"
        d = F[key] if key in F else None              # head depth only when the bag recorded EGO depth
        if d is not None and d.shape != rgb.shape[:2]:
            raise ValueError(f"{name}: depth {d.shape} != rgb {rgb.shape[:2]} (aligned depth expected)")
        out[f"rgb/{name}"] = rgb
        # no depth = NaN everywhere (load_frame0 treats it as invalid), never zeros pretending to be measured
        out[f"depth/{name}"] = d.astype(np.float32) if d is not None else np.full(rgb.shape[:2], np.nan, np.float32)
        out[f"K/{name}"] = E[K]
        out[f"T_WC/{name}"] = E[T][0]
        cams.append(name)
    out["cameras"] = np.array(cams)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, help="folder of processed bag folders")
    ap.add_argument("--tag", required=True, help="skill_library/<tag> to use (e.g. qwen38_contact_radius_10cm)")
    ap.add_argument("--task", default="place_mug_cardbox_real")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    bags = sorted(d for d in glob.glob(os.path.join(a.episodes, "rosbag2_*")) if os.path.isdir(d))
    missing = [(os.path.basename(b), f) for b in bags for f in
               ("episode.npz", "frames.npz", f"skill_library/{a.tag}/skill_library.json")
               if not os.path.exists(os.path.join(b, f))]
    mapping = {f"episode_{i}": os.path.basename(b) for i, b in enumerate(bags)}
    print(json.dumps({"episodes": mapping, "missing": missing}, indent=1))
    if missing:
        raise SystemExit("missing inputs (run rosbag_real_episode.py / rosbag_real_frames.py / skill_refine.py)")
    if a.dry_run:
        return
    import h5py
    for i, b in enumerate(bags):
        ep = f"episode_{i}"
        E, F = np.load(os.path.join(b, "episode.npz")), np.load(os.path.join(b, "frames.npz"))
        if not np.array_equal(E["t_bag_ns"], F["t_bag_ns"]):
            raise ValueError(f"{b}: frames.npz is not on the episode's frames (rerun rosbag_real_frames.py)")
        # 1) skill library (labels), copied unchanged
        lib_dir = os.path.join(a.out, "libraries", a.task, ep, a.tag)
        os.makedirs(lib_dir, exist_ok=True)
        shutil.copy(os.path.join(b, "skill_library", a.tag, "skill_library.json"), lib_dir)
        # 2) proprioception in the RoboTwin states format + where the images are
        st_dir = os.path.join(a.out, "states", a.task, ep)
        os.makedirs(st_dir, exist_ok=True)
        np.savez(os.path.join(st_dir, "states.npz"), **states_arrays(E))
        raw_dir = os.path.join(a.out, "raw", a.task)
        epj = json.load(open(os.path.join(b, "episode.json")))
        json.dump({"save_path": raw_dir, "seed": i, "bag": os.path.basename(b), "fps": epj.get("fps"),
                   "availability": epj.get("availability"), "source": "real teleop rosbag (scripts/phase_split/"
                   "real_to_robotwin_layout.py)", "quaternion_order": "wxyz"},
                  open(os.path.join(st_dir, "states.json"), "w"), indent=1)
        # 3) images: JPEG bytes per frame (RoboTwin HDF5 encoding), same frame index as states.npz
        os.makedirs(os.path.join(raw_dir, "data"), exist_ok=True)
        with h5py.File(os.path.join(raw_dir, "data", f"{ep}.hdf5"), "w") as f:
            for cam, key in CAM_HDF5.items():
                fr = jpeg_frames(F, cam)
                ds = f.create_dataset(f"vision/{key}/colors", (len(fr),), dtype=h5py.vlen_dtype(np.uint8))
                for k, x in enumerate(fr):
                    ds[k] = x
        # 4) frame-0 RGB-D for the entry model
        f0 = os.path.join(a.out, "frame0", a.task, ep)
        os.makedirs(f0, exist_ok=True)
        np.savez_compressed(os.path.join(f0, "frame0_rgbd.npz"), **frame0_arrays(E, F))
        print(f"{ep} <- {os.path.basename(b)}: {len(E['t'])} frames", flush=True)
    json.dump({"task": a.task, "tag": a.tag, "episodes": mapping, "source": os.path.abspath(a.episodes)},
              open(os.path.join(a.out, "index.json"), "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

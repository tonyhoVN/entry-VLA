#!/usr/bin/env python3
"""Render frame 0 of one collected RoboTwin episode as RGB-D from every camera, for the entry-pose model's object
cloud. The demo HDF5 stores RGB only (no depth), so the scene is re-created exactly as the collection did it (same
config and seed from seed.txt, stored joint paths, need_plan=False, as scripts/robotwin/replay_object_states.py) and
the first ``_take_picture`` call (= HDF5 / mp4 frame 0) is captured with ``env.get_obs()`` (rgb + depth), after which
the replay stops. Nothing is written by RoboTwin.

Output <out_root>/<task>/episode_<i:07d>/frame0_rgbd.npz (format entry_vla.robotwin_frame0_rgbd/1):
  cameras                 names: head (head_camera, ego), left_wrist / right_wrist (left_camera / right_camera)
  rgb/<cam>               (H, W, 3) uint8
  depth/<cam>             (H, W) float32 metres (RoboTwin mm / 1000; 0 = no surface)
  K/<cam>                 (3, 3) intrinsics (OpenCV)
  T_WC/<cam>              (4, 4) camera -> world, OpenCV axes (x right, y down, z forward) = cam2world_gl @ diag(1,-1,-1,1)
  hdf5_frame0_rgb_mad     mean |rgb - HDF5 frame-0 JPEG| per camera (alignment check; JPEG noise is a few levels)
Simulator depth (RGB-D); real depth is unconfirmed. Run in the robotwin env from the entry-VLA root:

  CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/robotwin/bin/python scripts/entry_model/render_robotwin_frame0_rgbd.py \\
      --config configs/entry_model/robotwin_place_mug_cardbox.yaml --episode 0
  ... --dry-run    # paths and seed only; no simulator
"""

import argparse
import importlib.util
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.utils.cli_config import apply_yaml_defaults  # noqa: E402

FORMAT = "entry_vla.robotwin_frame0_rgbd/1"
NAMES = {"head_camera": "head", "left_camera": "left_wrist", "right_camera": "right_wrist"}
HDF5_KEYS = {"head": "vision/cam_head/colors", "left_wrist": "vision/cam_left_wrist/colors",
             "right_wrist": "vision/cam_right_wrist/colors"}
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


class _Frame0Done(Exception):
    pass


def obs_to_arrays(obs):
    """RoboTwin get_obs() dict -> npz arrays (see module doc)."""
    out, cams = {}, []
    for rt_name, cam in NAMES.items():
        c = obs["observation"].get(rt_name)
        if c is None or "depth" not in c or "rgb" not in c:
            continue
        cams.append(cam)
        out[f"rgb/{cam}"] = np.asarray(c["rgb"], np.uint8)
        out[f"depth/{cam}"] = (np.asarray(c["depth"], np.float64) / 1000.0).astype(np.float32)
        out[f"K/{cam}"] = np.asarray(c["intrinsic_cv"], np.float64)
        out[f"T_WC/{cam}"] = np.asarray(c["cam2world_gl"], np.float64) @ GL_TO_CV
    out["cameras"] = np.array(cams)
    out["format"], out["depth_units"] = np.array(FORMAT), np.array("m")
    return out


def hdf5_mad(arr, h5_path):
    import cv2
    import h5py
    res = {}
    if not os.path.exists(h5_path):
        return {"error": f"missing {h5_path}"}
    with h5py.File(h5_path, "r") as f:
        for cam in [str(c) for c in arr["cameras"]]:
            if HDF5_KEYS[cam] not in f:
                continue
            img = cv2.cvtColor(cv2.imdecode(np.frombuffer(f[HDF5_KEYS[cam]][0], np.uint8), cv2.IMREAD_COLOR),
                               cv2.COLOR_BGR2RGB)
            ref = arr[f"rgb/{cam}"]
            res[cam] = float(np.abs(img.astype(np.float32) - ref.astype(np.float32)).mean()) \
                if img.shape == ref.shape else f"shape {img.shape} vs {ref.shape}"
    return res


def run(env, args, a):
    args["save_path"] = a.data_dir
    seeds = [int(s) for s in open(os.path.join(a.data_dir, "seed.txt")).read().split()]
    seed = seeds[a.episode]
    args.update(need_plan=False, render_freq=0, save_data=False)
    args["data_type"] = {**(args.get("data_type") or {}), "rgb": True, "depth": True}
    env.setup_demo(now_ep_num=a.episode, seed=seed, **args)
    traj = env.load_tran_data(a.episode)
    args["left_joint_path"], args["right_joint_path"] = traj["left_joint_path"], traj["right_joint_path"]
    env.set_path_lst(args)
    got = {}

    def capture():
        got["obs"] = env.get_obs()
        raise _Frame0Done

    env._take_picture = capture
    try:
        env.play_once()
    except _Frame0Done:
        pass
    if "obs" not in got:
        raise SystemExit("play_once finished without taking a picture")
    arr = obs_to_arrays(got["obs"])
    ep = f"episode_{a.episode:07d}"
    arr["hdf5_frame0_rgb_mad"] = np.array(json.dumps(hdf5_mad(arr, os.path.join(a.data_dir, "data", f"{ep}.hdf5"))))
    arr["meta"] = np.array(json.dumps({"task": a.task, "task_config": a.task_config, "episode": a.episode, "seed": seed,
                                       "data_dir": a.data_dir, "note": "simulator render at HDF5 frame 0 (RGB-D)"}))
    out = os.path.join(a.out_root, a.task, ep)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "frame0_rgbd.npz"), **arr)
    env.close_env()
    print(json.dumps({"out": out, "seed": seed, "cameras": arr["cameras"].tolist(),
                      "hdf5_frame0_rgb_mad": json.loads(str(arr["hdf5_frame0_rgb_mad"]))}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML; its render: section sets defaults")
    ap.add_argument("--robotwin-root", default="ext/RoboTwin")
    ap.add_argument("--task", default="place_mug_cardbox")
    ap.add_argument("--task-config", default="demo_single_fr3duo_soft", help="RoboTwin task config of the collection")
    ap.add_argument("--data-dir", default="data/raw/robotwin/demo_custom_fr3duo_soft/place_mug_cardbox/fr3_duo_soft",
                    help="collected episode folder: seed.txt, _traj_data, data/episode_*.hdf5")
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out-root", default="data/entry_process/fr3duo_soft/robotwin_frame0_rgbd")
    ap.add_argument("--dry-run", action="store_true")
    apply_yaml_defaults(ap, "render")
    a = ap.parse_args()
    a.data_dir, a.out_root = os.path.abspath(a.data_dir), os.path.abspath(a.out_root)
    root = os.path.abspath(a.robotwin_root)
    cd_path = os.path.join(root, "scripts", "collect_data.py")
    seed_txt = os.path.join(a.data_dir, "seed.txt")
    if a.dry_run:
        seeds = open(seed_txt).read().split() if os.path.exists(seed_txt) else None
        print(json.dumps({"collect_data": cd_path, "exists": os.path.isfile(cd_path), "data_dir": a.data_dir,
                          "seed": seeds[a.episode] if seeds and a.episode < len(seeds) else None,
                          "out": os.path.join(a.out_root, a.task, f"episode_{a.episode:07d}", "frame0_rgbd.npz")}))
        return
    if not os.path.isfile(cd_path):
        raise SystemExit(f"not found: {cd_path}")
    os.chdir(root)
    sys.path[:0] = [root, os.path.join(root, "scripts")]
    spec = importlib.util.spec_from_file_location("robotwin_collect_data", cd_path)
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    cd.run = lambda env, args: run(env, args, a)
    cd.main(task_name=a.task, task_config=a.task_config)


if __name__ == "__main__":
    main()

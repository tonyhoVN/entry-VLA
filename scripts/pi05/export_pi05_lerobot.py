#!/usr/bin/env python3
"""Convert the X-VLA manipulation-phase export (scripts/xvla/export_xvla_manip.py) into a local LeRobot
dataset for openpi pi0.5 fine-tuning. Same episodes, splits (meta_train / meta_val by seed), cameras and
action semantics as X-VLA, so the two policies are trained on identical data.

Per episode (20 Hz measured RLBench trajectory, frames [split_frame, T-1]) the trajectory is resampled
to 30 Hz so that a pi0.5 chunk of 30 actions spans 1 s, exactly like X-VLA's 30 points over qdur = 1 s:
  state   (10,)  TCP at t_k:      [xyz, rot6d (X-VLA layout R[:, :2] row-major), gripper (1 = closed)]
  actions (10,)  TCP at t_{k+1}   (same layout; absolute RLBench world frame)
  front / overhead / wrist  RGB of the latest 20 Hz frame at or before t_k (no future images)
Position: linear interpolation; rotation: slerp; gripper: interpolated then binarised (>= 0.5 closed).
No joint state is stored.
--entry-relative: state and actions in the frame of the episode's first (entry) TCP pose instead of the world
frame (pi05_rlbench.to_entry_frame); the policy server converts back with --entry-relative.
--wrist-depth adds "wrist_depth": the cached wrist depth (scripts/pi05/cache_wrist_depth.py sidecar,
clip [0.05, 0.5] m -> uint8) of the same source frame, replicated to 3 channels (for pi0_depth.Pi0Depth).

Run in the openpi venv (has lerobot):
  HF_LEROBOT_HOME=data/pi05 HF_HUB_OFFLINE=1 ~/ws_tony/openpi/.venv/bin/python \\
      scripts/pi05/export_pi05_lerobot.py --meta data/xvla/rlbench_manip_all/meta_train.json \\
      --repo-id local/rlbench_manip_all_train
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pi05_rlbench import CAMERAS, DEPTH_FAR, DEPTH_NEAR, FPS, quat_xyzw_to_R, rot6d_xvla, slerp, to_entry_frame  # noqa: E402

SRC_HZ = 20.0


def resample(pos, quat, grip_closed, src_hz=SRC_HZ, fps=FPS):
    """(T,3), (T,4 xyzw), (T,) at src_hz -> poses (K,10) at fps and the source frame index per sample."""
    T = len(pos)
    t_end = (T - 1) / src_hz
    ts = np.arange(0.0, t_end + 1e-9, 1.0 / fps)
    R = np.stack([quat_xyzw_to_R(q) for q in quat])
    out, src = [], []
    for t in ts:
        f = t * src_hz
        i = min(int(np.floor(f)), T - 1)
        j = min(i + 1, T - 1)
        w = f - i if j > i else 0.0
        p = (1 - w) * pos[i] + w * pos[j]
        Rt = slerp(R[i], R[j], w)
        g = float(((1 - w) * grip_closed[i] + w * grip_closed[j]) >= 0.5)
        out.append(np.concatenate([p, rot6d_xvla(Rt), [g]]))
        src.append(i)
    return np.asarray(out, np.float32), np.asarray(src)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, help="X-VLA meta_<split>.json (datalist of hdf5 episodes)")
    ap.add_argument("--repo-id", required=True, help="local LeRobot repo id, stored under $HF_LEROBOT_HOME/<repo-id>")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--max-episodes", type=int, default=0, help="0 = all (small values for a smoke test)")
    ap.add_argument("--wrist-depth", action="store_true", help="add the wrist depth image (needs the depth sidecars)")
    ap.add_argument("--depth-range", type=float, nargs=2, default=[DEPTH_NEAR, DEPTH_FAR], metavar=("NEAR", "FAR"),
                    help="clip range of the depth sidecars to use (cache_wrist_depth.py --near/--far)")
    ap.add_argument("--entry-relative", action="store_true", help="state/actions in the entry (first frame) TCP frame")
    ap.add_argument("--dry-run", action="store_true", help="list episodes and resampled lengths only")
    a = ap.parse_args()
    import cv2
    import h5py

    files = json.load(open(a.meta))["datalist"]
    if a.max_episodes:
        files = files[:a.max_episodes]
    print(f"{len(files)} episodes from {a.meta}")
    if a.wrist_depth:
        from cache_wrist_depth import sidecar
        missing = [p for p in files if not os.path.exists(sidecar(p, *a.depth_range))]
        if missing:
            raise SystemExit(f"{len(missing)} wrist depth sidecars missing (run cache_wrist_depth.py), e.g. {missing[0]}")
    if a.dry_run:
        for p in files[:5]:
            with h5py.File(p, "r") as f:
                T = len(f["ee_pos"])
            print(os.path.basename(os.path.dirname(p)), os.path.basename(p), T, "->", int((T - 1) / SRC_HZ * FPS) + 1)
        return

    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
    out = HF_LEROBOT_HOME / a.repo_id
    if out.exists():
        shutil.rmtree(out)
    S = a.image_size
    cams = CAMERAS + (("wrist_depth",) if a.wrist_depth else ())
    feats = {c: {"dtype": "image", "shape": (S, S, 3), "names": ["height", "width", "channel"]} for c in cams}
    feats["state"] = {"dtype": "float32", "shape": (10,), "names": ["state"]}
    feats["actions"] = {"dtype": "float32", "shape": (10,), "names": ["actions"]}
    ds = LeRobotDataset.create(repo_id=a.repo_id, robot_type="panda", fps=FPS, features=feats,
                               image_writer_threads=8, image_writer_processes=4)
    n_frames = 0
    for k, p in enumerate(files):
        with h5py.File(p, "r") as f:
            pos, quat = f["ee_pos"][()], f["ee_quat_xyzw"][()]
            grip_closed = 1.0 - f["gripper_open"][()]
            instr = f["instruction"][()]
            instr = instr.decode() if isinstance(instr, bytes) else str(instr)
            imgs = {c: [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in f["images"][c]]
                    for c in CAMERAS}          # export keeps RGB order through the JPEG round trip
        if a.wrist_depth:
            dep = np.load(sidecar(p, *a.depth_range))["depth_u8"]
            if len(dep) != len(pos):
                raise SystemExit(f"{p}: depth sidecar has {len(dep)} frames, hdf5 {len(pos)}")
            imgs["wrist_depth"] = [np.repeat(d[..., None], 3, axis=-1) for d in dep]
        poses, src = resample(pos, quat, grip_closed)
        if a.entry_relative:
            poses = to_entry_frame(poses[0], poses)
        for i in range(len(poses)):
            frame = {c: cv2.resize(imgs[c][src[i]], (S, S), interpolation=cv2.INTER_NEAREST if c == "wrist_depth"
                                   else cv2.INTER_AREA) if imgs[c][src[i]].shape[0] != S else imgs[c][src[i]] for c in cams}
            frame["state"] = poses[i]
            frame["actions"] = poses[min(i + 1, len(poses) - 1)]
            frame["task"] = instr
            ds.add_frame(frame)
        ds.save_episode()
        n_frames += len(poses)
        print(f"[{k + 1}/{len(files)}] {os.path.basename(os.path.dirname(p))}/{os.path.basename(p)} "
              f"{len(pos)} -> {len(poses)} frames", flush=True)
    print(f"done: {len(files)} episodes, {n_frames} frames -> {out}")


if __name__ == "__main__":
    main()

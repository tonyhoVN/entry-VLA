#!/usr/bin/env python3
"""Offline evaluation of pi0.5 checkpoints on the held-out (val-seed) manipulation-phase episodes; used
for checkpoint selection / early stopping (openpi's trainer has no validation loop).

For sampled frames of every val episode (same 30 Hz resampling as training) the policy predicts the
30-step absolute TCP chunk; errors vs the demo's future trajectory: position (m), rotation (rad,
geodesic), gripper accuracy; baseline: hold the current pose. Same metrics as eval_xvla_offline.py.
Imitation error only, NOT task success.

  CUDA_VISIBLE_DEVICES=1 ~/ws_tony/openpi/.venv/bin/python scripts/pi05/eval_pi05_offline.py \\
      --ckpt-root runs/pi05/checkpoints/pi05_rlbench_manip/rlbench_manip_all \\
      --meta data/xvla/rlbench_manip_all/meta_val.json --stride 10 --out runs/pi05/offline_eval.json
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import pi05_rlbench  # noqa: E402
from export_pi05_lerobot import resample  # noqa: E402


def R6(v):
    a1, a2 = v[..., 0:5:2], v[..., 1:6:2]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8)
    a2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = a2 / np.maximum(np.linalg.norm(a2, axis=-1, keepdims=True), 1e-8)
    return np.stack([b1, b2, np.cross(b1, b2)], -1)


def geodesic(Ra, Rb):
    c = (np.einsum("...ij,...ij->...", Ra, Rb) - 1) / 2
    return np.arccos(np.clip(c, -1, 1))


def samples(meta, stride, H):
    import cv2
    import h5py
    for p in json.load(open(meta))["datalist"]:
        with h5py.File(p, "r") as f:
            pos, quat, grip = f["ee_pos"][()], f["ee_quat_xyzw"][()], 1.0 - f["gripper_open"][()]
            instr = f["instruction"][()]
            instr = instr.decode() if isinstance(instr, bytes) else str(instr)
            imgs = {c: f["images"][c] for c in pi05_rlbench.CAMERAS}
            poses, src = resample(pos, quat, grip)
            for i in range(0, len(poses) - 1, stride):
                gt = poses[np.minimum(np.arange(i + 1, i + 1 + H), len(poses) - 1)]
                ims = {c: cv2.imdecode(np.frombuffer(imgs[c][src[i]], np.uint8), cv2.IMREAD_COLOR)
                       for c in pi05_rlbench.CAMERAS}
                yield os.path.basename(os.path.dirname(p)), instr, poses[i], ims, gt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-root", required=True, help="dir of step subdirs; every step is evaluated")
    ap.add_argument("--steps", default="", help="comma list of steps (default: all)")
    ap.add_argument("--meta", default=os.path.join(REPO, "data/xvla/rlbench_manip_all/meta_val.json"))
    ap.add_argument("--stride", type=int, default=10, help="evaluate every N-th 30 Hz frame")
    ap.add_argument("--action-horizon", type=int, default=30)
    ap.add_argument("--repo-id", default="local/rlbench_manip_all_train",
                    help="training dataset id: selects the norm stats stored in the checkpoint assets")
    ap.add_argument("--lora", action="store_true", help="checkpoints come from a --lora training run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pi05_rlbench.env_defaults(REPO)
    from openpi.policies import policy_config
    steps = sorted(int(s) for s in (a.steps.split(",") if a.steps else os.listdir(a.ckpt_root)) if str(s).isdigit())
    cfg = pi05_rlbench.register(pi05_rlbench.make_train_config(action_horizon=a.action_horizon, lora=a.lora, repo_id=a.repo_id))
    data = list(samples(a.meta, a.stride, a.action_horizon))
    G = np.stack([d[4] for d in data])
    Pc = np.stack([d[2] for d in data])
    tasks = np.array([d[0] for d in data])
    hold_pos = np.linalg.norm(Pc[:, None, :3] - G[..., :3], axis=-1)
    res = {"meta": a.meta, "n_samples": len(data), "stride": a.stride,
           "hold_current_pose": {"pos_m_mean": float(hold_pos.mean()),
                                 "rot_rad_mean": float(geodesic(R6(np.broadcast_to(Pc[:, None, 3:9], G[..., 3:9].shape)),
                                                                R6(G[..., 3:9])).mean())},
           "checkpoints": {}}
    for s in steps:
        policy = policy_config.create_trained_policy(cfg, os.path.join(a.ckpt_root, str(s)))
        P = np.stack([np.asarray(policy.infer({**d[3], "state": d[2], "prompt": d[1]})["actions"])[:, :10] for d in data])
        pos_e = np.linalg.norm(P[..., :3] - G[..., :3], axis=-1)
        rot_e = geodesic(R6(P[..., 3:9]), R6(G[..., 3:9]))
        grip = ((P[..., 9] > 0.5) == (G[..., 9] > 0.5)).mean()
        r = {"pos_m_mean": float(pos_e.mean()), "rot_rad_mean": float(rot_e.mean()), "grip_acc": float(grip),
             "per_task_pos_m": {t: float(pos_e[tasks == t].mean()) for t in np.unique(tasks)}}
        res["checkpoints"][s] = r
        print(s, {k: round(v, 4) for k, v in r.items() if not isinstance(v, dict)}, flush=True)
        del policy
    if res["checkpoints"]:
        best = min(res["checkpoints"], key=lambda s: res["checkpoints"][s]["pos_m_mean"]
                   + 0.1 * res["checkpoints"][s]["rot_rad_mean"])
        res["best_step"] = best
        res["selection"] = "val pos_m_mean + 0.1 * rot_rad_mean (0.1 m per rad)"
    json.dump(res, open(a.out, "w"), indent=1)
    print("best", res.get("best_step"), "->", a.out)


if __name__ == "__main__":
    main()

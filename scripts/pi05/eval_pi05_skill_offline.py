#!/usr/bin/env python3
"""Offline evaluation of pi0.5 checkpoints trained on the RoboTwin skill dataset (export_pi05_skill_lerobot.py) on
its held-out val split (RoboTwin episodes 18-19 = unseen scene seeds); for checkpoint selection (openpi's trainer has
no validation loop). Imitation error only, NOT task success: no simulator, the policy never acts.

For every --stride-th step of every val segment (LeRobot episode) the policy gets that step's images (the cameras
the dataset holds, e.g. wrist + head), state and prompt, and predicts the H-step chunk; the target is the segment's
next H `actions` (actions[k] = derived TCP at k + 1 + commanded gripper), clamped at the segment end, exactly the
chunk openpi trains on. Errors per chunk step: position (m), rotation (rad, geodesic), gripper agreement (> 0.5);
reported in total and per task / skill / arm / coordination (from the <repo-id>_segments.json index), plus the
first-step and last-step position error. Baseline: hold the current measured pose.
Poses are in the segment's entry frame (rigid), so distances equal world distances.

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 HF_LEROBOT_HOME=data/pi05 HF_HUB_OFFLINE=1 \\
      ~/ws_tony/openpi/.venv/bin/python scripts/pi05/eval_pi05_skill_offline.py \\
      --ckpt-root runs/pi05/checkpoints/pi05_robotwin_skill_wristhead/skill_wristhead_lora \\
      --config-name pi05_robotwin_skill_wristhead --repo-id local/robotwin_skill_wristhead_train \\
      --val-repo-id local/robotwin_skill_wristhead_val --lora --action-horizon 16 \\
      --out runs/pi05/offline_eval_skill_wristhead.json
  ... --dry-run          # check the val set, index and checkpoints, count samples; no weights loaded
"""

import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import pi05_rlbench  # noqa: E402
from eval_pi05_offline import R6, geodesic  # noqa: E402

GROUPS = ("task", "skill", "arm", "coordination")


def chunk_targets(actions, i, H):
    """(H, D) target chunk at step i of one segment: actions[i .. i + H - 1], the last row repeated past the end."""
    return actions[np.minimum(np.arange(i, i + H), len(actions) - 1)]


def sample_steps(n, stride):
    return list(range(0, n, stride))


def errors(P, G):
    """P, G (N, H, 10) -> per-sample, per-step position (m), rotation (rad) errors and gripper agreement."""
    return (np.linalg.norm(P[..., :3] - G[..., :3], axis=-1), geodesic(R6(P[..., 3:9]), R6(G[..., 3:9])),
            (P[..., 9] > 0.5) == (G[..., 9] > 0.5))


def summarize(pos_e, rot_e, grip_ok, meta):
    """Totals and per-group means; meta: list of dicts with the GROUPS keys, one per sample."""
    def block(m):
        return {"n": int(m.sum()), "pos_m_mean": float(pos_e[m].mean()), "rot_rad_mean": float(rot_e[m].mean()),
                "grip_acc": float(grip_ok[m].mean()), "pos_m_first": float(pos_e[m][:, 0].mean()),
                "pos_m_last": float(pos_e[m][:, -1].mean())}
    out = block(np.ones(len(meta), bool))
    for g in GROUPS:
        vals = np.array([str(x[g]) for x in meta])
        out[f"per_{g}"] = {v: block(vals == v) for v in sorted(set(vals))}
    return out


def load_val(repo_id, stride, H):
    """Samples of the LeRobot val set: (images dict, state, prompt, target chunk, group meta)."""
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
    root = HF_LEROBOT_HOME / repo_id
    index = json.load(open(f"{root}_segments.json"))
    segs = {s["lerobot_episode"]: s for s in index["segments"]}
    info = json.load(open(root / "meta" / "info.json"))
    cams = [k for k, v in info["features"].items() if v["dtype"] in ("image", "video")]
    ds = LeRobotDataset(repo_id)
    ep_of = np.asarray(ds.hf_dataset["episode_index"])
    acts = np.asarray(ds.hf_dataset["actions"], np.float32)
    data = []
    for e in sorted(set(ep_of.tolist())):
        rows = np.flatnonzero(ep_of == e)
        seg = segs[int(e)]
        for i in sample_steps(len(rows), stride):
            x = ds[int(rows[i])]
            data.append(({c: x[c].numpy() for c in cams}, x["state"].numpy(), x["task"],
                         chunk_targets(acts[rows], i, H), {g: seg.get(g) for g in GROUPS}))
    return data, cams, index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-root", required=True, help="dir of step subdirs; every step is evaluated")
    ap.add_argument("--steps", default="", help="comma list of steps (default: all)")
    ap.add_argument("--config-name", default="pi05_robotwin_skill_wristhead")
    ap.add_argument("--repo-id", default="local/robotwin_skill_wristhead_train",
                    help="training dataset id: selects the norm stats stored in the checkpoint assets")
    ap.add_argument("--val-repo-id", default="local/robotwin_skill_wristhead_val")
    ap.add_argument("--cameras", default="", help="comma list fed to the model (default: the val set's image keys)")
    ap.add_argument("--stride", type=int, default=5, help="evaluate every N-th step of each segment (0.06 s steps)")
    ap.add_argument("--action-horizon", type=int, default=16)
    ap.add_argument("--lora", action="store_true", help="checkpoints come from a --lora training run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not 1 <= a.stride <= 1000 or not 1 <= a.action_horizon <= 100:
        raise SystemExit("--stride in [1, 1000], --action-horizon in [1, 100]")
    pi05_rlbench.env_defaults(REPO)
    steps = sorted(int(s) for s in (a.steps.split(",") if a.steps else
                                    (os.listdir(a.ckpt_root) if os.path.isdir(a.ckpt_root) else [])) if str(s).isdigit())
    if a.dry_run:
        from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
        root = HF_LEROBOT_HOME / a.val_repo_id
        info = json.load(open(root / "meta" / "info.json"))
        index = json.load(open(f"{root}_segments.json"))
        lens = [s["frames"] for s in index["segments"]]
        print(json.dumps({"val": str(root), "segments": len(lens), "frames": info["total_frames"],
                          "samples": sum(len(sample_steps(n, a.stride)) for n in lens),
                          "cameras": [k for k, v in info["features"].items() if v["dtype"] in ("image", "video")],
                          "checkpoints": steps, "config": a.config_name}, indent=1))
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    data, cams, index = load_val(a.val_repo_id, a.stride, a.action_horizon)
    cams = a.cameras.split(",") if a.cameras else cams
    from openpi.policies import policy_config
    cfg = pi05_rlbench.register(pi05_rlbench.make_train_config(
        repo_id=a.repo_id, action_horizon=a.action_horizon, lora=a.lora, cameras=tuple(cams), config_name=a.config_name))
    G = np.stack([d[3] for d in data])
    S = np.stack([d[1] for d in data])
    meta = [d[4] for d in data]
    hold = np.broadcast_to(S[:, None, :], G.shape).copy()
    hold[..., 9] = S[:, None, 9] > 0.5                       # hold also keeps the gripper state
    res = {"val_repo_id": a.val_repo_id, "val_eps": index.get("val_eps"), "n_samples": len(data), "stride": a.stride,
           "action_horizon": a.action_horizon, "cameras": cams, "note": "imitation error on unseen scene seeds, "
           "not task success", "hold_current_pose": summarize(*errors(hold, G), meta), "checkpoints": {}}
    print("hold", {k: round(v, 4) for k, v in res["hold_current_pose"].items() if not isinstance(v, dict)}, flush=True)
    for s in steps:
        policy = policy_config.create_trained_policy(cfg, os.path.join(a.ckpt_root, str(s)))
        P = np.stack([np.asarray(policy.infer({**d[0], "state": d[1], "prompt": d[2]})["actions"])[:a.action_horizon, :10]
                      for d in data])
        r = summarize(*errors(P, G), meta)
        res["checkpoints"][s] = r
        print(s, {k: round(v, 4) for k, v in r.items() if not isinstance(v, dict)}, flush=True)
        del policy
        json.dump(res, open(a.out, "w"), indent=1)
    if res["checkpoints"]:
        best = min(res["checkpoints"], key=lambda s: res["checkpoints"][s]["pos_m_mean"]
                   + 0.1 * res["checkpoints"][s]["rot_rad_mean"])
        res["best_step"] = best
        res["selection"] = "val pos_m_mean + 0.1 * rot_rad_mean (0.1 m per rad)"
    json.dump(res, open(a.out, "w"), indent=1)
    print("best", res.get("best_step"), "->", a.out)


if __name__ == "__main__":
    main()

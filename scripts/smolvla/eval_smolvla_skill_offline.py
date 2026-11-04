#!/usr/bin/env python3
"""Offline held-out action error of a single-arm SmolVLA skill checkpoint (no simulator).

For every frame k (or every --stride-th) of the val / test split: predict the H-step chunk from the frame's images,
state and prompt, and compare it with the stored derived targets actions[k:k+H] of the same segment (steps past the
segment end excluded). Errors in the export's frame (entry or world; the split's frame must match the checkpoint's):
position L2 (m), rotation geodesic angle (deg), gripper command accuracy (threshold 0.5). Both are rigid-transform
invariant, so entry-frame and world-frame checkpoints compare directly. Splits exported with --pre-entry-frames are
reported over all frames ("all") and over the frames from the entry on ("from_entry", the old protocol). Baseline: hold the current pose (state repeated, gripper = closedness > 0.5).
The gripper slots of state and target actions are converted as the checkpoint was trained (gripper_state binary |
continuous from its contract, gripper_action direction | commanded from train_config.json; legacy checkpoints are
continuous + commanded). Flow-matching noise is seeded, so a rerun gives the same numbers.

  ~/miniconda3/envs/smolvla/bin/python scripts/smolvla/eval_smolvla_skill_offline.py \\
      --config configs/train/smolvla_place_mug_cardbox.yaml --checkpoint runs/smolvla/<run>/checkpoint_001000
  ... --dry-run     # data and config check only
"""

import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from entry_vla.deploy.smolvla_io import (GRIPPER_MAX_OPENING_M, check_frame, resolve_checkpoint_frame,  # noqa: E402
                                         resolve_checkpoint_gripper_state)
from entry_vla.policies.smolvla_skill import (apply_gripper_state, chunk_errors, chunk_indices, load_split,  # noqa: E402
                                              pre_entry_mask, split_frame, summarize_by)
from entry_vla.utils.cli_config import apply_yaml_defaults  # noqa: E402


def hold_baseline(state, H):
    b = np.repeat(state[:, None], H, 1).copy()
    b[..., 9] = (state[:, None, 9] > 0.5).astype(np.float32)
    return b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML file, section 'eval:'")
    ap.add_argument("--checkpoint", default=None, help="checkpoint dir written by train_smolvla_skill.py")
    ap.add_argument("--splits", nargs="+", default=[], metavar="NAME=ROOT", help="e.g. val=data/... test=data/...")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--stride", type=int, default=1, help="evaluate every n-th frame")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="JSON report (default <checkpoint>/offline_eval.json)")
    ap.add_argument("--dry-run", action="store_true")
    apply_yaml_defaults(ap, "eval", argv)
    a = ap.parse_args(argv)
    splits = dict(s.split("=", 1) for s in a.splits)
    if not splits or not a.checkpoint:
        ap.error("--splits and --checkpoint are required")
    cfg_path = os.path.join(a.checkpoint, "..", "train_config.json")
    tc = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    H, cams = tc.get("horizon"), tc.get("cameras")
    ck_frame, ck_src = resolve_checkpoint_frame(a.checkpoint, REPO)
    g_mode, g_margin, g_src = resolve_checkpoint_gripper_state(a.checkpoint)
    g_max = float(tc.get("gripper_max_opening_m", GRIPPER_MAX_OPENING_M))
    g_act = tc.get("gripper_action", "commanded")          # runs before the option: the demo's commanded gripper
    g_eps = tc.get("gripper_motion_eps_m")
    grip = {"gripper_state": g_mode, "closed_margin_m": g_margin, "gripper_state_source": g_src,
            "gripper_action": g_act, "gripper_motion_eps_m": g_eps}

    def load(root, decode_images=True):
        return apply_gripper_state(load_split(root, decode_images=decode_images), g_mode, g_max, g_margin, g_act, g_eps)

    metas = {k: load(v, decode_images=False) for k, v in splits.items()}
    for k, d in metas.items():
        check_frame(split_frame(d), ck_frame, f"split {k} vs checkpoint")
    if a.dry_run:
        print(json.dumps({"checkpoint": a.checkpoint, "train_config_found": bool(tc), "horizon": H, "cameras": cams,
                          "frame": ck_frame, "frame_source": ck_src, **grip,
                          "splits": {k: {"frames": len(d["state"]), "pre_entry_rows": int(pre_entry_mask(d).sum())}
                                     for k, d in metas.items()}}))
        return 0
    import torch
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla import SmolVLAPolicy
    if a.device.startswith("cuda"):
        torch.cuda.set_device(a.device)     # config.json stores 'cuda' (lerobot rejects 'cuda:N' there)
    policy = SmolVLAPolicy.from_pretrained(a.checkpoint)
    policy.config.device = a.device
    policy.to(a.device).eval()
    H, cams = policy.config.chunk_size, [k.split(".")[-1] for k in policy.config.image_features]
    ov = {"device_processor": {"device": a.device}}
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.checkpoint, preprocessor_overrides=ov)
    report = {"checkpoint": a.checkpoint, "horizon": H, "cameras": cams, "stride": a.stride, "seed": a.seed,
              "frame": ck_frame, "frame_source": ck_src, **grip}
    for name, root in splits.items():
        d = load(root)
        idx, pad = chunk_indices(d["episode_index"], H)
        rows = np.arange(0, len(idx), a.stride)
        gt, pad = d["actions"][idx[rows]], pad[rows]
        preds = []
        g = torch.Generator(device=a.device).manual_seed(a.seed)
        for s in range(0, len(rows), a.batch_size):
            r = rows[s:s + a.batch_size]
            b = {"observation.state": torch.from_numpy(d["state"][r]), "task": [d["task"][i] for i in r]}
            for c in cams:
                b[f"observation.images.{c}"] = torch.from_numpy(d["images"][c][r]).permute(0, 3, 1, 2).float() / 255
            b = pre(b)
            noise = torch.randn((len(r), H, policy.config.max_action_dim), generator=g, device=a.device)
            with torch.no_grad():
                act = policy.predict_action_chunk(b, noise=noise)
            preds.append(post(act).float().cpu().numpy())
            policy.reset()
        P = np.concatenate(preds)
        seg_of = {int(s["lerobot_episode"]): s for s in d["segments"]}
        recs = [seg_of.get(int(d["episode_index"][i]), {}) for i in rows]
        hold = hold_baseline(d["state"][rows], H)
        post_entry = ~pre_entry_mask(d)[rows]
        rep = {"frames": int(len(rows)), "segments": int(len(set(d["episode_index"].tolist()))),
               "pre_entry_frames": int((~post_entry).sum())}
        for sub, m in (("all", np.ones(len(rows), bool)), ("from_entry", post_entry)):
            if not m.any():
                continue
            r_m = [r for r, k in zip(recs, m) if k]
            rep[sub] = {"model": chunk_errors(P[m], gt[m], pad[m]),
                        "hold_pose_baseline": chunk_errors(hold[m], gt[m], pad[m]),
                        "per_skill": summarize_by(r_m, P[m], gt[m], pad[m], "skill"),
                        "per_arm": summarize_by(r_m, P[m], gt[m], pad[m], "arm"), "frames": int(m.sum())}
        # top-level keys of the earlier report format = the from-entry protocol
        rep.update({k: rep["from_entry"][k] for k in ("model", "hold_pose_baseline", "per_skill", "per_arm")})
        report[name] = rep
        print(name, "all", json.dumps(rep["all"]["model"]), flush=True)
        print(name, "from_entry", json.dumps(rep["from_entry"]["model"]), flush=True)
    out = a.out or os.path.join(a.checkpoint, "offline_eval.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

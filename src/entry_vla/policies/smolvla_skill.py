"""Single-arm SmolVLA on the RoboTwin skill-phase datasets (scripts/pi05/export_pi05_skill_lerobot.py).

Data contract (one LeRobot episode = one VLA phase of one skill, one arm):
  wrist, head   RGB uint8 (H, W, 3): the skill arm's wrist camera and the egocentric head camera
  state  (10,)  measured TCP [xyz (m), rot6d, gripper] in the export's frame: the segment's entry-TCP frame
                (--frame entry) or the world frame (--frame world); "frame" in <root>_segments.json. The export's
                gripper slot is continuous closedness 0..1; the trainer maps it to binary 0 / 1 by default
                (apply_gripper_state: 1 = shut once the opening is > 0.5 mm below the max opening)
  actions (10,) derived target: measured TCP at k+1 in the same frame + gripper (binary, 1 = close): the export's
                commanded gripper, which the trainer by default replaces with the finger motion direction k -> k+1
                (inward = close, outward = open, still = previous; smolvla_io.direction_gripper_command)
  task          "<arm> arm: <vla_instruction>"
rot6d = the first two columns of R, row-major: [R00, R01, R10, R11, R20, R21] (pi05_rlbench.rot6d_xvla).
Optional pre-entry rows (export --pre-entry-frames): the first pre_entry_frames rows of a segment precede the
handoff (transit); pre_entry_mask() marks them so metrics can drop them.
Actions are absolute targets in a fixed per-segment frame, so an H-step chunk is a plain stack of
actions[k:k+H]; steps past the segment end repeat the last action and are marked as padding.

The numpy helpers here have no torch / lerobot dependency (unit-tested offline); the torch Dataset is built lazily.
"""

from __future__ import annotations

import glob
import io
import json
import os
from typing import Any, Dict, List, Sequence

import numpy as np

STATE_DIM = ACTION_DIM = 10
CAMERAS = ("wrist", "head")


def rot6d_to_R(v: np.ndarray) -> np.ndarray:
    """(..., 6) [R00, R01, R10, R11, R20, R21] -> (..., 3, 3), Gram-Schmidt."""
    v = np.asarray(v, np.float64)
    a1, a2 = v[..., 0:5:2], v[..., 1:6:2]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8)
    a2 = a2 - np.sum(b1 * a2, -1, keepdims=True) * b1
    b2 = a2 / np.maximum(np.linalg.norm(a2, axis=-1, keepdims=True), 1e-8)
    return np.stack([b1, b2, np.cross(b1, b2)], -1)


def chunk_indices(episode_index: np.ndarray, horizon: int):
    """Per row: (H,) row indices of the action chunk within the same episode (clamped at its end) and the pad mask."""
    ep = np.asarray(episode_index)
    n = len(ep)
    last = np.empty(n, np.int64)
    for e in np.unique(ep):
        rows = np.flatnonzero(ep == e)
        if np.any(np.diff(rows) != 1):
            raise ValueError(f"episode {e} rows are not contiguous")
        last[rows] = rows[-1]
    raw = np.arange(n)[:, None] + np.arange(horizon)[None]
    pad = raw > last[:, None]
    return np.minimum(raw, last[:, None]), pad


def fit_stats(x: np.ndarray) -> Dict[str, np.ndarray]:
    """Mean / std over rows (std floored at 1e-6 so constant dims, e.g. a fixed entry-frame slot, do not blow up)."""
    x = np.asarray(x, np.float64)
    return {"mean": x.mean(0).astype(np.float32), "std": np.maximum(x.std(0), 1e-6).astype(np.float32),
            "min": x.min(0).astype(np.float32), "max": x.max(0).astype(np.float32)}


def chunk_errors(pred: np.ndarray, gt: np.ndarray, pad: np.ndarray) -> Dict[str, Any]:
    """pred, gt (N, H, 10), pad (N, H) -> position (m), rotation (deg) and gripper errors over valid steps."""
    valid = ~np.asarray(pad, bool)
    pos = np.linalg.norm(pred[..., :3] - gt[..., :3], axis=-1)
    Rp, Rg = rot6d_to_R(pred[..., 3:9]), rot6d_to_R(gt[..., 3:9])
    tr = np.einsum("...ij,...ij->...", Rp, Rg)                       # trace(Rp^T Rg)
    rot = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
    grip_ok = (pred[..., 9] > 0.5) == (gt[..., 9] > 0.5)
    out = {"n_chunks": int(len(pred)), "n_steps": int(valid.sum()),
           "pos_m_mean": float(pos[valid].mean()), "pos_m_median": float(np.median(pos[valid])),
           "rot_deg_mean": float(rot[valid].mean()), "grip_acc": float(grip_ok[valid].mean()),
           "first_step_pos_m_mean": float(pos[:, 0].mean()), "first_step_rot_deg_mean": float(rot[:, 0].mean()),
           "last_valid_pos_m_mean": float(np.mean([pos[i, np.flatnonzero(valid[i])[-1]] for i in range(len(pos))]))}
    return out


def load_split(root: str, segments_json: str | None = None, decode_images: bool = True) -> Dict[str, Any]:
    """Read an exported split (LeRobot v2.1 parquet written by lerobot 0.1.0) without lerobot.

    Returns state (N, 10), actions (N, 10), episode_index (N,), task strings (N,), images {cam: (N, H, W, 3) uint8}
    and the segment index (from <root>_segments.json)."""
    import pandas as pd
    files = sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root}/data")
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_values("index").reset_index(drop=True)
    tasks = {}
    with open(os.path.join(root, "meta", "tasks.jsonl")) as fh:
        for line in fh:
            t = json.loads(line)
            tasks[int(t["task_index"])] = t["task"]
    out = {"state": np.stack(df["state"].to_numpy()).astype(np.float32),
           "actions": np.stack(df["actions"].to_numpy()).astype(np.float32),
           "episode_index": df["episode_index"].to_numpy().astype(np.int64),
           "frame_index": df["frame_index"].to_numpy().astype(np.int64),
           "task": [tasks[int(i)] for i in df["task_index"]], "images": {}}
    if decode_images:
        from PIL import Image
        for cam in CAMERAS:
            if cam in df:
                out["images"][cam] = np.stack([np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB"))
                                               for c in df[cam]])
    seg = segments_json or f"{root.rstrip('/')}_segments.json"
    meta = json.load(open(seg)) if os.path.exists(seg) else {}
    out["segments"] = meta.get("segments", [])
    out["meta"] = {k: v for k, v in meta.items() if k != "segments"}
    return out


def split_frame(split: Dict[str, Any]) -> str:
    """'entry' | 'world' from the export index; raises when the index does not say (never guessed)."""
    f = split.get("meta", {}).get("frame")
    if f not in ("entry", "world"):
        raise ValueError(f"export index has no valid 'frame' (got {f!r}); re-export or pass it explicitly")
    return f


def apply_gripper_state(split: Dict[str, Any], mode: str, max_opening_m: float, margin_m: float,
                        action_mode: str = "commanded", eps_m: float | None = None) -> Dict[str, Any]:
    """Set the gripper slot (index 9) of the state to ``mode`` and of the actions to ``action_mode``, in place.

    The export stores continuous closedness 1 - opening / max_opening in the state; "binary" maps it to 1 (shut)
    where the opening is more than ``margin_m`` below the max opening, else 0 (smolvla_io.binarize_closedness).
    Actions: "commanded" keeps the export's commanded gripper (raises unless 0 / 1); "direction" replaces it by the
    finger motion direction from the continuous closedness (smolvla_io.direction_gripper_command; computed before
    the state is binarized)."""
    from ..deploy.smolvla_io import (GRIPPER_ACTIONS, GRIPPER_MOTION_EPS_M, GRIPPER_STATES, binarize_closedness,
                                     direction_gripper_command)
    if mode not in GRIPPER_STATES:
        raise ValueError(f"gripper state must be one of {GRIPPER_STATES}, got {mode!r}")
    if action_mode not in GRIPPER_ACTIONS:
        raise ValueError(f"gripper action must be one of {GRIPPER_ACTIONS}, got {action_mode!r}")
    if split.get("gripper_state") is not None:
        raise ValueError("gripper conversion already applied to this split")
    state = np.asarray(split["state"], np.float32).copy()
    actions = np.asarray(split["actions"], np.float32).copy()
    if action_mode == "commanded":
        if not np.isin(actions[:, 9], (0.0, 1.0)).all():
            raise ValueError(f"action gripper values not binary: {np.unique(actions[:, 9])[:10]}")
    elif action_mode == "continuous":
        # export --gripper-cmd continuous: closedness 1 - recorded command, kept as is (only range-checked)
        if not ((actions[:, 9] >= 0.0) & (actions[:, 9] <= 1.0)).all():
            raise ValueError(f"continuous action gripper outside [0, 1]: {actions[:, 9].min()}..{actions[:, 9].max()}")
    else:
        actions[:, 9] = direction_gripper_command(state[:, 9], split["episode_index"], max_opening_m, margin_m,
                                                  GRIPPER_MOTION_EPS_M if eps_m is None else eps_m)
    if mode == "binary":
        state[:, 9] = binarize_closedness(state[:, 9], max_opening_m, margin_m)
    split["state"], split["actions"] = state, actions
    split["gripper_state"], split["gripper_action"] = mode, action_mode
    return split


def pre_entry_mask(split: Dict[str, Any]) -> np.ndarray:
    """(N,) bool: rows before their segment's entry frame (frame_index < pre_entry_frames). Exports without the
    pre-entry option have no such rows. Raises when a LeRobot episode has no index record."""
    pre = {int(s["lerobot_episode"]): int(s.get("pre_entry_frames", 0)) for s in split.get("segments", [])}
    ep = np.asarray(split["episode_index"])
    missing = sorted(set(ep.tolist()) - set(pre))
    if missing:
        if any(pre.values()):
            raise ValueError(f"LeRobot episodes {missing[:5]} missing from the segment index")
        return np.zeros(len(ep), bool)
    return np.asarray(split["frame_index"]) < np.array([pre[int(e)] for e in ep])


def make_torch_dataset(split: Dict[str, Any], horizon: int, cameras: Sequence[str]):
    """torch Dataset of lerobot-style samples: observation.images.<cam> (3, H, W) float [0, 1], observation.state,
    action (H, 10), action_is_pad (H,), task (str). Normalisation happens in the SmolVLA pre-processor."""
    import torch

    idx, pad = chunk_indices(split["episode_index"], horizon)

    class _DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(idx)

        def __getitem__(self, i):
            s = {"observation.state": torch.from_numpy(split["state"][i]),
                 "action": torch.from_numpy(split["actions"][idx[i]]),
                 "action_is_pad": torch.from_numpy(pad[i]), "task": split["task"][i]}
            for c in cameras:
                s[f"observation.images.{c}"] = torch.from_numpy(split["images"][c][i]).permute(2, 0, 1).float() / 255.0
            return s

    return _DS(), idx, pad


def summarize_by(records: List[Dict[str, Any]], pred: np.ndarray, gt: np.ndarray, pad: np.ndarray,
                 key: str) -> Dict[str, Any]:
    groups: Dict[str, List[int]] = {}
    for i, r in enumerate(records):
        groups.setdefault(str(r.get(key)), []).append(i)
    return {g: chunk_errors(pred[ix], gt[ix], pad[ix]) for g, ix in sorted(groups.items())}

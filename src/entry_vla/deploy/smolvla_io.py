"""Image preprocessing and the checkpoint frame contract shared by the SmolVLA skill client and server (numpy +
OpenCV only, no scipy / torch, so the server's ``smolvla`` env can import it)."""

from __future__ import annotations

import json
import os
from typing import Optional, Tuple

import numpy as np

IMAGE_HW = (240, 320)                # export_pi05_skill_lerobot.py --image-hw (the SmolVLA training size)


def prepare_image(img: np.ndarray, hw: Tuple[int, int] = IMAGE_HW, jpeg_quality: Optional[int] = 95) -> np.ndarray:
    """uint8 (H, W, 3) RGB -> float32 (3, h, w) in [0, 1]: optional JPEG round trip (the demos' HDF5 codec), then
    INTER_AREA resize to the training size (export_pi05_skill_lerobot.py --image-hw)."""
    import cv2
    img = np.ascontiguousarray(np.asarray(img, np.uint8))
    if jpeg_quality:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        img = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if img.shape[:2] != tuple(hw):
        img = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    return (img.astype(np.float32) / 255.0).transpose(2, 0, 1)


FRAMES = ("entry", "world")
CONTRACT_FILE = "entry_vla_contract.json"      # written into each checkpoint by train_smolvla_skill.py


def resolve_checkpoint_frame(ckpt: str, repo_root: Optional[str] = None) -> Tuple[Optional[str], str]:
    """State / action frame of a SmolVLA skill checkpoint: (``"entry"`` | ``"world"`` | None, where it came from).

    Looked up in order: <ckpt>/entry_vla_contract.json, <ckpt>/../train_config.json "frame", and the "frame" of the
    export index of train_config.json's train_root (checkpoints trained before the contract file existed; the old
    place_mug_cardbox run resolves to "entry" this way). None when nothing states it: callers must then get the
    frame explicitly (never assumed)."""
    def _load(p):
        try:
            with open(p) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    c = _load(os.path.join(ckpt, CONTRACT_FILE))
    if c and c.get("frame") in FRAMES:
        return c["frame"], CONTRACT_FILE
    tc_path = os.path.join(ckpt, "..", "train_config.json")
    tc = _load(tc_path)
    if tc and tc.get("frame") in FRAMES:
        return tc["frame"], "train_config.json"
    if tc and tc.get("train_root"):
        root = tc["train_root"].rstrip("/")
        cands = [root] if os.path.isabs(root) else [os.path.join(repo_root or os.getcwd(), root)]
        for r in cands:
            idx = _load(f"{r}_segments.json")
            if idx and idx.get("frame") in FRAMES:
                return idx["frame"], f"{os.path.basename(r)}_segments.json (train_root of train_config.json)"
    return None, "no frame in the checkpoint contract, train_config.json or the train export index"


def check_frame(declared: Optional[str], resolved: Optional[str], what: str = "SmolVLA checkpoint") -> str:
    """One explicit frame from a declared value (config / flag) and a resolved one (metadata): they must agree,
    and at least one must exist."""
    for f in (declared, resolved):
        if f is not None and f not in FRAMES:
            raise ValueError(f"frame must be one of {FRAMES}, got {f!r}")
    if declared and resolved and declared != resolved:
        raise ValueError(f"{what}: frame {declared!r} declared but the checkpoint metadata says {resolved!r}")
    if not (declared or resolved):
        raise ValueError(f"{what}: frame unknown; set it explicitly (entry | world)")
    return declared or resolved


# Gripper slot (index 9) of the 10D state. "continuous": closedness = 1 - opening / max opening (the export, first
# runs). "binary": 1 (shut) as soon as the opening is more than CLOSED_MARGIN_M below the max opening, else 0 (open);
# a grasp on an object never closes the fingers fully, so any opening below max - margin counts as shut. Actions'
# gripper slot is binary in every export (commanded gripper, 1 = close).
GRIPPER_STATES = ("continuous", "binary")
CLOSED_MARGIN_M = 0.005
GRIPPER_MAX_OPENING_M = 0.08          # both fingers (2 x 0.04 m, export --finger-max-opening)


def binarize_closedness(closedness, max_opening_m: float = GRIPPER_MAX_OPENING_M,
                        margin_m: float = CLOSED_MARGIN_M) -> np.ndarray:
    """Continuous closedness c = 1 - opening / max_opening -> 1.0 where opening < max_opening - margin, else 0.0
    (equivalently c > margin / max_opening)."""
    if not 0.0 < margin_m < max_opening_m:
        raise ValueError(f"need 0 < margin ({margin_m}) < max opening ({max_opening_m})")
    return (np.asarray(closedness, np.float64) > margin_m / max_opening_m).astype(np.float32)


def gripper_state_value(opening_m: float, mode: str, max_opening_m: float = GRIPPER_MAX_OPENING_M,
                        margin_m: float = CLOSED_MARGIN_M) -> float:
    """Measured opening (m, both fingers) -> the state's gripper slot under ``mode``."""
    c = float(np.clip(1.0 - opening_m / max_opening_m, 0.0, 1.0))
    if mode == "continuous":
        return c
    if mode == "binary":
        return float(binarize_closedness(c, max_opening_m, margin_m))
    raise ValueError(f"gripper state must be one of {GRIPPER_STATES}, got {mode!r}")


def resolve_checkpoint_gripper_state(ckpt: str) -> Tuple[str, float, str]:
    """(mode, closed margin m, source) of a SmolVLA skill checkpoint, from <ckpt>/entry_vla_contract.json or
    <ckpt>/../train_config.json. Checkpoints trained before the option existed were continuous: returned as such
    and labelled legacy."""
    for p, name in ((os.path.join(ckpt, CONTRACT_FILE), CONTRACT_FILE),
                    (os.path.join(ckpt, "..", "train_config.json"), "train_config.json")):
        try:
            with open(p) as fh:
                c = json.load(fh)
        except (OSError, ValueError):
            continue
        if c.get("gripper_state") in GRIPPER_STATES:
            return c["gripper_state"], float(c.get("closed_margin_m", CLOSED_MARGIN_M)), name
    return "continuous", CLOSED_MARGIN_M, "legacy checkpoint without gripper_state (continuous closedness)"


def check_gripper_state(declared: Optional[str], resolved: Optional[str], what: str = "SmolVLA checkpoint") -> str:
    """Declared (config) and resolved (checkpoint / server) gripper-state modes must agree; resolved wins if alone."""
    for g in (declared, resolved):
        if g is not None and g not in GRIPPER_STATES:
            raise ValueError(f"gripper state must be one of {GRIPPER_STATES}, got {g!r}")
    if declared and resolved and declared != resolved:
        raise ValueError(f"{what}: gripper state {declared!r} declared but the checkpoint metadata says {resolved!r}")
    return declared or resolved or "continuous"

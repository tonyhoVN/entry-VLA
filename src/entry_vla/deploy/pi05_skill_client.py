"""Client for the one-arm pi0.5 skill policy trained on the RoboTwin skill export (scripts/pi05/export_pi05_skill_lerobot.py),
served by scripts/pi05/pi05_policy_server.py with ``--cameras wrist,head --entry-relative``.

Request (same layout as the export, world frame; the server moves state and actions into the entry frame):
  images       {"head": egocentric head RGB, "wrist": the skill arm's wrist RGB}, uint8 (H, W, 3)
  proprio      (10,) measured TCP [xyz, rot6d = R[:, :2] row-major, gripper closedness = 1 - opening / max opening]
  entry_pose   (10,) TCP at the planner -> VLA handoff, same layout
  instruction  "<arm> arm: <vla_instruction>" (the export's arm-prefixed prompt)
Reply: actions (H, 10) absolute TCP targets in the world frame, one per 0.06 s step (the export's frame spacing), and
the commanded gripper (1 = close; trained on binary targets, thresholded here at ``gripper_threshold``).
pi0.5 keeps no history, so reset() has nothing to clear.
"""

from __future__ import annotations

import time
from multiprocessing.connection import Client
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..sim.contracts import Observation
from .components import ArmPolicy


def tcp10(T: np.ndarray, closedness: float) -> np.ndarray:
    """4x4 TCP -> (10,) [xyz, R00, R01, R10, R11, R20, R21, closedness] (pi05_rlbench.rot6d_xvla layout)."""
    T = np.asarray(T, np.float64)
    return np.r_[T[:3, 3], T[:3, :2].reshape(6), float(closedness)].astype(np.float32)


def T_from10(v: np.ndarray) -> np.ndarray:
    """Inverse of tcp10 for the pose part (Gram-Schmidt on the two columns)."""
    v = np.asarray(v, np.float64)
    a1, a2 = v[3:9:2], v[4:9:2]
    b1 = a1 / max(np.linalg.norm(a1), 1e-8)
    a2 = a2 - b1.dot(a2) * b1
    b2 = a2 / max(np.linalg.norm(a2), 1e-8)
    T = np.eye(4)
    T[:3, :3] = np.stack([b1, b2, np.cross(b1, b2)], -1)
    T[:3, 3] = v[:3]
    return T


class Pi05SkillArmPolicy(ArmPolicy):
    name = "pi05_skill"
    is_vla = True

    def __init__(self, port: int, authkey: str, checkpoint_id: str, head_camera: str = "head_camera",
                 wrist_cameras: Optional[Dict[str, str]] = None, finger_max_opening: float = 0.04,
                 gripper_threshold: float = 0.5, timeout_s: float = 120.0, frame: Optional[str] = None):
        self.conn = Client(("localhost", int(port)), authkey=authkey.encode())
        # the checkpoint's state/action frame as declared in the config: the client always sends world-frame poses and
        # gets world-frame targets back; an entry-frame checkpoint needs the server's --entry-relative (it converts)
        if frame not in (None, "entry", "world"):
            raise ValueError(f"frame must be entry or world, got {frame!r}")
        self.frame = frame or "entry"
        self.trial_seed: Optional[int] = None      # recorded only: the pi0.5 server has no per-trial noise reseed
        self.checkpoint_id, self.head = checkpoint_id, head_camera
        self.wrist = wrist_cameras or {"left": "left_camera", "right": "right_camera"}
        self.max_width, self.thr, self.timeout = 2.0 * finger_max_opening, float(gripper_threshold), float(timeout_s)
        self.latency: list = []
        self.log: list = []          # per query: step, arm, predicted closedness of the chunk (diagnostics)

    def closedness(self, obs: Observation, arm: str) -> float:
        w = obs.arms[arm].gripper_width
        if w is None:
            raise ValueError(f"{arm} gripper width unavailable; the skill policy's state needs it")
        return float(np.clip(1.0 - w / self.max_width, 0.0, 1.0))

    def reset(self, arm: str) -> None:
        pass

    def act(self, obs: Observation, arm: str, instruction: str, entry: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c = self.closedness(obs, arm)
        req = {"images": {"head": obs.cameras[self.head].rgb, "wrist": obs.cameras[self.wrist[arm]].rgb},
               "proprio": tcp10(obs.arms[arm].T_WE, c), "entry_pose": tcp10(entry, c),
               "instruction": f"{arm} arm: {instruction}"}
        t0 = time.perf_counter()
        self.conn.send(req)
        if not self.conn.poll(self.timeout):
            raise TimeoutError(f"pi0.5 skill server did not answer in {self.timeout} s")
        rep = self.conn.recv()
        self.latency.append(time.perf_counter() - t0)
        A = np.asarray(rep["actions"], np.float64).reshape(-1, 10)
        self.log.append({"step": obs.step, "arm": arm, "closedness_pred": np.round(A[:, 9], 3).tolist(),
                         "closedness_now": round(c, 3)})
        return np.stack([T_from10(a) for a in A]), (A[:, 9] < self.thr).astype(np.float64)   # 1 = open

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "checkpoint_id": self.checkpoint_id, "is_vla": True, "head": self.head,
                "wrist": self.wrist, "gripper_threshold": self.thr, "frame": self.frame,
                "trial_seed": self.trial_seed, "queries": len(self.latency),
                "mean_latency_s": float(np.mean(self.latency)) if self.latency else None}

    def close(self) -> None:
        self.conn.close()

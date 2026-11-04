"""One-arm SmolVLA skill policy for the deployment runtime (checkpoint of scripts/smolvla/train_smolvla_skill.py),
served by scripts/smolvla/smolvla_policy_server.py in the ``smolvla`` env (lerobot 0.6.1), because the simulator
runs in another env.

Contract (docs/IMPLEMENTATION_STATUS.md, place_mug_cardbox SmolVLA):
  images   observation.images.wrist = the skill arm's wrist RGB, observation.images.head = head RGB; the server
           resizes to 240 x 320 (INTER_AREA, as the export) and feeds float [0, 1] CHW
  state    (10,) measured TCP [xyz, rot6d = R[:, :2] row-major, closedness = 1 - opening / 0.08 m] in the frame of the
           measured TCP at the planner -> VLA handoff (identity pose at the first query)
  prompt   "<left|right> arm: <instruction>"
  output   (16, 10) absolute next-TCP targets in that entry frame + gripper command (> 0.5 = close), 0.06 s per step
World targets: T_W = T_W,entry @ T_entry(a) (= pi05_rlbench.from_entry_frame(entry, a)). The entry frame is the
``entry`` pose the runtime passes to ``act``: the measured TCP after stop, settle and flush (runtime.SkillRun).
``reset(arm)`` (called by the runtime at every handoff) clears the server policy's history (policy.reset()).

The state / action conversions are numpy only (unit-tested offline); the transport is a multiprocessing connection
or, in tests, any callable ``request -> reply``.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from ..sim.contracts import Observation
from .components import ArmPolicy
from .pi05_skill_client import T_from10, tcp10
from .smolvla_io import IMAGE_HW, prepare_image  # noqa: F401  (re-exported; the server imports smolvla_io only)

FINGER_MAX_OPENING_M = 0.04          # per finger; closedness = 1 - opening / (2 * this), as the export


def entry_state10(T_entry: np.ndarray, T_now: np.ndarray, closedness: float) -> np.ndarray:
    """(10,) state in the entry frame: tcp10(inv(T_entry) @ T_now)."""
    return tcp10(np.linalg.inv(np.asarray(T_entry, np.float64)) @ np.asarray(T_now, np.float64), closedness)


def actions_to_world(T_entry: np.ndarray, A: np.ndarray, threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """(H, 10) entry-frame actions -> world TCP targets (H, 4, 4) and gripper commands (H,) with 1 = open
    (sim.contracts convention; the policy's last dim is 1 = close)."""
    A = np.asarray(A, np.float64).reshape(-1, 10)
    T_entry = np.asarray(T_entry, np.float64)
    T = np.stack([T_entry @ T_from10(a) for a in A])
    return T, (A[:, 9] <= threshold).astype(np.float64)


def connect(port: int, authkey: str, host: str = "localhost") -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Request/reply callable over a multiprocessing connection (scripts/smolvla/smolvla_policy_server.py)."""
    from multiprocessing.connection import Client
    conn = Client((host, int(port)), authkey=authkey.encode())

    def call(req, timeout_s=120.0):
        conn.send(req)
        if not conn.poll(timeout_s):
            raise TimeoutError(f"SmolVLA server did not answer in {timeout_s} s")
        rep = conn.recv()
        if "error" in rep:
            raise RuntimeError(f"SmolVLA server: {rep['error']}")
        return rep

    call.close = conn.close                     # type: ignore[attr-defined]
    return call


class SmolVLASkillArmPolicy(ArmPolicy):
    name = "smolvla_skill"
    is_vla = True

    def __init__(self, transport: Callable[..., Dict[str, Any]], checkpoint_id: str, head_camera: str = "head_camera",
                 wrist_cameras: Optional[Dict[str, str]] = None, finger_max_opening: float = FINGER_MAX_OPENING_M,
                 gripper_threshold: float = 0.5, timeout_s: float = 120.0, server_info: Optional[Dict] = None):
        self.call, self.checkpoint_id, self.head = transport, checkpoint_id, head_camera
        self.wrist = wrist_cameras or {"left": "left_camera", "right": "right_camera"}
        self.max_width, self.thr, self.timeout = 2.0 * finger_max_opening, float(gripper_threshold), float(timeout_s)
        self.server_info = server_info or {}
        self.latency: list = []
        self.log: list = []           # per query: step, arm, closedness now / predicted (diagnostics)
        self.resets: list = []
        self._first = {}
        self.trial_seed: Optional[int] = None      # sent with every reset: the server reseeds its noise generator

    def closedness(self, obs: Observation, arm: str) -> float:
        w = obs.arms[arm].gripper_width
        if w is None:
            raise ValueError(f"{arm} gripper width unavailable; the skill policy's state needs it")
        return float(np.clip(1.0 - w / self.max_width, 0.0, 1.0))

    def reset(self, arm: str) -> None:
        self.call({"cmd": "reset", "arm": arm, "seed": self.trial_seed}, self.timeout)
        self.resets.append(arm)
        self._first[arm] = True

    def act(self, obs: Observation, arm: str, instruction: str, entry: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c = self.closedness(obs, arm)
        state = entry_state10(entry, obs.arms[arm].T_WE, c)
        req = {"cmd": "act", "images": {"wrist": obs.cameras[self.wrist[arm]].rgb, "head": obs.cameras[self.head].rgb},
               "state": state, "task": f"{arm} arm: {instruction}"}
        t0 = time.perf_counter()
        rep = self.call(req, self.timeout)
        self.latency.append(time.perf_counter() - t0)
        A = np.asarray(rep["actions"], np.float64).reshape(-1, 10)
        row = {"step": obs.step, "arm": arm, "closedness_now": round(c, 3),
               "closedness_pred": np.round(A[:, 9], 3).tolist(), "server_latency_s": rep.get("latency_s")}
        if self._first.pop(arm, False):         # first query after the handoff: state must be the identity pose
            row["state0_pos_m"] = float(np.linalg.norm(state[:3]))
            row["state0_rot6d_err"] = float(np.abs(state[3:9] - np.array([1, 0, 0, 1, 0, 0])).max())
        self.log.append(row)
        return actions_to_world(entry, A, self.thr)

    def describe(self) -> Dict[str, Any]:
        lat = np.asarray(self.latency, float)
        return {"name": self.name, "checkpoint_id": self.checkpoint_id, "is_vla": True, "head": self.head,
                "wrist": self.wrist, "gripper_threshold": self.thr, "frame": "measured TCP at the handoff",
                "server": self.server_info, "queries": int(len(lat)),
                "mean_latency_s": float(lat.mean()) if len(lat) else None,
                "p95_latency_s": float(np.percentile(lat, 95)) if len(lat) else None}

    def close(self) -> None:
        close = getattr(self.call, "close", None)
        if callable(close):
            close()

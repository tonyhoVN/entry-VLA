"""One-arm SmolVLA skill policy for the deployment runtime (checkpoint of scripts/smolvla/train_smolvla_skill.py),
served by scripts/smolvla/smolvla_policy_server.py in the ``smolvla`` env (lerobot 0.6.1), because the simulator
runs in another env.

Contract (docs/IMPLEMENTATION_STATUS.md, place_mug_cardbox SmolVLA):
  images   observation.images.wrist = the skill arm's wrist RGB, observation.images.head = head RGB; the server
           resizes to 240 x 320 (INTER_AREA, as the export) and feeds float [0, 1] CHW
  state    (10,) measured TCP [xyz, rot6d = R[:, :2] row-major, gripper] in the checkpoint's frame; gripper per the
           checkpoint's gripper_state: binary (default since 2026-11-04) = 1 (shut) when the measured opening is more
           than closed_margin_m (0.5 mm) below the max opening 0.08 m, else 0; continuous (earlier runs) =
           1 - opening / 0.08 m. Frame:
             entry  the measured TCP at the planner -> VLA handoff (identity pose at the first query; first run)
             world  the world frame (absolute TCP pose; export --frame world)
  prompt   "<left|right> arm: <instruction>", or the bare "<instruction>" for checkpoints trained without the arm
           prefix (server info arm_prompt = false; since 2026-11-07)
  output   (16, 10) absolute next-TCP targets in the same frame + gripper command (trained on binary 0/1 targets:
           the finger motion direction, inward = close / outward = open, or the demo command for earlier runs;
           > gripper_threshold = close, sent to the robot as binary), 0.06 s per step
World targets: entry frame T_W = T_W,entry @ T_entry(a) (= pi05_rlbench.from_entry_frame(entry, a)); world frame
T_W = T(a). The entry frame is the ``entry`` pose the runtime passes to ``act``: the measured TCP after stop, settle
and flush (runtime.SkillRun); a world-frame policy ignores it for the transform (the handoff still happens there).
The frame comes from the checkpoint metadata reported by the server (smolvla_io.resolve_checkpoint_frame) and/or the
deploy config (robotwin.policy.frame); both are checked against each other and one of them is required. The gripper
mode comes the same way (server info gripper_state / robotwin.policy.gripper_state, must agree); a server without it
predates the option and serves continuous checkpoints.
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
from .smolvla_io import (CLOSED_MARGIN_M, IMAGE_HW, check_frame, check_gripper_state,  # noqa: F401  (re-exported)
                         format_task, gripper_state_value, prepare_image)

FINGER_MAX_OPENING_M = 0.04          # per finger; closedness = 1 - opening / (2 * this), as the export


def entry_state10(T_entry: np.ndarray, T_now: np.ndarray, closedness: float) -> np.ndarray:
    """(10,) state in the entry frame: tcp10(inv(T_entry) @ T_now)."""
    return tcp10(np.linalg.inv(np.asarray(T_entry, np.float64)) @ np.asarray(T_now, np.float64), closedness)


def policy_state10(frame: str, T_entry: np.ndarray, T_now: np.ndarray, closedness: float) -> np.ndarray:
    """(10,) state for a checkpoint trained in ``frame`` ("entry" | "world")."""
    if frame == "entry":
        return entry_state10(T_entry, T_now, closedness)
    if frame == "world":
        return tcp10(np.asarray(T_now, np.float64), closedness)
    raise ValueError(f"frame must be entry or world, got {frame!r}")


def policy_actions_to_world(frame: str, T_entry: np.ndarray, A: np.ndarray,
                            threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """(H, 10) actions in ``frame`` -> world TCP targets (H, 4, 4) and gripper commands (H,) with 1 = open."""
    if frame == "entry":
        return actions_to_world(T_entry, A, threshold)
    if frame == "world":
        return actions_to_world(np.eye(4), A, threshold)
    raise ValueError(f"frame must be entry or world, got {frame!r}")


def actions_to_world(T_entry: np.ndarray, A: np.ndarray, threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """(H, 10) entry-frame actions -> world TCP targets (H, 4, 4) and gripper commands (H,) with 1 = open
    (sim.contracts convention; the policy's last dim is 1 = close)."""
    A = np.asarray(A, np.float64).reshape(-1, 10)
    T_entry = np.asarray(T_entry, np.float64)
    T = np.stack([T_entry @ T_from10(a) for a in A])
    return T, (A[:, 9] <= threshold).astype(np.float64)


def _loads_compat(buf: bytes) -> Any:
    """Unpickle a server reply. A numpy >= 2 server pickles arrays under ``numpy._core``; a numpy 1.x client (the
    system python of ROS 2 Humble has 1.21) only has ``numpy.core``, so those module paths are remapped."""
    import io
    import pickle

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("numpy._core") and int(np.__version__.split(".")[0]) < 2:
                module = "numpy.core" + module[len("numpy._core"):]
            return super().find_class(module, name)

    return _Unpickler(io.BytesIO(buf)).load()


def connect(port: int, authkey: str, host: str = "localhost",
            connect_timeout_s: Optional[float] = None) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Request/reply callable over a multiprocessing connection (scripts/smolvla/smolvla_policy_server.py).

    The server serves one client at a time. A second client's TCP connection still succeeds (through an ssh tunnel
    too), but its authentication handshake waits until the first client disconnects, and multiprocessing's Client has
    no timeout. ``connect_timeout_s`` bounds that wait and raises a TimeoutError that says so (None = wait forever)."""
    from multiprocessing.connection import Client
    if connect_timeout_s is None:
        conn = Client((host, int(port)), authkey=authkey.encode())
    else:
        import threading
        box: Dict[str, Any] = {}

        def _open():
            try:
                c = Client((host, int(port)), authkey=authkey.encode())
            except BaseException as e:          # noqa: BLE001 (re-raised in the caller)
                box["err"] = e
                return
            if box.get("abandoned"):
                c.close()                       # the caller gave up: do not keep the server busy with this one
            else:
                box["conn"] = c

        th = threading.Thread(target=_open, daemon=True, name="smolvla_connect")
        th.start()
        th.join(float(connect_timeout_s))
        if th.is_alive():
            box["abandoned"] = True
            raise TimeoutError(
                f"SmolVLA server at {host}:{port} took the connection but did not answer the handshake in "
                f"{connect_timeout_s} s. It serves one client at a time, so another client still holds it: an older "
                f"notebook kernel, or this kernel's previous session (call s.close() before a new DeploySession), or "
                f"another script. Close that client or restart the server.")
        if "err" in box:
            raise box["err"]
        conn = box["conn"]

    def call(req, timeout_s=120.0):
        conn.send(req)
        if not conn.poll(timeout_s):
            raise TimeoutError(f"SmolVLA server did not answer in {timeout_s} s")
        rep = _loads_compat(conn.recv_bytes())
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
                 gripper_threshold: float = 0.5, timeout_s: float = 120.0, server_info: Optional[Dict] = None,
                 frame: Optional[str] = None, gripper_state: Optional[str] = None):
        self.call, self.checkpoint_id, self.head = transport, checkpoint_id, head_camera
        self.wrist = wrist_cameras or {"left": "left_camera", "right": "right_camera"}
        self.max_width, self.thr, self.timeout = 2.0 * finger_max_opening, float(gripper_threshold), float(timeout_s)
        self.server_info = server_info or {}
        # declared (config) vs the checkpoint metadata the server resolved; must agree. A server that predates the
        # frame metadata (no "frame" key in its info) only served entry-frame checkpoints: entry, recorded as such.
        if frame is None and server_info is not None and "frame" not in self.server_info:
            self.frame, self.frame_source = "entry", "legacy server without frame metadata (entry-frame only)"
        else:
            self.frame = check_frame(frame, self.server_info.get("frame"), f"SmolVLA checkpoint {checkpoint_id}")
            self.frame_source = "config+server" if frame and self.server_info.get("frame") else \
                "config" if frame else "server checkpoint metadata"
        # gripper slot of the state: binary | continuous, declared (config) vs server-reported checkpoint metadata
        g_srv = self.server_info.get("gripper_state")
        self.gripper_state = check_gripper_state(gripper_state, g_srv, f"SmolVLA checkpoint {checkpoint_id}")
        self.closed_margin = float(self.server_info.get("closed_margin_m", CLOSED_MARGIN_M))
        self.gripper_state_source = ("config+server" if gripper_state and g_srv else "config" if gripper_state else
                                     "server checkpoint metadata" if g_srv else
                                     "default continuous (server without gripper_state metadata)")
        # prompt format from the server's checkpoint metadata; servers without it served arm-prefixed checkpoints
        self.arm_prompt = bool(self.server_info.get("arm_prompt", True))
        self.latency: list = []
        self.log: list = []           # per query: step, arm, closedness now / predicted (diagnostics)
        self.resets: list = []
        self._first = {}
        self.trial_seed: Optional[int] = None      # sent with every reset: the server reseeds its noise generator

    def closedness(self, obs: Observation, arm: str) -> float:
        w = obs.arms[arm].gripper_width
        if w is None:
            raise ValueError(f"{arm} gripper width unavailable; the skill policy's state needs it")
        return gripper_state_value(float(w), self.gripper_state, self.max_width, self.closed_margin)

    def reset(self, arm: str) -> None:
        self.call({"cmd": "reset", "arm": arm, "seed": self.trial_seed}, self.timeout)
        self.resets.append(arm)
        self._first[arm] = True

    def act(self, obs: Observation, arm: str, instruction: str, entry: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c = self.closedness(obs, arm)
        state = policy_state10(self.frame, entry, obs.arms[arm].T_WE, c)
        req = {"cmd": "act", "images": {"wrist": obs.cameras[self.wrist[arm]].rgb, "head": obs.cameras[self.head].rgb},
               "state": state, "task": format_task(instruction, arm, self.arm_prompt)}
        t0 = time.perf_counter()
        rep = self.call(req, self.timeout)
        self.latency.append(time.perf_counter() - t0)
        A = np.asarray(rep["actions"], np.float64).reshape(-1, 10)
        row = {"step": obs.step, "arm": arm, "closedness_now": round(c, 3),
               "closedness_pred": np.round(A[:, 9], 3).tolist(), "server_latency_s": rep.get("latency_s")}
        if self._first.pop(arm, False):         # first query after the handoff: TCP still at the entry pose
            s_rel = entry_state10(entry, obs.arms[arm].T_WE, c)
            row["state0_pos_m"] = float(np.linalg.norm(s_rel[:3]))
            row["state0_rot6d_err"] = float(np.abs(s_rel[3:9] - np.array([1, 0, 0, 1, 0, 0])).max())
        self.log.append(row)
        return policy_actions_to_world(self.frame, entry, A, self.thr)

    def describe(self) -> Dict[str, Any]:
        lat = np.asarray(self.latency, float)
        return {"name": self.name, "checkpoint_id": self.checkpoint_id, "is_vla": True, "head": self.head,
                "wrist": self.wrist, "gripper_threshold": self.thr,
                "frame": {"entry": "measured TCP at the handoff", "world": "world"}[self.frame],
                "frame_source": self.frame_source, "gripper_state": self.gripper_state,
                "closed_margin_m": self.closed_margin, "gripper_state_source": self.gripper_state_source,
                "arm_prompt": self.arm_prompt, "server": self.server_info, "queries": int(len(lat)),
                "mean_latency_s": float(lat.mean()) if len(lat) else None,
                "p95_latency_s": float(np.percentile(lat, 95)) if len(lat) else None}

    def close(self) -> None:
        close = getattr(self.call, "close", None)
        if callable(close):
            close()

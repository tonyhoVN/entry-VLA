"""VLA phase: the SmolVLA one-arm skill policy (scripts/smolvla/smolvla_policy_server.py) on ROS observations, or a
pi0.5 policy (Pi05Client, vla.kind: pi05; scripts/pi05/pi05_policy_server.py).

Request (same contract as the RoboTwin deployment, entry_vla.deploy.smolvla_skill_client): wrist RGB of the skill arm,
head (egocentric) RGB, 10-D state [xyz, rot6d, gripper] of the RoboTwin TCP in the checkpoint's frame (entry: relative
to the TCP measured at the handoff; world: RoboTwin world), prompt "<arm> arm: <instruction>" or the bare instruction, per the checkpoint's arm_prompt (server info). Reply: (H, 10)
absolute targets in the same frame + gripper (> threshold = close). Targets are mapped to hand_tcp poses in rail_link
for the Cartesian controller; the gripper slot becomes MoveIt "open" / "close" when it flips.
Frame and gripper-state mode come from the server's checkpoint metadata and the config; they must agree.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from entry_vla.deploy.smolvla_io import check_frame, check_gripper_state, format_task, gripper_state_value
from entry_vla.deploy.smolvla_skill_client import connect, policy_actions_to_world, policy_state10

from .frames import FrameMap


class SmolVLAClient:
    def __init__(self, cfg: Dict):
        v = cfg["vla"]
        self.v = v
        # bounded handshake: the server serves one client at a time (see connect)
        self.call = connect(v["port"], v["authkey"], v["host"], connect_timeout_s=float(v.get("connect_timeout_s", 10.0)))
        self.info = self.call({"cmd": "info"}, v["timeout_s"])
        # the served checkpoint must be the configured one (name check: the server may run on another machine)
        if v.get("checkpoint_name") and not str(self.info.get("checkpoint", "")).rstrip("/").endswith(v["checkpoint_name"]):
            raise RuntimeError(f"server serves {self.info.get('checkpoint')}, config expects {v['checkpoint_name']}")
        self.frame = check_frame(v.get("frame"), self.info.get("frame"), "SmolVLA checkpoint")
        self.gripper_state = check_gripper_state(v.get("gripper_state"), self.info.get("gripper_state"),
                                                 "SmolVLA checkpoint")
        self.closed_margin = float(self.info.get("closed_margin_m", v["closed_margin_m"]))
        self.max_opening = float(v["max_opening_m"])
        # prompt format the checkpoint was trained with; servers older than arm_prompt imply the arm prefix
        self.arm_prompt = bool(self.info.get("arm_prompt", True))
        self.log: List[Dict] = []

    def reset(self, arm: str, seed: Optional[int] = None) -> None:
        """Clear the policy history at every handoff (after stop / settle / flush)."""
        self.call({"cmd": "reset", "arm": arm, "seed": seed}, self.v["timeout_s"])

    def state_gripper(self, opening_m: float) -> float:
        return gripper_state_value(opening_m, self.gripper_state, self.max_opening, self.closed_margin)

    def act(self, arm: str, instruction: str, wrist_rgb: np.ndarray, head_rgb: np.ndarray,
            T_W_now: np.ndarray, T_W_entry: np.ndarray, opening_m: float, fm: FrameMap) -> Dict:
        """One query -> chunk with RoboTwin-world targets, rail hand_tcp targets and gripper commands."""
        g = self.state_gripper(opening_m)
        state = policy_state10(self.frame, T_W_entry, T_W_now, g)
        req = {"cmd": "act", "images": {"wrist": wrist_rgb, "head": head_rgb}, "state": state,
               "task": format_task(instruction, arm, self.arm_prompt)}
        t0 = time.perf_counter()
        rep = self.call(req, self.v["timeout_s"])
        latency = time.perf_counter() - t0
        A = np.asarray(rep["actions"], np.float64).reshape(-1, 10)
        T_W, g_open = policy_actions_to_world(self.frame, T_W_entry, A, float(self.v["gripper_threshold"]))
        out = {"actions": A, "state": state, "T_W_rttcp": T_W,
               "T_rail_handtcp": np.stack([fm.hand_tcp_rail(T) for T in T_W]),
               "gripper_open": g_open, "gripper_pred": A[:, 9].copy(), "latency_s": latency, "server_latency_s": rep.get("latency_s")}
        self.log.append({"arm": arm, "latency_s": latency, "gripper_state_in": g,
                         "gripper_pred": A[:, 9].round(3).tolist()})
        return out

    def close(self):
        getattr(self.call, "close", lambda: None)()


class Pi05Client:
    """VLA phase with a pi0.5 policy (scripts/pi05/pi05_policy_server.py --cameras wrist,head), same interface as
    SmolVLAClient (info / reset / state_gripper / act / log / close), so DeploySession and the notebooks run unchanged.

    Protocol differences from the SmolVLA server, and how this client handles them:
      * no "info" / "reset" commands: the server only answers act requests. The checkpoint's frame, gripper state and
        prompt format cannot be read from it, so the config must declare them (vla.frame, vla.gripper_state,
        vla.arm_prompt) and `info` echoes the config with verified=False.
      * request {"images": {"wrist", "head"}, "proprio": (10,), "instruction": str} (+ "entry_pose" (10,)):
        proprio is always the world-frame TCP [xyz, rot6d = R[:, :2] row-major, gripper]; for an entry-frame
        checkpoint the server (started with --entry-relative) moves state and actions into the entry frame itself.
      * reply "actions" (H, 10): always world-frame absolute TCP targets + gripper (1 = close).
      * pi0.5 keeps no history between queries, so reset() sends nothing.
    """

    def __init__(self, cfg: Dict):
        v = cfg["vla"]
        self.v = v
        # 1) the contract is declared, not read from the server (see the class docstring): all three are required
        for k in ("frame", "gripper_state", "arm_prompt"):
            if v.get(k) is None:
                raise ValueError(f"vla.kind pi05: set vla.{k} (the pi0.5 server cannot report it)")
        self.frame = check_frame(v["frame"], None, "pi0.5 checkpoint")
        self.gripper_state = check_gripper_state(v["gripper_state"], None, "pi0.5 checkpoint")
        self.arm_prompt = bool(v["arm_prompt"])
        self.closed_margin = float(v["closed_margin_m"])
        self.max_opening = float(v["max_opening_m"])
        # 2) same bounded connect as SmolVLA (one client at a time; the reply unpickler handles a numpy-2 server)
        self.call = connect(v["port"], v["authkey"], v["host"], connect_timeout_s=float(v.get("connect_timeout_s", 10.0)))
        self.info = {"kind": "pi05", "checkpoint": v.get("checkpoint_name"), "frame": self.frame,
                     "gripper_state": self.gripper_state, "arm_prompt": self.arm_prompt, "verified": False}
        self.log: List[Dict] = []

    def reset(self, arm: str, seed: Optional[int] = None) -> None:
        """Nothing to clear: pi0.5 conditions only on the current observation."""

    def state_gripper(self, opening_m: float) -> float:
        return gripper_state_value(opening_m, self.gripper_state, self.max_opening, self.closed_margin)

    def act(self, arm: str, instruction: str, wrist_rgb: np.ndarray, head_rgb: np.ndarray,
            T_W_now: np.ndarray, T_W_entry: np.ndarray, opening_m: float, fm: FrameMap) -> Dict:
        """One query -> chunk with RoboTwin-world targets, rail hand_tcp targets and gripper commands."""
        # 1) state: world-frame TCP + gripper slot in the trained encoding (continuous closedness or binary)
        g = self.state_gripper(opening_m)
        state = policy_state10("world", T_W_entry, T_W_now, g)
        req = {"images": {"wrist": wrist_rgb, "head": head_rgb}, "proprio": state,
               "instruction": format_task(instruction, arm, self.arm_prompt)}
        if self.frame == "entry":
            # 2) entry-frame checkpoint: the server converts with this handoff pose (needs --entry-relative)
            req["entry_pose"] = policy_state10("world", T_W_entry, T_W_entry, g)
        t0 = time.perf_counter()
        rep = self.call(req, self.v["timeout_s"])
        latency = time.perf_counter() - t0
        # 3) reply: world-frame targets whatever the checkpoint's frame -> world poses + open/close flags
        A = np.asarray(rep["actions"], np.float64).reshape(-1, 10)
        T_W, g_open = policy_actions_to_world("world", T_W_entry, A, float(self.v["gripper_threshold"]))
        out = {"actions": A, "state": state, "T_W_rttcp": T_W,
               "T_rail_handtcp": np.stack([fm.hand_tcp_rail(T) for T in T_W]),
               "gripper_open": g_open, "gripper_pred": A[:, 9].copy(), "latency_s": latency,
               "server_latency_s": rep.get("latency_s")}
        self.log.append({"arm": arm, "latency_s": latency, "gripper_state_in": g,
                         "gripper_pred": A[:, 9].round(3).tolist()})
        return out

    def close(self):
        getattr(self.call, "close", lambda: None)()


def make_vla_client(cfg: Dict):
    """vla.kind (default smolvla) -> the policy client."""
    kind = cfg["vla"].get("kind", "smolvla")
    if kind == "smolvla":
        return SmolVLAClient(cfg)
    if kind == "pi05":
        return Pi05Client(cfg)
    raise ValueError(f"vla.kind must be smolvla or pi05, got {kind!r}")

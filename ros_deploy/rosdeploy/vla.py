"""VLA phase: the SmolVLA one-arm skill policy (scripts/smolvla/smolvla_policy_server.py) on ROS observations.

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

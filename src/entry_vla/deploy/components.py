"""Per-skill components the deployment runtime composes: entry-pose predictor, per-arm motion planner, per-arm VLA.

All poses are 4x4 ``T_WE`` (TCP in the backend world frame); gripper commands are normalised (1 = open, 0 = closed),
as in sim.contracts.BimanualTcpCommand. Quaternions do not cross these interfaces.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..geometry.rotations import so3_exp, so3_log
from ..policies.base import LocalPolicy
from ..policies.cartesian_chunk import decode_bimanual_chunk
from ..sim.contracts import Observation


# ---------------------------------------------------------------------------------------------- entry pose

@dataclass
class EntryProposal:
    T_WE: Dict[str, np.ndarray]                  # per arm of the skill (= candidates[arm][0] when ranked)
    gripper: Dict[str, float]                    # gripper command during transit and at the handoff
    source: str
    info: Dict[str, Any] = field(default_factory=dict)
    # optional ranked alternatives per arm, best first (T_WE[arm] first). The runtime tries them in order with the
    # motion planner and takes the first that plans; rejected candidates are recorded (runtime.SkillRun.begin).
    candidates: Dict[str, List[np.ndarray]] = field(default_factory=dict)

CANDIDATES_KEY = "candidates_T"                  # poses() info key for ranked alternatives (moved into the proposal)


def entry_gripper(node: Dict[str, Any], arm: str, current: float) -> float:
    """Gripper command during the motion phase: the arm's current command, i.e. the last command of its previous VLA
    phase (or the measured state at the episode start). The motion phase never opens or closes the gripper: a held
    object stays held on the way to a place, and an open gripper stays open on the way to a pick."""
    return float(current)


class EntryPredictor(abc.ABC):
    name = "abstract"
    is_oracle = False

    @abc.abstractmethod
    def poses(self, obs: Observation, node: Dict[str, Any]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Per-arm entry ``T_WE`` for the arms in ``node['arms']`` and an info dict."""

    def predict(self, obs: Observation, node: Dict[str, Any], gripper_now: Dict[str, float]) -> EntryProposal:
        T, info = self.poses(obs, node)
        missing = [a for a in node["arms"] if a not in T]
        if missing:
            raise ValueError(f"{self.name}: no entry pose for arm(s) {missing} of {node['id']}")
        cands = {a: [np.asarray(x, np.float64) for x in v] for a, v in (info.pop(CANDIDATES_KEY, None) or {}).items()
                 if a in node["arms"] and len(v)}
        return EntryProposal({a: np.asarray(T[a], np.float64) for a in node["arms"]},
                             {a: entry_gripper(node, a, gripper_now[a]) for a in node["arms"]},
                             ("oracle:" if self.is_oracle else "") + self.name, info, cands)


class CallableEntryPredictor(EntryPredictor):
    """Wraps ``fn(obs, node) -> ({arm: T_WE}, info)``, the hook for the learned entry model (conditional diffusion on
    the detection-mask point cloud, ego / exo crops and the skill's vla_instruction). The callable must build its
    inputs from observations only."""

    def __init__(self, fn: Callable[[Observation, Dict[str, Any]], Tuple[Dict[str, np.ndarray], Dict[str, Any]]],
                 name: str):
        self.fn, self.name = fn, name

    def poses(self, obs, node):
        return self.fn(obs, node)


class OracleEntryPredictor(CallableEntryPredictor):
    """LABELLED ORACLE: the callable may read ``obs.oracle``. Diagnostics and pipeline tests only."""

    is_oracle = True


# ---------------------------------------------------------------------------------------------- motion planner

class ArmPlanner(abc.ABC):
    planner_id = "abstract"

    @abc.abstractmethod
    def plan(self, obs: Observation, arm: str, T_goal: np.ndarray) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """(N, 4, 4) TCP waypoints ending at ``T_goal`` (None if planning failed) and an info dict with 'reason'."""


class LinearCartesianPlanner(ArmPlanner):
    """Straight-line position, geodesic rotation, steps bounded by ``max_step_m`` / ``max_step_rad``. No collision
    checking: for the mock backend and diagnostics. Simulator planners (cuRobo in RoboTwin, the PyRep planner in
    RLBench) implement the same interface in their adapters."""

    planner_id = "entry_vla.linear_cartesian/v1"

    def __init__(self, max_step_m: float = 0.02, max_step_rad: float = 0.1):
        self.max_step_m, self.max_step_rad = float(max_step_m), float(max_step_rad)

    def plan(self, obs, arm, T_goal):
        T0 = obs.arms[arm].T_WE
        dp = T_goal[:3, 3] - T0[:3, 3]
        w = so3_log(T0[:3, :3].T @ T_goal[:3, :3])
        n = max(1, int(np.ceil(max(np.linalg.norm(dp) / self.max_step_m, np.linalg.norm(w) / self.max_step_rad))))
        path = np.repeat(np.eye(4)[None], n, 0)
        for k in range(1, n + 1):
            s = k / n
            path[k - 1, :3, :3] = T0[:3, :3] @ so3_exp(s * w)
            path[k - 1, :3, 3] = T0[:3, 3] + s * dp
        path[-1] = T_goal
        return path, {"reason": "ok", "waypoints": n, "collision_checked": False}


# ---------------------------------------------------------------------------------------------- VLA (per arm)

class ArmPolicy(abc.ABC):
    """Frozen local skill policy for one arm. ``act`` returns absolute TCP targets (H, 4, 4) and gripper commands
    (H,) for ``arm``; the instruction is the skill's vla_instruction and ``entry`` the handoff TCP pose (for policies
    trained in the entry-pose frame)."""

    name = "abstract"
    checkpoint_id = "none"
    is_vla = False

    @abc.abstractmethod
    def reset(self, arm: str) -> None: ...

    @abc.abstractmethod
    def act(self, obs: Observation, arm: str, instruction: str, entry: np.ndarray) -> Tuple[np.ndarray, np.ndarray]: ...

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "checkpoint_id": self.checkpoint_id, "is_vla": self.is_vla}


class BimanualPolicyArm(ArmPolicy):
    """A bimanual LocalPolicy (H x 14 chunk relative to the measured query poses) used for one arm at a time: the
    chunk is decoded from the same measured poses and the arm's half returned. One query per observation step is
    shared by the arms of a two-arm skill. The policy's own instruction handling is unchanged."""

    def __init__(self, policy: LocalPolicy):
        self.policy = policy
        self.name, self.checkpoint_id, self.is_vla = policy.name, policy.checkpoint_id, policy.is_vla
        self._cache: Optional[Tuple[int, Any]] = None

    def reset(self, arm):
        self.policy.reset()
        self._cache = None

    def act(self, obs, arm, instruction, entry):
        if self._cache is None or self._cache[0] != obs.step:
            chunk = np.asarray(self.policy.act(obs), np.float64).reshape(-1, 14)
            Tl, Tr, gl, gr = decode_bimanual_chunk(obs.arms["left"].T_WE, obs.arms["right"].T_WE, chunk)
            self._cache = (obs.step, {"left": (Tl, gl), "right": (Tr, gr)})
        T, g = self._cache[1][arm]
        return np.asarray(T), np.clip(np.asarray(g, np.float64), 0.0, 1.0)


class HoldArmPolicy(ArmPolicy):
    """Control: holds the entry pose and gripper (no manipulation). Never a VLA result."""

    name = "hold_control"

    def __init__(self, horizon: int = 8):
        self.horizon = horizon

    def reset(self, arm):
        pass

    def act(self, obs, arm, instruction, entry):
        g = 1.0 if (obs.arms[arm].gripper_width or 0.0) > 0.04 else 0.0
        return np.repeat(np.asarray(entry)[None], self.horizon, 0), np.full(self.horizon, g)


def describe_components(**parts: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in parts.items():
        d = getattr(v, "describe", None)
        out[k] = d() if callable(d) else {"name": getattr(v, "name", type(v).__name__),
                                          "planner_id": getattr(v, "planner_id", None),
                                          "oracle": getattr(v, "is_oracle", False)}
    return out

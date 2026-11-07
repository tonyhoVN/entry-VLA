"""Action queue of the operational-space (Cartesian) controllers: hand_tcp targets + gripper commands, one action
popped per arm every ``execution.step_dt_s`` of node time.

Both phases feed the same queue, so each arm's ``<arm>_cartesian_controller`` stays active for the whole session
(no controller switch between free motion and the VLA phase):

* free motion: MoveIt plans a coarse joint trajectory -> cubic (Hermite) resampling every step_dt_s -> forward
  kinematics -> hand_tcp poses in rail_link -> queue.
* VLA phase: the policy's predicted waypoints are already spaced by step_dt_s, so they go into the queue unchanged,
  each with its gripper command.

Everything here is numpy only (no ROS), so it is unit-tested offline (tests/test_ros_deploy.py).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .frames import SafetyError

ARMS = ("left", "right")


# ===================================================================== queue
@dataclass
class QueuedAction:
    T: np.ndarray                 # hand_tcp target in rail_link (4x4)
    gripper: Optional[str]        # "open" | "close" | None = keep the current gripper command
    source: str                   # "free" (interpolated MoveIt plan) | "vla" (policy chunk) | other labels


class ActionQueue:
    """One FIFO per arm. ``run_queue`` pops the heads of all non-empty FIFOs in the same time slot."""

    def __init__(self):
        self.q: Dict[str, deque] = {a: deque() for a in ARMS}

    def push(self, arm: str, poses: Sequence[np.ndarray], gripper=None, source: str = "free") -> int:
        """Append poses; ``gripper`` is None, one command for all poses, or one command (or None) per pose."""
        poses = list(poses)
        if gripper is None or isinstance(gripper, str):
            gripper = [gripper] * len(poses)
        if len(gripper) != len(poses):
            raise ValueError(f"{len(gripper)} gripper commands for {len(poses)} poses")
        for T, g in zip(poses, gripper):
            if g not in (None, "open", "close"):
                raise ValueError(f"gripper command must be open, close or None, got {g!r}")
            self.q[arm].append(QueuedAction(np.asarray(T, np.float64).copy(), g, source))
        return len(self.q[arm])

    def pop(self, arm: str) -> Optional[QueuedAction]:
        return self.q[arm].popleft() if self.q[arm] else None

    def pending(self, arm: Optional[str] = None) -> int:
        return len(self.q[arm]) if arm else sum(len(d) for d in self.q.values())

    def clear(self, arm: Optional[str] = None) -> None:
        for a in ([arm] if arm else ARMS):
            self.q[a].clear()


def run_queue(queue: ActionQueue, publish: Callable[[str, np.ndarray], None], hold: Callable[[str], np.ndarray],
              now: Callable[[], float], dt: float, on_gripper: Optional[Callable[[str, str], None]] = None,
              resend: Optional[Callable[[str, np.ndarray], None]] = None, resend_period_s: float = 0.0,
              sleep: Callable[[float], None] = time.sleep) -> Dict:
    """Pop one action per arm every ``dt`` seconds of ``now()`` (node clock = sim time on Isaac) until the queue is
    empty. ``publish`` checks and sends a target (raises SafetyError on a too-large step / outside the workspace).

    On a SafetyError every arm that moved in this run holds its measured pose, the queue is cleared and the error is
    re-raised. When the queue is empty the controllers keep the last target (nothing more is sent)."""
    n = {a: 0 for a in ARMS}
    last: Dict[str, np.ndarray] = {}
    t0 = now()
    while queue.pending():
        t_end = now() + float(dt)                  # this slot ends dt after it starts (late slots shift, never skip)
        for arm in ARMS:
            a = queue.pop(arm)
            if a is None:
                continue
            try:
                publish(arm, a.T)                  # step + workspace check, then the PoseStamped
            except SafetyError:
                for b in set(last) | {arm}:        # stop at the measured pose, drop the rest
                    hold(b)
                queue.clear()
                raise
            last[arm] = a.T
            n[arm] += 1
            if a.gripper is not None and on_gripper is not None:
                on_gripper(arm, a.gripper)         # non-blocking: the pose stream keeps its period
        # wait for the end of the slot (optionally re-sending the current targets)
        while now() < t_end:
            sleep(resend_period_s if resend_period_s > 0 else 0.001)
            if resend is not None and resend_period_s > 0 and now() < t_end:
                for arm, T in last.items():
                    resend(arm, T)
    return {"n_popped": n, "exec_s": now() - t0}


# ===================================================================== free motion: coarse plan -> fine EE targets
def joint_trajectory_arrays(jt) -> Tuple[List[str], np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """(joint names, times (N,), positions (N, J), velocities (N, J) or None) of a trajectory_msgs/JointTrajectory."""
    t = np.array([p.time_from_start.sec + 1e-9 * p.time_from_start.nanosec for p in jt.points], np.float64)
    q = np.array([list(p.positions) for p in jt.points], np.float64)
    J = len(jt.joint_names)
    qd = np.array([list(p.velocities) for p in jt.points], np.float64) \
        if jt.points and all(len(p.velocities) == J for p in jt.points) else None
    return list(jt.joint_names), t, q, qd


def cubic_resample(t: np.ndarray, q: np.ndarray, qd: Optional[np.ndarray], dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Resample a joint trajectory every ``dt`` with piecewise cubic Hermite interpolation.

    Each segment [t_i, t_i+1] is the cubic that matches the positions and velocities at both knots (MoveIt's
    time-parameterised velocities; without them, finite differences with zero velocity at both ends, since MoveIt
    plans start and end at rest). Output times are dt, 2 dt, ... and the plan's final time, so the last sample is the
    goal exactly. The start (t = 0, the current state) is not repeated."""
    t, q = np.asarray(t, np.float64), np.asarray(q, np.float64).reshape(len(t), -1)
    if len(t) == 0:
        raise ValueError("empty trajectory")
    # drop knots whose time does not increase (duplicates would give zero-length segments)
    keep = np.concatenate([[True], np.diff(t) > 1e-9])
    t, q = t[keep], q[keep]
    if qd is not None:
        qd = np.asarray(qd, np.float64).reshape(len(keep), -1)[keep]
    if len(t) == 1:
        return t.copy(), q.copy()
    if qd is None:
        qd = np.gradient(q, t, axis=0)
        qd[0] = qd[-1] = 0.0
    T_end = float(t[-1] - t[0])
    tau = np.arange(1, int(np.floor(T_end / dt + 1e-9)) + 1) * float(dt)
    if len(tau) == 0 or T_end - tau[-1] > 1e-9:
        tau = np.append(tau, T_end)                # the goal itself as the last sample
    tau = tau + t[0]
    # segment index i with t[i] <= tau <= t[i+1], then the Hermite basis on s = (tau - t_i) / h
    i = np.clip(np.searchsorted(t, tau, side="right") - 1, 0, len(t) - 2)
    h = (t[i + 1] - t[i])[:, None]
    s = ((tau - t[i])[:, None]) / h
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    q_out = h00 * q[i] + h10 * h * qd[i] + h01 * q[i + 1] + h11 * h * qd[i + 1]
    return tau, q_out


def fk_poses(urdf, base: str, link: str, names: Sequence[str], Q: np.ndarray, q_rest: Mapping[str, float]) -> np.ndarray:
    """hand_tcp poses (N, 4, 4) in ``base`` for each joint row of ``Q`` (columns = ``names``); every other joint
    (other arm, fingers, rail slider) keeps its value from ``q_rest`` (the current /joint_states)."""
    out = []
    for row in np.asarray(Q, np.float64):
        T = urdf.fk({**q_rest, **dict(zip(names, row.tolist()))})
        out.append(np.linalg.inv(T[base]) @ T[link])
    return np.stack(out)


def path_steps(T0: np.ndarray, poses: np.ndarray) -> Tuple[float, float]:
    """Largest (translation m, rotation rad) between consecutive targets, starting from T0 (the measured TCP): the
    values the safety check will see."""
    from .frames import pose_step
    prev, dp_max, dr_max = np.asarray(T0, np.float64), 0.0, 0.0
    for T in poses:
        dp, dr = pose_step(prev, T)
        dp_max, dr_max, prev = max(dp_max, dp), max(dr_max, dr), T
    return dp_max, dr_max

"""Action queue of the operational-space (Cartesian) controllers: hand_tcp targets + gripper commands, one action
popped per arm every ``execution.step_dt_s`` of node time.

Both phases feed the same queue, so each arm's ``<arm>_cartesian_controller`` stays active for the whole session
(no controller switch between free motion and the VLA phase):

* free motion: MoveIt plans a coarse joint trajectory -> cubic (Hermite) resampling every step_dt_s -> forward
  kinematics -> hand_tcp poses in rail_link -> queue.
* VLA phase: the policy's predicted waypoints are already spaced by step_dt_s, so they go into the queue unchanged,
  each with its gripper command.

A QueueWorker thread plays the role of the controller's input: from connect to close it pops every step_dt_s,
whatever the session does meanwhile (planning, policy queries). The session only pushes or replaces actions, so the
arm never waits for the Python side between the free motion and the VLA phase, or between policy chunks.

Everything here is numpy + threading only (no ROS), so it is unit-tested offline (tests/test_ros_deploy.py).
"""

from __future__ import annotations

import threading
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
    """One FIFO per arm, shared by the session (push / replace) and the QueueWorker thread (pop), hence the lock.
    ``popped[arm]`` counts every pop: the session uses it to know how many steps ran while the policy was thinking."""

    def __init__(self):
        self.q: Dict[str, deque] = {a: deque() for a in ARMS}
        self.popped: Dict[str, int] = {a: 0 for a in ARMS}
        self._lock = threading.Lock()

    @staticmethod
    def _actions(poses, gripper, source) -> List[QueuedAction]:
        poses = list(poses)
        if gripper is None or isinstance(gripper, str):
            gripper = [gripper] * len(poses)
        if len(gripper) != len(poses):
            raise ValueError(f"{len(gripper)} gripper commands for {len(poses)} poses")
        for g in gripper:
            if g not in (None, "open", "close"):
                raise ValueError(f"gripper command must be open, close or None, got {g!r}")
        return [QueuedAction(np.asarray(T, np.float64).copy(), g, source) for T, g in zip(poses, gripper)]

    def push(self, arm: str, poses: Sequence[np.ndarray], gripper=None, source: str = "free") -> int:
        """Append poses; ``gripper`` is None, one command for all poses, or one command (or None) per pose."""
        acts = self._actions(poses, gripper, source)
        with self._lock:
            self.q[arm].extend(acts)
            return len(self.q[arm])

    def replace(self, arm: str, poses: Sequence[np.ndarray], gripper=None, source: str = "vla") -> int:
        """Drop the arm's pending actions and queue these instead, in one step (a newer policy chunk supersedes the
        rest of the older one without a gap)."""
        acts = self._actions(poses, gripper, source)
        with self._lock:
            self.q[arm].clear()
            self.q[arm].extend(acts)
            return len(self.q[arm])

    def pop(self, arm: str) -> Optional[QueuedAction]:
        with self._lock:
            if not self.q[arm]:
                return None
            self.popped[arm] += 1
            return self.q[arm].popleft()

    def pending(self, arm: Optional[str] = None) -> int:
        with self._lock:
            return len(self.q[arm]) if arm else sum(len(d) for d in self.q.values())

    def clear(self, arm: Optional[str] = None) -> None:
        with self._lock:
            for a in ([arm] if arm else ARMS):
                self.q[a].clear()


class QueueWorker:
    """Pops one action per arm every ``dt`` seconds of ``now()`` (node clock = sim time on Isaac), in its own thread
    from ``start()`` to ``stop()``. An empty queue sends nothing: the controller keeps its last target.

    ``publish`` checks and sends a target and raises SafetyError on a too-large step or outside the workspace. Then
    every arm holds its measured pose, the queue is cleared, and the error is stored; the session's next ``wait_*``
    re-raises it. ``expect[arm] = True`` marks a continuous phase: a tick that finds that arm's queue empty is counted
    in ``starved[arm]`` (a gap in the motion)."""

    def __init__(self, queue: ActionQueue, publish: Callable[[str, np.ndarray], None], hold: Callable[[str], np.ndarray],
                 now: Callable[[], float], dt: float, on_gripper: Optional[Callable[[str, str], None]] = None,
                 resend: Optional[Callable[[str, np.ndarray], None]] = None, resend_period_s: float = 0.0):
        self.queue, self.publish, self.hold, self.now, self.dt = queue, publish, hold, now, float(dt)
        self.on_gripper, self.resend, self.resend_period_s = on_gripper, resend, float(resend_period_s)
        self.error: Optional[Exception] = None     # SafetyError, or any other failure inside the thread
        self.ticks = 0
        self.expect = {a: False for a in ARMS}
        self.starved = {a: 0 for a in ARMS}
        self.last: Dict[str, np.ndarray] = {}           # last target sent per arm (for re-sending)
        self._run = False
        self._thread: Optional[threading.Thread] = None

    # ---------------------------------------------------------------- one time slot
    def tick(self) -> None:
        self.ticks += 1
        if self.error is not None:
            # a safety stop is not yet seen by the session: send nothing, drop what was pushed meanwhile
            self.queue.clear()
            return
        for arm in ARMS:
            a = self.queue.pop(arm)
            if a is None:
                if self.expect[arm]:
                    self.starved[arm] += 1             # the policy / planner was late: the arm holds its last target
                continue
            try:
                self.publish(arm, a.T)                 # step + workspace check, then the PoseStamped
            except SafetyError as ex:
                for b in ARMS:                         # stop at the measured pose, drop everything queued
                    self.hold(b)
                self.queue.clear()
                self.error = ex
                return
            self.last[arm] = a.T
            if a.gripper is not None and self.on_gripper is not None:
                self.on_gripper(arm, a.gripper)        # must not block (the session hands it to another thread)

    # ---------------------------------------------------------------- thread
    def _loop(self) -> None:
        t_next = self.now()
        while self._run:
            t = self.now()
            if t >= t_next:
                try:
                    self.tick()
                except Exception as ex:                # never die silently: hold, stop popping, report to the session
                    self.error = RuntimeError(f"queue worker failed: {ex!r}")
                    self.queue.clear()
                    for b in ARMS:
                        try:
                            self.hold(b)
                        except Exception:
                            pass
                t_next += self.dt
                if t - t_next > self.dt:               # far behind (e.g. a clock jump): re-anchor, never burst
                    t_next = t + self.dt
                continue
            time.sleep(self.resend_period_s if self.resend_period_s > 0 else 0.001)   # ~1 ms resolution, low CPU
            if self.resend is not None and self.resend_period_s > 0:
                for arm, T in list(self.last.items()):
                    self.resend(arm, T)

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._run = True
            self._thread = threading.Thread(target=self._loop, daemon=True, name="action_queue")
            self._thread.start()

    def stop(self) -> None:
        self._run = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # ---------------------------------------------------------------- waiting (session side; the arms keep moving)
    def check(self) -> None:
        """Re-raise (once) a safety stop or failure that happened in the worker thread."""
        if self.error is not None:
            err, self.error = self.error, None
            raise err

    def wait_until(self, cond: Callable[[], bool], timeout_s: float = 120.0, poll_s: float = 0.002) -> None:
        t0 = time.monotonic()
        while not cond():
            self.check()
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"queue condition not reached in {timeout_s} s")
            time.sleep(poll_s)
        self.check()

    def wait_empty(self, arm: Optional[str] = None, timeout_s: float = 120.0) -> None:
        self.wait_until(lambda: self.queue.pending(arm) == 0, timeout_s)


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

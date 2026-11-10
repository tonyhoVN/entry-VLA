"""Action queue of the operational-space (Cartesian) controllers: hand_tcp targets + gripper commands, one action
popped per arm every ``execution.control_dt_s`` (0.002 s = 500 Hz) of node time.

Two periods: ``step_dt_s`` (0.06 s) is the spacing of the VLA waypoints (the demos' control period);
``control_dt_s`` (0.002 s) is the spacing of the points sent to the controller. Both phases are interpolated to it.

Both phases feed the same queue, so each arm's ``<arm>_cartesian_controller`` stays active for the whole session
(no controller switch between free motion and the VLA phase):

* free motion: MoveIt plans a coarse joint trajectory -> cubic (Hermite) resampling every control_dt_s -> forward
  kinematics -> hand_tcp poses in rail_link -> queue.
* VLA phase: the policy's waypoints (step_dt_s apart) are the knots of a pose trajectory (cubic in position, slerp
  in rotation) that starts at the target being sent and is sampled every control_dt_s -> queue, each waypoint's
  gripper command on the first point of its segment.

A QueueWorker thread plays the role of the controller's input: from connect to close it pops every control_dt_s,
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
    gripper: object               # "open" | "close" | opening target in m (float) | None = keep the current command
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
            # open / close (MoveIt named states), an opening target in metres (continuous mode) or None (keep)
            if not (g in (None, "open", "close") or (isinstance(g, (float, int)) and not isinstance(g, bool))):
                raise ValueError(f"gripper command must be open, close, an opening in m or None, got {g!r}")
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

    def tail(self, arm: str) -> Optional[np.ndarray]:
        """The last queued target of ``arm`` (None if its queue is empty)."""
        with self._lock:
            return self.q[arm][-1].T.copy() if self.q[arm] else None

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

    Time, not ticks, decides how many points are due: when the clock advances by more than ``dt`` at once (Isaac's
    /clock moves in physics steps, e.g. 5 ms at 200 Hz), the due points are popped together and only the newest is
    sent, so the trajectory keeps its timing in node time and nothing is sent in bursts.

    ``publish(arm, T, elapsed_s)`` checks and sends a target (``elapsed_s`` = node time since that arm's previous
    target, which scales the step limit) and raises SafetyError on a too-large step or outside the workspace. Then
    every arm holds its measured pose, the queue is cleared, and the error is stored; the session's next ``wait_*``
    re-raises it. ``expect[arm] = True`` marks a continuous phase: a due point that finds that arm's queue empty is
    counted in ``starved[arm]`` (a gap in the motion, in units of dt)."""

    def __init__(self, queue: ActionQueue, publish: Callable[[str, np.ndarray, float], None], hold: Callable[[str], np.ndarray],
                 now: Callable[[], float], dt: float, on_gripper: Optional[Callable[[str, str], None]] = None,
                 resend: Optional[Callable[[str, np.ndarray], None]] = None, resend_period_s: float = 0.0):
        self.queue, self.publish, self.hold, self.now, self.dt = queue, publish, hold, now, float(dt)
        self.on_gripper, self.resend, self.resend_period_s = on_gripper, resend, float(resend_period_s)
        self.error: Optional[Exception] = None     # SafetyError, or any other failure inside the thread
        self.ticks = 0
        self.expect = {a: False for a in ARMS}
        self.starved = {a: 0 for a in ARMS}
        self.last: Dict[str, np.ndarray] = {}           # last target sent per arm (for re-sending)
        self._prev: Dict[str, Tuple[float, np.ndarray]] = {}   # (time, target) before the last one: velocity
        self._t_last: Dict[str, float] = {}             # node time of the last target per arm
        self.max_catch_up_s = 0.5                       # a larger clock jump re-anchors instead of popping through
        self._run = False
        self._thread: Optional[threading.Thread] = None

    # ---------------------------------------------------------------- one time slot
    def tick(self, n_due: int = 1) -> None:
        """``n_due`` points are due per arm (more than 1 after a clock jump): pop them, send the newest."""
        self.ticks += 1
        if self.error is not None:
            # a safety stop is not yet seen by the session: send nothing, drop what was pushed meanwhile
            self.queue.clear()
            return
        t = self.now()
        for arm in ARMS:
            acts = []
            for _ in range(int(n_due)):
                a = self.queue.pop(arm)
                if a is None:
                    break
                acts.append(a)
            if self.expect[arm]:
                self.starved[arm] += int(n_due) - len(acts)    # due points with nothing queued: the arm waited
            if not acts:
                continue
            a = acts[-1]                                       # the newest due point
            elapsed = t - self._t_last.get(arm, t - self.dt * len(acts))
            try:
                self.publish(arm, a.T, max(elapsed, self.dt))  # (time-scaled) step + workspace check, PoseStamped
            except SafetyError as ex:
                for b in ARMS:                                 # stop at the measured pose, drop everything queued
                    self.hold(b)
                self.queue.clear()
                self.error = ex
                return
            if arm in self.last:
                self._prev[arm] = (self._t_last[arm], self.last[arm])
            self.last[arm], self._t_last[arm] = a.T, t
            if self.on_gripper is not None:
                for g in [x.gripper for x in acts if x.gripper is not None]:
                    self.on_gripper(arm, g)                    # must not block (the session uses another thread)

    def velocity(self, arm: str) -> np.ndarray:
        """Linear velocity (m/s, rail_link) of the commanded target: the last two targets sent to ``arm``."""
        if arm not in self._prev or arm not in self.last:
            return np.zeros(3)
        t0, T0 = self._prev[arm]
        dt = self._t_last[arm] - t0
        return (self.last[arm][:3, 3] - T0[:3, 3]) / dt if dt > 1e-9 else np.zeros(3)

    # ---------------------------------------------------------------- thread
    def _loop(self) -> None:
        t_next = self.now()
        while self._run:
            t = self.now()
            if t >= t_next:
                # how many points are due by now (1 normally; more when the clock jumped by several dt)
                n_due = int((t - t_next) // self.dt) + 1
                if (n_due - 1) * self.dt > self.max_catch_up_s:   # e.g. sim paused / reset: start over from now
                    n_due, t_next = 1, t
                try:
                    self.tick(n_due)
                except Exception as ex:                # never die silently: hold, stop popping, report to the session
                    self.error = RuntimeError(f"queue worker failed: {ex!r}")
                    self.queue.clear()
                    for b in ARMS:
                        try:
                            self.hold(b)
                        except Exception:
                            pass
                t_next += n_due * self.dt
                continue
            # sleep until the next point is due (wall time; at most 0.5 ms so a 2 ms period keeps its resolution)
            time.sleep(self.resend_period_s if self.resend_period_s > 0 else 0.0005)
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
    tau = sample_times(float(t[-1] - t[0]), dt) + t[0]   # dt, 2 dt, ..., the goal itself last
    # segment index i with t[i] <= tau <= t[i+1], then the Hermite basis on s = (tau - t_i) / h
    i = np.clip(np.searchsorted(t, tau, side="right") - 1, 0, len(t) - 2)
    h = (t[i + 1] - t[i])[:, None]
    s = ((tau - t[i])[:, None]) / h
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    q_out = h00 * q[i] + h10 * h * qd[i] + h01 * q[i + 1] + h11 * h * qd[i + 1]
    return tau, q_out


def _so3_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arccos(c)
    if ang < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - ang < 1e-6:                          # near 180 deg: axis from the symmetric part
        A = (R + np.eye(3)) / 2.0
        axis = A[:, int(np.argmax(np.diag(A)))]
        return axis / np.linalg.norm(axis) * ang
    return w / (2.0 * np.sin(ang)) * ang


def _so3_exp(w: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector (Rodrigues)."""
    ang = float(np.linalg.norm(w))
    if ang < 1e-12:
        return np.eye(3)
    k = w / ang
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * K @ K


def sample_times(t_end: float, dt: float) -> np.ndarray:
    """dt, 2 dt, ... and t_end itself last (the start t = 0 is the current target, not repeated)."""
    tau = np.arange(1, int(np.floor(t_end / dt + 1e-9)) + 1) * float(dt)
    if len(tau) == 0 or t_end - tau[-1] > 1e-9:
        tau = np.append(tau, t_end)
    return tau


def interp_waypoints(T_start: np.ndarray, waypoints: Sequence[np.ndarray], t_knots: Sequence[float], dt: float,
                     v_start: Optional[np.ndarray] = None, gripper: Optional[Sequence[Optional[str]]] = None):
    """Fine pose trajectory through waypoints: (poses (N, 4, 4), gripper (N,), times (N,)).

    Knot 0 is ``T_start`` at t = 0 (the target being sent now); waypoint i is reached at ``t_knots[i]`` (> 0,
    increasing; VLA waypoints are step_dt_s apart). Position: cubic Hermite through the knots. Its velocity at knot 0
    is ``v_start`` (the commanded velocity, so a new chunk continues the motion without a kink; None = 0), at
    interior knots the non-uniform central difference, at the last knot the one-sided difference. Rotation: slerp
    per segment. Sampled every ``dt`` (the last sample is the last waypoint). Waypoint i's gripper command goes on the
    first sample of the segment that ends at waypoint i; the other samples carry None (keep)."""
    Ts = [np.asarray(T_start, np.float64)] + [np.asarray(W, np.float64) for W in waypoints]
    tk = np.concatenate([[0.0], np.asarray(t_knots, np.float64)])
    if len(Ts) < 2:
        return np.zeros((0, 4, 4)), [], np.zeros(0)
    if np.any(np.diff(tk) <= 0):
        raise ValueError(f"knot times must increase from 0: {tk.tolist()}")
    P = np.stack([T[:3, 3] for T in Ts])
    V = np.zeros_like(P)
    V[0] = np.zeros(3) if v_start is None else np.asarray(v_start, np.float64)
    for i in range(1, len(P) - 1):                    # non-uniform central difference (Catmull-Rom style)
        h0, h1 = tk[i] - tk[i - 1], tk[i + 1] - tk[i]
        V[i] = ((P[i] - P[i - 1]) / h0 * h1 + (P[i + 1] - P[i]) / h1 * h0) / (h0 + h1)
    V[-1] = (P[-1] - P[-2]) / (tk[-1] - tk[-2])
    tau = sample_times(float(tk[-1]), dt)
    seg = np.clip(np.searchsorted(tk, tau, side="left") - 1, 0, len(tk) - 2)   # tau in (t_i, t_i+1]
    out, grip = [], []
    last_seg = -1
    for t_s, i in zip(tau, seg):
        h = tk[i + 1] - tk[i]
        s = (t_s - tk[i]) / h
        h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
        p = h00 * P[i] + h10 * h * V[i] + h01 * P[i + 1] + h11 * h * V[i + 1]
        R0, R1 = Ts[i][:3, :3], Ts[i + 1][:3, :3]
        R = R0 @ _so3_exp(s * _so3_log(R0.T @ R1))   # slerp on the segment
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        out.append(T)
        grip.append(gripper[i] if gripper is not None and i != last_seg else None)
        last_seg = i
    return np.stack(out), grip, tau


def check_path(T_start: np.ndarray, poses: Sequence[np.ndarray], safety: Dict, scale: float = 1.0) -> None:
    """Raise SafetyError before anything is queued when consecutive poses (from T_start) step further than the
    safety limits x ``scale`` or leave the workspace (scale = point spacing / step_dt_s for a fine path)."""
    from .frames import check_target
    lim = dict(safety, max_step_m=float(safety["max_step_m"]) * scale, max_step_rad=float(safety["max_step_rad"]) * scale)
    prev = T_start
    for T in poses:
        check_target(prev, T, lim)
        prev = T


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

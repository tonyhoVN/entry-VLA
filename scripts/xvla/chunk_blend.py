"""Asynchronous action-chunk execution with smooth blending (python 3.8 compatible, numpy only).

Timeline (steps = executed waypoints; K = chunk length, N = horizon actually used, N even):

  t0      observe, predict chunk A = a[t0 .. t0+K); keep only A[t0 .. t0+N)
  t1 = t0 + N/2
          observe, send the query; the robot KEEPS following A while the model runs
  t_r     reply B = b[t1 .. t1+K) arrives (t_r >= t1; the steps elapsed are dropped from B).
          Keep B[t_r .. t1+N). Over the overlap [t_r, t0+N) the plan crossfades from A to B
          (weight 0 -> 1, cosine), position lerp, rotation slerp; after t0+N it is pure B up to t1+N.
  t2 = t1 + N/2 = t0 + N
          observe, query again; the robot follows the blended [t1+N/2, t1+N) meanwhile, and the
          reply is blended into it in the same way.

So a query is issued every N/2 executed steps, each chunk contributes N steps, and every hand-over is
a crossfade instead of a jump. The first chunk is executed without blending.

A waypoint is a dict {"pos": (3,), "R": (3, 3), "grip": float in [0, 1] (1 = closed)}.
"""

import numpy as np


def _log(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-8:
        return np.zeros(3)
    if np.pi - th < 1e-6:                                   # ~pi: axis from the symmetric part
        M = (R + np.eye(3)) / 2.0
        ax = M[:, int(np.argmax(np.diag(M)))]
        return th * ax / np.linalg.norm(ax)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th * w / (2.0 * np.sin(th))


def _exp(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def slerp(Ra, Rb, w):
    return Ra @ _exp(w * _log(Ra.T @ Rb))


def blend(a, b, w):
    return {"pos": (1 - w) * a["pos"] + w * b["pos"], "R": slerp(a["R"], b["R"], w),
            "grip": (1 - w) * a["grip"] + w * b["grip"]}


class ChunkBlender:
    """Plan buffer indexed by absolute step. ``add(chunk, t_obs, t_now)`` merges a chunk predicted from
    the observation at step ``t_obs`` when it becomes available at step ``t_now``; ``pop()`` returns the
    waypoint for the current step and advances it."""

    def __init__(self, n_use):
        if n_use < 2 or n_use % 2:
            raise ValueError("n_use (N) must be an even number >= 2")
        self.N, self.t, self.plan = n_use, 0, {}

    @property
    def query_every(self):
        return self.N // 2

    def remaining(self):
        return sum(1 for k in self.plan if k >= self.t)

    def add(self, chunk, t_obs, t_now=None):
        t_now = self.t if t_now is None else t_now
        new = {t_obs + i: wp for i, wp in enumerate(chunk[:self.N]) if t_obs + i >= t_now}
        old_end = max([k for k in self.plan if k >= t_now], default=t_now - 1)
        overlap = [k for k in sorted(new) if k <= old_end]
        for j, k in enumerate(overlap):
            w = 0.5 - 0.5 * np.cos(np.pi * (j + 1) / (len(overlap) + 1))   # cosine 0 -> 1, endpoints excluded
            new[k] = blend(self.plan[k], new[k], w)
        self.plan = {k: v for k, v in self.plan.items() if k >= t_now}
        self.plan.update(new)
        return {"t_obs": t_obs, "t_now": t_now, "dropped_stale": max(0, t_now - t_obs),
                "overlap": len(overlap), "plan_end": max(self.plan) if self.plan else None}

    def pop(self):
        wp = self.plan.pop(self.t, None)
        if wp is not None:
            self.t += 1
        return wp

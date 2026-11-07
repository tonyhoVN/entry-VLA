"""Plots for the notebook: the object cloud the entry model used and its ranked entry candidates.

Everything is drawn in the RoboTwin world W (where the entry model works), in metres. Each candidate is drawn as a
gripper outline in its hand_tcp frame (Franka hand: z = approach, y = finger direction): two fingers 8 cm apart
whose tips meet the TCP, a palm 5 cm behind, and a stem behind the palm.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

# gripper outline in the hand_tcp frame (polyline, metres)
_GRIPPER = np.array([[0, 0.04, 0], [0, 0.04, -0.05], [0, -0.04, -0.05], [0, -0.04, 0],   # fingers + palm
                     [np.nan] * 3, [0, 0, -0.05], [0, 0, -0.12]])                         # stem


def gripper_lines(T_W_handtcp: np.ndarray) -> np.ndarray:
    """The gripper outline in W (NaN rows split the polyline)."""
    P = _GRIPPER.copy()
    ok = ~np.isnan(P[:, 0])
    P[ok] = P[ok] @ T_W_handtcp[:3, :3].T + T_W_handtcp[:3, 3]
    return P


def plot_entry(points: np.ndarray, cands: List[Dict], T_W_rail: np.ndarray, title: str = "",
               chosen_rank: Optional[int] = None, max_points: int = 4000):
    """3D view, top view (x-y) and side view (x-z) of the object cloud and the candidates (rank 0 thickest).
    ``cands`` are rosdeploy.entry.candidates rows (T_rail_handtcp); returns the matplotlib figure."""
    import matplotlib.pyplot as plt
    pts = np.asarray(points, float).reshape(-1, 3)
    if len(pts) > max_points:
        pts = pts[np.linspace(0, len(pts) - 1, max_points).astype(int)]
    fig = plt.figure(figsize=(17, 5.2))
    ax3 = fig.add_subplot(1, 3, 1, projection="3d")
    ax_top, ax_side = fig.add_subplot(1, 3, 2), fig.add_subplot(1, 3, 3)
    views = [(ax3, (0, 1, 2)), (ax_top, (0, 1)), (ax_side, (0, 2))]
    for ax, dims in views:
        if len(pts):
            ax.scatter(*[pts[:, d] for d in dims], s=1.5, c="0.55", alpha=0.6, label="object points")
    cmap = plt.get_cmap("viridis")
    n = max(len(cands), 1)
    for c in cands:
        T = T_W_rail @ c["T_rail_handtcp"]              # hand_tcp in W
        L = gripper_lines(T)
        r = int(c["rank"])
        col, lw = ("tab:red", 3.0) if r == (0 if chosen_rank is None else chosen_rank) else (cmap(r / n), 1.2)
        for ax, dims in views:
            ax.plot(*[L[:, d] for d in dims], color=col, lw=lw, label=f"rank {r}" if r < 3 else None)
            ax.scatter(*[[T[d, 3]] for d in dims], color=col, s=12)
    for ax, (a, b) in ((ax_top, ("x", "y")), (ax_side, ("x", "z"))):
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(f"W {a} (m)"); ax.set_ylabel(f"W {b} (m)")
    ax_top.set_title("top view"); ax_side.set_title("side view (looking along +y)")
    ax3.set_xlabel("x"); ax3.set_ylabel("y"); ax3.set_zlabel("z")
    if len(pts):                                        # equal 3D scale around the cloud and the candidates
        allp = np.concatenate([pts] + [(T_W_rail @ c["T_rail_handtcp"])[None, :3, 3] for c in cands])
        mid, half = allp.mean(0), (allp.max(0) - allp.min(0)).max() / 2 + 0.05
        ax3.set_xlim(mid[0] - half, mid[0] + half); ax3.set_ylim(mid[1] - half, mid[1] + half)
        ax3.set_zlim(mid[2] - half, mid[2] + half)
    ax_top.legend(fontsize=7, loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    return fig

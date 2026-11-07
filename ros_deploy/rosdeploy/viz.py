"""Plots for the notebook: the frame-0 scene, the object cloud the entry model used, its pose (box) and the ranked
entry candidates.

Everything is drawn in the RoboTwin world W (where the entry model works), in metres. Each candidate is drawn as a
gripper outline in its hand_tcp frame (Franka hand: z = approach, y = finger direction), placed from the URDF: the
soft pads (8 cm apart, open) run from 0.058 m below the hand to their tips at 0.208 m, and a stem goes back to the
hand. The hand_tcp (= the RoboTwin TCP origin, 0.1716 m below the hand) is the dot. The selected candidate is red,
the others grey.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

# gripper outline in the hand_tcp frame (polyline, metres), from the URDF: distances below the hand
_PAD_TIP, _PAD_BASE = 0.208, 0.0584                  # soft pad tips / pad link origin below the hand
try:
    from .frames import ROS_HAND_TCP_M as _TCP
except ImportError:                                  # viz used without the package (plots only)
    _TCP = 0.1716
_TIP, _PALM, _HAND = _PAD_TIP - _TCP, _PAD_BASE - _TCP, -_TCP
_GRIPPER = np.array([[0, 0.04, _TIP], [0, 0.04, _PALM], [0, -0.04, _PALM], [0, -0.04, _TIP],   # pads + palm
                     [np.nan] * 3, [0, 0, _PALM], [0, 0, _HAND]])                               # stem to the hand
OBJECT_COLOR, BOX_COLOR, SELECTED_COLOR, OTHER_COLOR = "tab:blue", "tab:green", "tab:red", "0.6"


def gripper_lines(T_W_handtcp: np.ndarray) -> np.ndarray:
    """The gripper outline in W (NaN rows split the polyline)."""
    P = _GRIPPER.copy()
    ok = ~np.isnan(P[:, 0])
    P[ok] = P[ok] @ T_W_handtcp[:3, :3].T + T_W_handtcp[:3, 3]
    return P


# ------------------------------------------------------------------ object pose (box)
def upright_bbox(points: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> Tuple[np.ndarray, np.ndarray]:
    """Gravity-aligned oriented box of a cloud: (T_WB, size (3,)). The yaw is the main horizontal direction of the
    points (PCA of x-y), z stays vertical; extents are percentiles in that frame (robust to stray points)."""
    P = np.asarray(points, float).reshape(-1, 3)
    xy = P[:, :2] - P[:, :2].mean(0)
    w, V = np.linalg.eigh(np.cov(xy.T))
    a = V[:, int(np.argmax(w))]                       # main horizontal axis
    yaw = float(np.arctan2(a[1], a[0]))
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    Q = P @ R                                          # points in the box axes
    lo, hi = np.percentile(Q, lo_pct, axis=0), np.percentile(Q, hi_pct, axis=0)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, R @ ((lo + hi) / 2)
    return T, hi - lo


def bbox_lines(T_WB: np.ndarray, size: np.ndarray) -> np.ndarray:
    """The 12 edges of a box (centre T_WB, side lengths size) as a NaN-separated polyline in W."""
    h = np.asarray(size, float) / 2
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    out = []
    for i, j in edges:
        out += [c[i], c[j], [np.nan] * 3]
    L = np.array(out)
    ok = ~np.isnan(L[:, 0])
    L[ok] = L[ok] @ T_WB[:3, :3].T + T_WB[:3, 3]
    return L


# ------------------------------------------------------------------ figure
def plot_entry(points: np.ndarray, cands: List[Dict], T_W_rail: np.ndarray, title: str = "",
               chosen_rank: Optional[int] = None, scene: Optional[Tuple[np.ndarray, np.ndarray]] = None,
               bbox: Optional[Tuple[np.ndarray, np.ndarray, str]] = None, max_points: int = 4000,
               max_scene_points: int = 25000):
    """1: 3D scene (egocentric cloud in its colours), object points highlighted, object box, candidates.
    2-3: top view (x-y) and side view (x-z) of the object cloud and the candidates only.
    ``cands`` are rosdeploy.entry.candidates rows (T_rail_handtcp); ``scene`` = (points (N, 3), rgb (N, 3) uint8);
    ``bbox`` = (T_WB, size, label). The selected candidate (``chosen_rank``, default 0) is red, the others grey."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    pts = np.asarray(points, float).reshape(-1, 3)
    if len(pts) > max_points:
        pts = pts[np.linspace(0, len(pts) - 1, max_points).astype(int)]
    sel = 0 if chosen_rank is None else int(chosen_rank)
    fig = plt.figure(figsize=(18, 5.6))
    ax3 = fig.add_subplot(1, 3, 1, projection="3d")
    ax_top, ax_side = fig.add_subplot(1, 3, 2), fig.add_subplot(1, 3, 3)

    # 1. the whole egocentric view, then the object on top of it, then its box
    if scene is not None and len(scene[0]):
        sp, sc = np.asarray(scene[0], float), np.asarray(scene[1])
        if len(sp) > max_scene_points:
            k = np.linspace(0, len(sp) - 1, max_scene_points).astype(int)
            sp, sc = sp[k], sc[k]
        ax3.scatter(sp[:, 0], sp[:, 1], sp[:, 2], s=0.6, c=sc / 255.0, alpha=0.5, depthshade=False)
    if len(pts):
        ax3.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=2.0, c=OBJECT_COLOR, alpha=0.9, depthshade=False)
    if bbox is not None:
        T_WB, size, _ = bbox
        L = bbox_lines(T_WB, size)
        ax3.plot(L[:, 0], L[:, 1], L[:, 2], color=BOX_COLOR, lw=1.5)
        for i, col in enumerate(("r", "g", "b")):      # the box axes (x red, y green, z blue), half the box size
            a = T_WB[:3, 3] + T_WB[:3, i] * max(size[i] / 2, 0.03)
            ax3.plot(*[[T_WB[d, 3], a[d]] for d in range(3)], color=col, lw=2)

    # 2-3. object points only
    for ax, dims in ((ax_top, (0, 1)), (ax_side, (0, 2))):
        if len(pts):
            ax.scatter(pts[:, dims[0]], pts[:, dims[1]], s=1.5, c=OBJECT_COLOR, alpha=0.6)

    # candidates in all three panels: the others grey first, the selected one red on top
    for c in sorted(cands, key=lambda c: int(c["rank"]) == sel):
        T = T_W_rail @ c["T_rail_handtcp"]             # hand_tcp in W
        L = gripper_lines(T)
        is_sel = int(c["rank"]) == sel
        col, lw, z = (SELECTED_COLOR, 3.0, 3) if is_sel else (OTHER_COLOR, 1.0, 2)
        ax3.plot(L[:, 0], L[:, 1], L[:, 2], color=col, lw=lw, zorder=z)
        for ax, dims in ((ax_top, (0, 1)), (ax_side, (0, 2))):
            ax.plot(L[:, dims[0]], L[:, dims[1]], color=col, lw=lw, zorder=z)
            ax.scatter([T[dims[0], 3]], [T[dims[1], 3]], color=col, s=14 if is_sel else 6, zorder=z)

    # axes, equal scales, legend
    for ax, (a, b) in ((ax_top, ("x", "y")), (ax_side, ("x", "z"))):
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(f"W {a} (m)"); ax.set_ylabel(f"W {b} (m)")
    ax_top.set_title("top view: object + candidates"); ax_side.set_title("side view (looking along +y)")
    ax3.set_title("egocentric scene, object, box, candidates")
    ax3.set_xlabel("x"); ax3.set_ylabel("y"); ax3.set_zlabel("z")
    ref = [pts] + [(T_W_rail @ c["T_rail_handtcp"])[None, :3, 3] for c in cands]
    ref = np.concatenate([r for r in ref if len(r)]) if any(len(r) for r in ref) else np.zeros((1, 3))
    mid, half = ref.mean(0), max((ref.max(0) - ref.min(0)).max() / 2 + 0.15, 0.25)   # object + some scene around
    ax3.set_xlim(mid[0] - half, mid[0] + half); ax3.set_ylim(mid[1] - half, mid[1] + half)
    ax3.set_zlim(mid[2] - half, mid[2] + half)
    handles = [Line2D([], [], color=OBJECT_COLOR, marker="o", ls="", label="object points"),
               Line2D([], [], color=SELECTED_COLOR, lw=3, label=f"selected entry (rank {sel})"),
               Line2D([], [], color=OTHER_COLOR, lw=1, label="other candidates")]
    if bbox is not None:
        handles.append(Line2D([], [], color=BOX_COLOR, lw=1.5, label=bbox[2]))
    ax3.legend(handles=handles, fontsize=7, loc="upper left")
    ax_top.legend(handles=handles[:3], fontsize=7, loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    return fig

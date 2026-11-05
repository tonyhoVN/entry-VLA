"""Object-pose canonical frame for entry poses, from the F2G-Pose estimate of the entry object (models/f2g_embed.py).

F2G-Pose returns the object pose in the camera that saw it, T_CO = [R_cam_obj | t_cam_obj] (OpenCV camera axes, the
same back-projection as frame0 T_WC). With that camera's T_WC:

    T_WO = T_WC . T_CO                     (object -> world; F2G/NOCS object axes, y = object up)
    p_O  = R_WOᵀ (p_W - t_WO)              (object cloud and entry position)
    R_OE = R_WOᵀ R_WE                       (entry rotation)
    back to the world: p_WE = R_WO p_OE + t_WO,  R_WE = R_WO R_OE

Both position and orientation are relative to the estimated object pose. Errors computed in this frame equal world
errors for the same T_WO (rigid transform; the geodesic angle is invariant under left multiplication). T_WO is an
estimate, not the simulator's object pose; it is used for both the training targets and deployment.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

POSE_FRAME_KIND = "f2g_object"


def so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(M, np.float64))
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def T_WO_from_camera(T_WC: np.ndarray, R_cam_obj: np.ndarray, t_cam_obj: np.ndarray) -> np.ndarray:
    T_CO = np.eye(4)
    T_CO[:3, :3], T_CO[:3, 3] = so3(R_cam_obj), np.asarray(t_cam_obj, np.float64)
    T = np.asarray(T_WC, np.float64) @ T_CO
    T[:3, :3] = so3(T[:3, :3])
    return T


def points_to_object(T_WO: np.ndarray, p_W: np.ndarray) -> np.ndarray:
    """(..., 3) world points -> object frame."""
    return (np.asarray(p_W, np.float64) - T_WO[:3, 3]) @ T_WO[:3, :3]


def pose_to_object(T_WO: np.ndarray, p_WE: np.ndarray, R_WE: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return points_to_object(T_WO, p_WE), T_WO[:3, :3].T @ np.asarray(R_WE, np.float64)


def pose_to_world(T_WO: np.ndarray, p_OE: np.ndarray, R_OE: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """p_OE (..., 3), R_OE (..., 3, 3) -> world."""
    return np.asarray(p_OE, np.float64) @ T_WO[:3, :3].T + T_WO[:3, 3], T_WO[:3, :3] @ np.asarray(R_OE, np.float64)


# ------------------------------------------------------------------ yaw refinement against the observed cloud
def drop_stray_points(P: np.ndarray, k: int = 8, factor: float = 3.0) -> np.ndarray:
    """Boolean keep-mask: points whose distance to their k-th nearest neighbour is within factor x the median."""
    from scipy.spatial import cKDTree
    if len(P) <= k:
        return np.ones(len(P), bool)
    d = cKDTree(P).query(P, k + 1)[0][:, -1]
    return d <= factor * np.median(d)


def min_area_rect(xy: np.ndarray, step_deg: float = 0.25):
    """Minimum-area rectangle of 2D points (exact extents, so drop stray points first): angle (rad, [0, pi/2)),
    extents (2,) along (cos a, sin a) and (-sin a, cos a), centre (2,). Works for partial views (e.g. two visible
    sides of a box), where trimmed or PCA axes are biased."""
    best = None
    for a in np.deg2rad(np.arange(0.0, 90.0, step_deg)):
        d = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        uv = xy @ d.T
        lo, hi = uv.min(0), uv.max(0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, a, hi - lo, ((lo + hi) / 2) @ d)
    return best[1], best[2], best[3]


def refine_yaw_with_cloud(T_WO: np.ndarray, size: np.ndarray, points_W: np.ndarray, min_f2g_aspect: float = 1.25):
    """Correct the rotation about the object's up axis (F2G/NOCS y) with the observed cloud.

    The up axis of T_WO is kept. The cloud is projected on the plane normal to it and its minimum-area rectangle is
    fitted (after dropping stray points, drop_stray_points). F2G's longer horizontal axis (x or z by its predicted size) is aligned with the rectangle's long side, with
    the sign closest to F2G's own axis, so F2G's axis convention is kept and only a wrong yaw (e.g. long and short
    sides swapped) is corrected. Size and centre are re-fitted to the cloud: horizontal extents of the rectangle,
    height extent along up. Returns (T_WO_refined, size_refined (x, y, z), info).

    Applied only when F2G itself predicts an elongated footprint (longer / shorter horizontal size >= min_f2g_aspect,
    e.g. a box); for a near-round footprint (a mug) F2G's yaw comes from cues such as the handle, which a rectangle
    fit cannot replace, so the pose is returned unchanged (info["applied"] False). When F2G's long axis is about
    90 deg off (|cos| < 0.5 to both directions of the cloud's long side), the direction is chosen along F2G's other
    horizontal axis (positive dot), so the choice is the same in every episode."""
    T_WO = np.asarray(T_WO, np.float64)
    size = np.asarray(size, np.float64)
    aspect = float(max(size[0], size[2]) / max(min(size[0], size[2]), 1e-9))
    if aspect < min_f2g_aspect:
        return T_WO.copy(), size.copy(), {"applied": False, "f2g_aspect": round(aspect, 3), "yaw_correction_deg": 0.0,
                                          "centre_shift_m": 0.0}
    R, t = T_WO[:3, :3], T_WO[:3, 3]
    up, ax, az = R[:, 1], R[:, 0], R[:, 2]
    P = np.asarray(points_W, np.float64) - t
    keep = drop_stray_points(P)
    P = P[keep]
    xy = np.stack([P @ ax, P @ az], 1)                 # horizontal coordinates in F2G's (x, z) basis
    ang, ext, cen = min_area_rect(xy)
    d_long = np.array([np.cos(ang), np.sin(ang)]) if ext[0] >= ext[1] else np.array([-np.sin(ang), np.cos(ang)])
    long_ext, short_ext = max(ext), min(ext)
    f2g_long_is_x = float(size[0]) >= float(size[2])
    ref = np.array([1.0, 0.0]) if f2g_long_is_x else np.array([0.0, 1.0])
    other = ref[::-1]
    if abs(d_long @ ref) < 0.5:                         # about 90 deg off: fixed tie-break along the other axis
        if d_long @ other < 0:
            d_long = -d_long
    elif d_long @ ref < 0:
        d_long = -d_long
    v_long = d_long[0] * ax + d_long[1] * az            # world direction of the cloud's long side
    if f2g_long_is_x:
        x_new = v_long
        z_new = np.cross(x_new, up)
        sx, sz = long_ext, short_ext
    else:
        z_new = v_long
        x_new = np.cross(up, z_new)
        sx, sz = short_ext, long_ext
    R_new = so3(np.stack([x_new, up, z_new], 1))
    h = P @ up
    h_lo, h_hi = h.min(), h.max()
    t_new = t + cen[0] * ax + cen[1] * az + (h_lo + h_hi) / 2 * up
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_new, t_new
    yaw = float(np.degrees(np.arctan2(np.cross(ax, x_new) @ up, ax @ x_new)))
    info = {"applied": True, "f2g_aspect": round(aspect, 3), "yaw_correction_deg": round(yaw, 2), "centre_shift_m": round(float(np.linalg.norm(t_new - t)), 4),
            "long_axis": "x" if f2g_long_is_x else "z", "rect_extents_m": [round(float(e), 4) for e in ext],
            "stray_points_dropped": int((~keep).sum())}
    return T, np.array([sx, h_hi - h_lo, sz]), info

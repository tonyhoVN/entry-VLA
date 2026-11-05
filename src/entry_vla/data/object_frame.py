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

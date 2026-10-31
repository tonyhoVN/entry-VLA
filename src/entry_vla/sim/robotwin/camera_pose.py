"""RoboTwin static-camera poses <-> xyz + roll/pitch/yaw (used by scripts/robotwin/head_camera_gui.py).

RoboTwin (envs/camera/camera.py) places a static camera from ``position``, ``forward`` and ``left`` (world frame):
its SAPIEN camera frame has x = forward, y = left, z = up = forward x left. The GUI edits that frame as
  R_W_cam = Rz(yaw) @ Ry(pitch) @ Rx(roll)          (degrees; fixed-axis X, then Y, then Z)
so roll turns about the view axis, pitch > 0 tilts the view down, yaw turns about world z (yaw 0 looks along +x).
T_WC in OpenCV axes (x right, y down, z forward) = [-left, -up, forward].
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from ...geometry.rotations import rot_x, rot_y, rot_z


def rpy_to_matrix(rpy_deg: Sequence[float]) -> np.ndarray:
    r, p, y = np.deg2rad(np.asarray(rpy_deg, np.float64))
    return rot_z(y) @ rot_y(p) @ rot_x(r)


def matrix_to_rpy(R: np.ndarray) -> np.ndarray:
    """Inverse of rpy_to_matrix (pitch in [-90, 90] deg)."""
    R = np.asarray(R, np.float64)
    p = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    if abs(np.cos(p)) < 1e-9:                                  # gimbal lock: put everything in yaw
        return np.rad2deg([0.0, p, np.arctan2(-R[0, 1], R[1, 1])])
    return np.rad2deg([np.arctan2(R[2, 1], R[2, 2]), p, np.arctan2(R[1, 0], R[0, 0])])


def forward_left_to_matrix(forward: Sequence[float], left: Sequence[float]) -> np.ndarray:
    """RoboTwin's create_camera: columns forward, left, forward x left (normalised; left is not re-orthogonalised)."""
    f = np.asarray(forward, np.float64) / np.linalg.norm(forward)
    l = np.asarray(left, np.float64) / np.linalg.norm(left)
    return np.stack([f, l, np.cross(f, l)], axis=1)


def camera_info_to_xyz_rpy(info: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """static_camera_list entry -> (xyz, rpy_deg). forward/left defaults follow RoboTwin's camera.py."""
    pos = np.asarray(info["position"], np.float64)
    fwd = info.get("forward") or (-pos).tolist()
    left = info.get("left") or [-fwd[1], fwd[0], 0.0]
    return pos, matrix_to_rpy(forward_left_to_matrix(fwd, left))


def sapien_T(xyz: Sequence[float], rpy_deg: Sequence[float]) -> np.ndarray:
    """4x4 pose of the SAPIEN camera entity (x forward, y left, z up)."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rpy_to_matrix(rpy_deg), np.asarray(xyz, np.float64)
    return T


def opencv_T_WC(xyz: Sequence[float], rpy_deg: Sequence[float]) -> np.ndarray:
    """4x4 T_WC with OpenCV camera axes (x right, y down, z forward)."""
    T = sapien_T(xyz, rpy_deg)
    R = T[:3, :3]
    T[:3, :3] = np.stack([-R[:, 1], -R[:, 2], R[:, 0]], axis=1)
    return T


def camera_info(name: str, xyz: Sequence[float], rpy_deg: Sequence[float], digits: int = 4) -> Dict:
    """static_camera_list entry (RoboTwin embodiment config.yml / configs/robotwin/*.yaml) for this pose."""
    R = rpy_to_matrix(rpy_deg)
    rnd = lambda v: [round(float(x), digits) + 0.0 for x in v]           # + 0.0 drops -0.0
    return {"name": name, "position": rnd(xyz), "forward": rnd(R[:, 0]), "left": rnd(R[:, 1])}

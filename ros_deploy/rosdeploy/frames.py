"""Frames, TCP conventions and safety checks for the ROS deployment (numpy only, unit-tested offline).

Frames (``T_AB`` maps frame B -> A; 4x4 homogeneous; ROS quaternions are (x, y, z, w)):

* ``rail``  the robot's ``rail_link``. MoveIt goals and the Cartesian controllers' ``PoseStamped`` targets use it.
* ``W``     the RoboTwin world. The entry-pose model and the SmolVLA skill policy were trained there.
            ``T_W_rail`` = RoboTwin ``robot_pose`` of fr3-duo-soft: (0, -0.475, 0.755), yaw +90 deg.
* ``hand_tcp``  URDF link ``<arm>_fr3_hand_tcp`` of the ROS robot description: 0.1716 m below the hand
                (``ROS_HAND_TCP_M``; dual_arm_ws prismatic_fr3_duo.yaml ``tcp_xyz``, since 2026-11-07, was 0.195).
                The ROS controllers and MoveIt track it.
* ``rt_tcp``    RoboTwin's TCP (``robot.get_<arm>_tcp_pose()``). Entry poses and VLA states / actions are this
                frame. Measured from demo 0 of place_mug_cardbox (URDF FK vs the recorded pose, exact at frame 0
                for both arms): origin gripper_bias = 0.1716 m below the hand, x = the approach axis (hand_tcp z).
                With the ROS hand_tcp at 0.1716 the two frames share their origin; only the axes differ
                (``T_HANDTCP_RTTCP`` is a pure rotation).

RoboTwin's own URDF (configs/robots/prismatic_fr3_duo_soft.urdf, used to train and to mount RoboTwin's wrist
cameras) keeps its hand_tcp at 0.195 (``ROBOTWIN_HAND_TCP_M``); it is not used by the ROS side.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

# hand -> hand_tcp distance along the hand's z axis in the ROS URDF and in RoboTwin's URDF
ROS_HAND_TCP_M = 0.1716             # = RoboTwin's gripper_bias, so hand_tcp and the RoboTwin TCP share an origin
ROBOTWIN_HAND_TCP_M = 0.195
# hand_tcp -> RoboTwin TCP (fixed, both arms): rotation columns = rt_tcp axes in hand_tcp, offset along -z
R_HANDTCP_RTTCP = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
RT_TCP_OFFSET_M = ROS_HAND_TCP_M - 0.1716   # 0: the ROS hand_tcp is at the RoboTwin TCP origin (was 0.195 - 0.1716)


def make_T(R: np.ndarray, p: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R, np.float64), np.asarray(p, np.float64)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, np.float64)
    return make_T(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


T_HANDTCP_RTTCP = make_T(R_HANDTCP_RTTCP, [0.0, 0.0, -RT_TCP_OFFSET_M])
MODEL_TCPS = ("robotwin", "urdf_hand_tcp")


def model_tcp_transform(frames_cfg: Dict) -> np.ndarray:
    """ROS hand_tcp -> the TCP the models were trained in (``frames.model_tcp``).

    * ``robotwin`` (default): RoboTwin's TCP, ``T_HANDTCP_RTTCP`` (x = approach; sim-trained models).
    * ``urdf_hand_tcp``: a URDF ``<arm>_fr3_hand_tcp`` with the same axes as the ROS one but at
      ``model_hand_tcp_m`` below the hand (real-teleop models: FK of configs/robots/prismatic_fr3_duo_soft.urdf,
      0.195 m). The ROS hand_tcp sits ``ros_hand_tcp_m`` (default ROS_HAND_TCP_M) below the hand, so the model TCP is
      the ROS one shifted along its own z by the difference; no rotation.
    """
    kind = frames_cfg.get("model_tcp", "robotwin")
    if kind == "robotwin":
        return T_HANDTCP_RTTCP
    if kind == "urdf_hand_tcp":
        if "model_hand_tcp_m" not in frames_cfg:
            raise ValueError("frames.model_tcp urdf_hand_tcp needs frames.model_hand_tcp_m (hand -> model TCP, m)")
        dz = float(frames_cfg["model_hand_tcp_m"]) - float(frames_cfg.get("ros_hand_tcp_m", ROS_HAND_TCP_M))
        if abs(dz) > 0.1:                       # both are pad-tip TCPs of the same hand: a large gap is a typo
            raise ValueError(f"model and ROS hand_tcp differ by {dz:.3f} m (> 0.1 m)")
        return make_T(np.eye(3), [0.0, 0.0, dz])
    raise ValueError(f"frames.model_tcp must be one of {MODEL_TCPS}, got {kind!r}")


def T_from_xyz_yaw(xyz: Sequence[float], yaw_deg: float) -> np.ndarray:
    return make_T(Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix(), xyz)


def T_from_pose(xyz: Sequence[float], quat_xyzw: Sequence[float]) -> np.ndarray:
    """ROS pose (position, quaternion x y z w) -> 4x4."""
    return make_T(Rotation.from_quat(np.asarray(quat_xyzw, np.float64)).as_matrix(), xyz)


def pose_from_T(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """4x4 -> (position (3,), quaternion x y z w (4,)) for ROS messages."""
    T = np.asarray(T, np.float64)
    return T[:3, 3].copy(), Rotation.from_matrix(T[:3, :3]).as_quat()


class FrameMap:
    """Converts between the ROS side (rail_link, hand_tcp) and the model side (RoboTwin world, RoboTwin TCP)."""

    def __init__(self, T_W_rail: np.ndarray, T_handtcp_rttcp: np.ndarray = T_HANDTCP_RTTCP):
        self.T_W_rail = np.asarray(T_W_rail, np.float64)
        self.T_rail_W = inv_T(self.T_W_rail)
        self.X = np.asarray(T_handtcp_rttcp, np.float64)
        self.X_inv = inv_T(self.X)

    @classmethod
    def from_config(cls, cfg: Dict) -> "FrameMap":
        f = cfg["frames"]
        return cls(T_from_xyz_yaw(f["robotwin_rail_xyz"], f["robotwin_rail_yaw_deg"]), model_tcp_transform(f))

    # measured hand_tcp in rail -> RoboTwin TCP in W (VLA state, entry frame)
    def rt_tcp_W(self, T_rail_handtcp: np.ndarray) -> np.ndarray:
        return self.T_W_rail @ np.asarray(T_rail_handtcp, np.float64) @ self.X

    # RoboTwin TCP target in W (entry candidate, VLA action) -> hand_tcp target in rail (MoveIt / controller)
    def hand_tcp_rail(self, T_W_rttcp: np.ndarray) -> np.ndarray:
        return self.T_rail_W @ np.asarray(T_W_rttcp, np.float64) @ self.X_inv

    # camera extrinsics: T_rail_C (from TF) -> T_W_C (frame-0 input of the entry model)
    def camera_W(self, T_rail_C: np.ndarray) -> np.ndarray:
        return self.T_W_rail @ np.asarray(T_rail_C, np.float64)

    def point_rail_to_W(self, p_rail: Sequence[float]) -> np.ndarray:
        return (self.T_W_rail @ np.r_[np.asarray(p_rail, np.float64), 1.0])[:3]


# ------------------------------------------------------------------ gripper
def gripper_opening(names: Sequence[str], positions: Sequence[float], arm: str) -> Optional[float]:
    """Opening between the fingers (m) from /joint_states: finger_joint1 + finger_joint2, or 2 x finger_joint1
    when only joint1 is published (the second finger mirrors it). None if the arm's finger joint is absent."""
    idx = {n: i for i, n in enumerate(names)}
    j1, j2 = f"{arm}_fr3_finger_joint1", f"{arm}_fr3_finger_joint2"
    if j1 not in idx:
        return None
    q1 = float(positions[idx[j1]])
    return q1 + float(positions[idx[j2]]) if j2 in idx else 2.0 * q1


# ------------------------------------------------------------------ safety
def pose_step(T_a: np.ndarray, T_b: np.ndarray) -> Tuple[float, float]:
    """(translation m, rotation rad) between two poses."""
    T_a, T_b = np.asarray(T_a, np.float64), np.asarray(T_b, np.float64)
    dR = T_a[:3, :3].T @ T_b[:3, :3]
    ang = float(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
    return float(np.linalg.norm(T_b[:3, 3] - T_a[:3, 3])), ang


class SafetyError(RuntimeError):
    pass


def check_target(T_prev: np.ndarray, T_next: np.ndarray, safety: Dict) -> None:
    """Raise SafetyError when a Cartesian target jumps too far from the previous one or leaves the workspace box
    (both in rail_link, hand_tcp)."""
    dp, dr = pose_step(T_prev, T_next)
    if dp > float(safety["max_step_m"]) or dr > float(safety["max_step_rad"]):
        raise SafetyError(f"target step {dp:.3f} m / {np.degrees(dr):.1f} deg exceeds "
                          f"{safety['max_step_m']} m / {np.degrees(safety['max_step_rad']):.1f} deg")
    lo, hi = np.asarray(safety["workspace_min"], float), np.asarray(safety["workspace_max"], float)
    p = np.asarray(T_next, float)[:3, 3]
    if np.any(p < lo) or np.any(p > hi):
        raise SafetyError(f"target {np.round(p, 3).tolist()} outside workspace {lo.tolist()} .. {hi.tolist()}")

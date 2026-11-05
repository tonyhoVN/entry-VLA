"""Extra high-resolution scene camera for deployment videos (visualisation only; never a policy or predictor input).

``HDSceneCamera(cfg)`` is called with the RoboTwin env once per frame and returns (rgb uint8 HxWx3, K 3x3, T_WC 4x4 in
the OpenCV convention), creating its SAPIEN camera on the env's current scene the first time it sees that scene.
Views:
  overview  across the table from the robot (world +y side), looking at the midpoint of the entry object (env.cup)
            and the box (env.box_body_world()); needs both, as in the place_*_cardbox tasks
  fixed     cfg eye / target (world, m)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

# SAPIEN camera axes (x forward, y left, z up) -> OpenCV (x right, y down, z forward): columns = OpenCV axes in SAPIEN
SAPIEN_TO_CV = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """SAPIEN camera pose (x forward, y left, z up) at ``eye`` looking at ``target``: 4x4."""
    eye, target, up = (np.asarray(v, np.float64) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    left = np.cross(up, f)
    left /= np.linalg.norm(left)
    T = np.eye(4)
    T[:3, :3] = np.stack([f, left, np.cross(f, left)], 1)
    T[:3, 3] = eye
    return T


def intrinsics(width: int, height: int, fovy_rad: float) -> np.ndarray:
    fy = 0.5 * height / np.tan(0.5 * fovy_rad)
    return np.array([[fy, 0.0, 0.5 * width], [0.0, fy, 0.5 * height], [0.0, 0.0, 1.0]])


def sapien_to_cv(T_sapien: np.ndarray) -> np.ndarray:
    T = np.array(T_sapien, np.float64)
    T[:3, :3] = T[:3, :3] @ SAPIEN_TO_CV
    return T


def view_pose(env: Any, cfg: Dict[str, Any]) -> np.ndarray:
    view = cfg.get("view", "overview")
    if view == "fixed":
        return look_at(cfg["eye"], cfg["target"])
    if view != "overview":
        raise ValueError(f"video_hd.view: overview | fixed, got {view!r}")
    if not (hasattr(env, "cup") and hasattr(env, "box_body_world")):
        raise ValueError("video_hd.view=overview needs a task with env.cup and env.box_body_world(); use view: fixed")
    obj = np.asarray(env.cup.get_pose().p, np.float64)
    lo, hi = (np.asarray(x, np.float64) for x in env.box_body_world())
    c = np.array([(obj[0] + (lo[0] + hi[0]) / 2) / 2, (obj[1] + (lo[1] + hi[1]) / 2) / 2, float(lo[2])])
    off = np.asarray(cfg.get("offset", [0.0, 0.60, 0.45]), np.float64)
    return look_at(c + off, c)


class HDSceneCamera:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = dict(cfg)
        self.w, self.h = int(cfg.get("width", 1920)), int(cfg.get("height", 1080))
        self.fovy = np.deg2rad(float(cfg.get("fovy_deg", 55.0)))
        if not (64 <= self.w <= 3840 and 64 <= self.h <= 2160 and 10 <= np.degrees(self.fovy) <= 120):
            raise ValueError("video_hd: width in [64, 3840], height in [64, 2160], fovy_deg in [10, 120]")
        self.K = intrinsics(self.w, self.h, self.fovy)
        self.scene_id: Optional[int] = None
        self.cam = None
        self.T_WC: Optional[np.ndarray] = None

    def __call__(self, env: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        import sapien
        import transforms3d as t3d
        if self.scene_id != id(env.scene):                 # new scene after a reset: new camera, pose from this scene
            T = view_pose(env, self.cfg)
            self.cam = env.scene.add_camera(name="hd_video", width=self.w, height=self.h, fovy=float(self.fovy),
                                            near=0.01, far=100)
            self.cam.entity.set_pose(sapien.Pose(T[:3, 3], t3d.quaternions.mat2quat(T[:3, :3])))
            self.T_WC, self.scene_id = sapien_to_cv(T), id(env.scene)
        env._update_render()
        self.cam.take_picture()
        rgb = (np.clip(self.cam.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
        return rgb, self.K, self.T_WC

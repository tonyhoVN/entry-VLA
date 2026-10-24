"""Per-arm image masks rendered from the robot URDF, joint states and camera calibration, and a transparent colour
overlay that tells the two arms apart in videos shown to a video-language model.

Rendering: every triangle of each arm's link meshes is moved to the camera frame (OpenCV: x right, y down, z forward,
``T_WC`` camera -> world), projected with K and filled far-to-near (painter's algorithm), so where the arms overlap
the nearer one wins. Optionally a measured depth image removes pixels where the scene is in front of the arm
(``depth < arm depth - depth_tol``); without depth, objects in front of an arm are tinted too.
The masks come from the robot model and recorded joints only (no image analysis); they are as good as the joint
states, the model's placement (``T_W_root``) and the camera calibration. ``tcp_residual`` checks the first two.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..geometry.urdf import Urdf, load_geometry

BACKGROUND = 0
OCCLUDER = 255  # drawn (hides what is behind it) but never tinted; reset to BACKGROUND in the output


def _vertex_cluster(V: np.ndarray, F: np.ndarray, cell: float) -> Tuple[np.ndarray, np.ndarray]:
    """Decimate by merging vertices on a ``cell``-metre grid and dropping collapsed faces."""
    key = np.round(V / cell).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    F2 = inv[F]
    keep = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    return V[first], F2[keep]


class ArmMaskRenderer:
    """``groups``: label (1, 2, ...) -> link-name prefix (e.g. {1: "left_", 2: "right_"}); links matching no prefix
    (rail, base) are not drawn. ``geometry``: collision | visual (the other is used for links without one).
    ``untinted``: substrings of link names (e.g. hand, finger) that are drawn as occluders only: they hide the arm
    behind them but get no label. ``decimate_m``: vertex-cluster cell for meshes with more than ``max_faces`` faces."""

    def __init__(self, urdf: Urdf, groups: Mapping[int, str], geometry: str = "collision",
                 max_faces: int = 2000, decimate_m: float = 0.004, untinted: Sequence[str] = ()):
        self.urdf, self.groups, self.untinted = urdf, dict(groups), tuple(untinted)
        self.parts = []  # (link, label, V_link (n,3), F (m,3))
        for g in urdf.geometry(geometry):
            label = next((k for k, p in self.groups.items() if g.link.startswith(p)), None)
            if label is None:
                continue
            if any(sub in g.link for sub in self.untinted):
                label = OCCLUDER
            V, F = load_geometry(urdf, g)
            cell = decimate_m
            while len(F) > max_faces and cell < 0.05:
                V, F = _vertex_cluster(V, F, cell)
                cell *= 1.5
            self.parts.append((g.link, label, V, F))
        if not self.parts:
            raise ValueError(f"no link of {urdf.path} matches the prefixes {self.groups}")

    @property
    def num_faces(self) -> int:
        return int(sum(len(F) for *_, F in self.parts))

    def render(self, T_W_link: Mapping[str, np.ndarray], K: np.ndarray, T_WC: np.ndarray, width: int, height: int,
               depth: Optional[np.ndarray] = None, depth_tol: float = 0.02, near: float = 0.01
               ) -> Tuple[np.ndarray, np.ndarray]:
        """(labels uint8 HxW, 0 = background; arm depth float32 HxW, inf where no arm). ``depth``: measured metric
        depth (HxW, NaN/0 invalid) of the same camera, for occlusion by the scene."""
        import cv2
        T_CW = np.linalg.inv(np.asarray(T_WC, dtype=np.float64))
        tris, zs, labs = [], [], []
        for link, label, V, F in self.parts:
            T = T_CW @ T_W_link[link]
            P = V @ T[:3, :3].T + T[:3, 3]
            tri = P[F]  # (m, 3, 3) camera frame
            ok = (tri[..., 2] > near).all(1)
            if not ok.any():
                continue
            tri = tri[ok]
            uv = tri[..., :2] / tri[..., 2:3] @ np.asarray(K)[:2, :2].T + np.asarray(K)[:2, 2]
            inside = ((uv[..., 0].max(1) >= 0) & (uv[..., 0].min(1) < width) & (uv[..., 1].max(1) >= 0)
                      & (uv[..., 1].min(1) < height))
            tris.append(uv[inside])
            zs.append(tri[inside, :, 2].mean(1))
            labs.append(np.full(int(inside.sum()), label, np.uint8))
        labels = np.zeros((height, width), np.uint8)
        zbuf = np.full((height, width), np.inf, np.float32)
        if not tris:
            return labels, zbuf
        uv, z, lab = np.concatenate(tris), np.concatenate(zs), np.concatenate(labs)
        order = np.argsort(-z)  # far first; nearer triangles overwrite
        pts = np.round(uv[order] * 16).astype(np.int32)  # 4 fractional bits
        for p, zz, ll in zip(pts, z[order].astype(np.float32), lab[order]):
            cv2.fillConvexPoly(labels, p, int(ll), lineType=cv2.LINE_8, shift=4)
            cv2.fillConvexPoly(zbuf, p, float(zz), lineType=cv2.LINE_8, shift=4)
        labels[labels == OCCLUDER] = BACKGROUND
        if depth is not None:
            d = np.asarray(depth, dtype=np.float32)
            occluded = np.isfinite(d) & (d > 0) & (d < zbuf - depth_tol)
            labels[occluded] = BACKGROUND
            zbuf[occluded] = np.inf
        return labels, zbuf


def overlay(rgb: np.ndarray, labels: np.ndarray, colors: Mapping[int, Sequence[int]], alpha: float = 0.35,
            outline: int = 1) -> np.ndarray:
    """Blend ``colors[label]`` (RGB) into ``rgb`` where ``labels == label``, with an opaque ``outline``-px contour."""
    import cv2
    out = rgb.astype(np.float32).copy()
    for lab, c in colors.items():
        m = labels == lab
        if not m.any():
            continue
        out[m] = (1 - alpha) * out[m] + alpha * np.asarray(c, np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if outline > 0:
        for lab, c in colors.items():
            m = (labels == lab).astype(np.uint8)
            if m.any():
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(out, cs, -1, tuple(int(v) for v in c), outline)
    return out


def scale_K(K: np.ndarray, sx: float, sy: Optional[float] = None) -> np.ndarray:
    """Intrinsics of the same camera after resizing the image by (sx, sy) (pixel-centre convention)."""
    sy = sx if sy is None else sy
    K2 = np.asarray(K, dtype=np.float64).copy()
    K2[0, :] *= sx
    K2[1, :] *= sy
    K2[0, 2] += 0.5 * sx - 0.5
    K2[1, 2] += 0.5 * sy - 0.5
    return K2


def opengl_to_opencv(T_WC_gl: np.ndarray) -> np.ndarray:
    """Camera-to-world with OpenGL axes (x right, y up, looking along -z) -> OpenCV axes (y down, z forward)."""
    return np.asarray(T_WC_gl, dtype=np.float64) @ np.diag([1.0, -1.0, -1.0, 1.0])


def tcp_residual(urdf: Urdf, T_W_root: np.ndarray, qs: Sequence[Mapping[str, float]], link: str,
                 p_W: np.ndarray, offset: Sequence[float] = (0.0, 0.0, 0.0)) -> Dict[str, float]:
    """Distance (m) between the recorded TCP positions ``p_W`` (T, 3) and ``link`` origin + ``offset`` (link frame)
    from forward kinematics: checks the joint mapping and the model placement."""
    off = np.r_[np.asarray(offset, dtype=np.float64), 1.0]
    d = np.array([np.linalg.norm((urdf.fk(q, T_W_root)[link] @ off)[:3] - p) for q, p in zip(qs, np.asarray(p_W))])
    return {"median_m": float(np.median(d)), "max_m": float(d.max()), "frames": int(len(d))}


class ArmTint:
    """Config-driven tint for one dataset (a section of configs/arm_masks.yaml): builds the renderer and maps
    per-arm joint arrays to URDF joint names. ``T_W_root``: world pose of the URDF root link."""

    def __init__(self, cfg: Mapping, section: str, T_W_root: np.ndarray, repo_root: str = "."):
        import os
        s = cfg[section]
        self.cfg, self.s, self.T_W_root = cfg, s, np.asarray(T_W_root, dtype=np.float64)
        rel = lambda p: p if os.path.isabs(p) else os.path.join(repo_root, p)  # noqa: E731
        self.urdf = Urdf(rel(s["urdf"]), [rel(p) for p in s.get("package_dirs", [])])
        self.arms = list(s["groups"])
        self.labels = {arm: k + 1 for k, arm in enumerate(self.arms)}
        self.renderer = ArmMaskRenderer(self.urdf, {self.labels[a]: s["groups"][a] for a in self.arms},
                                        cfg.get("geometry", "collision"), cfg.get("max_faces", 2000),
                                        untinted=cfg.get("untinted_links", ()))
        self.colors = {self.labels[a]: cfg["colors"][a] for a in self.arms}

    def joints(self, arm_q: Mapping[str, Sequence[float]], fingers: Mapping[str, Sequence[float]]) -> Dict[str, float]:
        """URDF joint values from per-arm joint arrays (7) and finger joint values (m)."""
        off = {int(k): float(v) for k, v in (self.s.get("joint_offsets") or {}).items()}
        q = {}
        for arm, vals in arm_q.items():
            for k, v in enumerate(vals, 1):
                q[self.s["arm_joint"].format(arm=arm, k=k)] = float(v) + off.get(k, 0.0)
            for name, v in zip(self.s["finger_joints"], fingers.get(arm, [])):
                q[name.format(arm=arm)] = float(v)
        return q

    def fk(self, q: Mapping[str, float]) -> Dict[str, np.ndarray]:
        return self.urdf.fk(q, self.T_W_root)

    def apply(self, rgb: np.ndarray, T_W_link: Mapping[str, np.ndarray], K: np.ndarray, T_WC: np.ndarray,
              depth: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """(tinted RGB, label image) for one camera image (K for this image size, T_WC OpenCV camera -> world)."""
        labels, _ = self.renderer.render(T_W_link, K, T_WC, rgb.shape[1], rgb.shape[0], depth,
                                         self.cfg.get("depth_tol_m", 0.02))
        return overlay(rgb, labels, self.colors, self.cfg.get("alpha", 0.35), self.cfg.get("outline_px", 1)), labels

    def check(self, qs: Sequence[Mapping[str, float]], tcp_W: Mapping[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
        """tcp_residual per arm (recorded TCP positions ``tcp_W[arm]`` (T, 3), frames matching ``qs``)."""
        c = self.s["tcp_check"]
        return {arm: tcp_residual(self.urdf, self.T_W_root, qs, c["link"].format(arm=arm), tcp_W[arm], c["offset"])
                for arm in tcp_W}

    def describe(self) -> Dict:
        return {"urdf": self.urdf.path, "T_W_root": self.T_W_root.tolist(), "faces": self.renderer.num_faces,
                "colors": dict(self.cfg["colors"]), "color_names": dict(self.cfg["color_names"]),
                "alpha": self.cfg.get("alpha", 0.35), "geometry": self.cfg.get("geometry", "collision"),
                "untinted_links": list(self.cfg.get("untinted_links", ()))}

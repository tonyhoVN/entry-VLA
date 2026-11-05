"""Frozen F2G-Pose shape embedding (Zhang et al., "Geometry-Aware Foundation Feature Lifting for Direct RGB-D
Category-Level Object Pose Estimation", arXiv 2610.31623; code github.com/jrryzh/F2G-Pose, Apache-2.0; weights
huggingface.co/J3rr1/F2G-Pose, RADIO v2.5-L from nvidia/RADIO under NVIDIA's license).

F2G-Pose lifts frozen RADIO v2.5-L image features onto a single-view partial object cloud, encodes it with a DGCNN
tokenizer + MoE Transformer and max-pools a 1024-d global object feature. Its heads regress pose/size from that feature
and decode a completed 2048-point shape, so the feature has to carry the unobserved geometry. We take only that
global feature (``RGBDEncoder.forward(..., return_shape=False)``, before every head) as the 3D object embedding.

Input is one camera's view, as in the paper: RGB, metric depth, K, a binary object mask, preprocessed with F2G's own
``preprocess.prepare`` (336 px crop, 1024 points in the camera frame minus their median). The pose/size/shape heads
are run once more only for diagnostics (does it see a mug-sized object, is the completion plausible); their outputs
never feed the entry model.

PointNet++ CUDA ops: the released code needs a compiled ``pointnet2_ops`` (torch 2.4 / CUDA 12.4). If it is not
importable, an equivalent pure-torch module is installed under that name. It reproduces the CUDA farthest point
sampling exactly, including its skip of points with squared norm <= 1e-3 (they are never selected after the first).
"""

from __future__ import annotations

import os
import sys
import types
from typing import Any, Dict, Optional

import numpy as np

FPS_MAG_EPS = 1e-3      # pointnet2_ops furthest_point_sample: points with x^2+y^2+z^2 <= this are skipped


# ------------------------------------------------------------------------------------- pure-torch pointnet2 ops
def furthest_point_sample(xyz, npoint: int):
    """(B, N, 3) -> int32 (B, npoint), same rule as pointnet2_ops: start at index 0, then repeatedly take the point
    with the largest squared distance to the selected set, never selecting points with squared norm <= 1e-3."""
    import torch
    B, N, _ = xyz.shape
    x = xyz.float()
    skip = (x * x).sum(-1) <= FPS_MAG_EPS
    dist = torch.full((B, N), 1e10, device=x.device)
    idx = torch.zeros(B, npoint, dtype=torch.long, device=x.device)
    far = torch.zeros(B, dtype=torch.long, device=x.device)
    ar = torch.arange(B, device=x.device)
    for i in range(npoint):
        idx[:, i] = far
        if i == npoint - 1:
            break
        d = ((x - x[ar, far][:, None]) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = dist.masked_fill(skip, -1.0).argmax(-1)    # CUDA kernel: skipped points never become "best"
    return idx.int()


def gather_operation(features, idx):
    """(B, C, N), (B, M) -> (B, C, M)."""
    import torch
    i = idx.long()[:, None, :].expand(-1, features.shape[1], -1)
    return torch.gather(features, 2, i)


def three_nn(unknown, known):
    """(B, n, 3), (B, m, 3) -> (distance (B, n, 3), int idx (B, n, 3)); distance = sqrt of squared distance."""
    import torch
    d2 = ((unknown[:, :, None, :] - known[:, None, :, :]) ** 2).sum(-1)
    d2, i = torch.topk(d2, 3, dim=-1, largest=False, sorted=True)
    return torch.sqrt(d2), i.int()


def three_interpolate(features, idx, weight):
    """(B, C, m), (B, n, 3), (B, n, 3) -> (B, C, n) = sum_k weight_k * features[..., idx_k]."""
    import torch
    B, C, _ = features.shape
    n = idx.shape[1]
    g = torch.gather(features, 2, idx.long().reshape(B, 1, n * 3).expand(-1, C, -1)).reshape(B, C, n, 3)
    return (g * weight[:, None]).sum(-1)


def install_pointnet2_shim(force: bool = False) -> str:
    """Make ``from pointnet2_ops import pointnet2_utils`` work; returns "cuda" (real extension) or "torch" (shim)."""
    if not force:
        try:
            from pointnet2_ops import pointnet2_utils  # noqa: F401
            return "cuda"
        except ImportError:
            pass
    utils = types.ModuleType("pointnet2_ops.pointnet2_utils")
    for f in (furthest_point_sample, gather_operation, three_nn, three_interpolate):
        setattr(utils, f.__name__, f)
    pkg = types.ModuleType("pointnet2_ops")
    pkg.pointnet2_utils = utils
    sys.modules["pointnet2_ops"], sys.modules["pointnet2_ops.pointnet2_utils"] = pkg, utils
    return "torch"


class _Attr(dict):
    """Recursive attribute dict (stands in for easydict.EasyDict, which F2G's estimator uses for its config)."""
    def __init__(self, d=None):
        super().__init__()
        for k, v in (d or {}).items():
            self[k] = _Attr(v) if isinstance(v, dict) else v

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


# ------------------------------------------------------------------------------------------------ embedder
class F2GEmbedder:
    """``embed(rgb, depth_m, K, mask) -> {"feature": (1024,), diagnostics...}`` with the frozen F2G-Pose model."""

    FEATURE_DIM = 1024

    def __init__(self, repo: str, checkpoint: str, radio_repository: str, radio_checkpoint: str,
                 device: str = "cuda:0", seed: int = 0, force_torch_ops: bool = False):
        import torch
        self.ops = install_pointnet2_shim(force=force_torch_ops)
        src = os.path.join(repo, "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from f2g_pose.model import F2GPose
        from f2g_pose.preprocess import prepare
        self._prepare, self.seed, self.device = prepare, int(seed), torch.device(device)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = payload.get("config")
        if config is None:
            raise ValueError(f"{checkpoint} has no embedded config (use the exported f2g-pose.pt)")
        self.config = config
        mc = _Attr(config["model"])
        mc.radio_repository, mc.radio_checkpoint = str(radio_repository), str(radio_checkpoint)
        self.model = F2GPose(mc)
        state = payload.get("state_dict", payload.get("base_model", payload))
        state = {k.removeprefix("module."): v for k, v in state.items()}
        res = self.model.load_state_dict(state, strict=False)
        missing = [k for k in res.missing_keys if not k.startswith("base_model.radio_encoder.")]
        if missing or res.unexpected_keys:
            raise ValueError(f"incompatible F2G checkpoint: missing={missing[:5]} unexpected={res.unexpected_keys[:5]}")
        self.model.to(self.device).eval().requires_grad_(False)
        self.image_size = int(config.get("image_size", 336))
        self.n_points = int(config.get("input_points", 1024))
        self.provenance = {"model": "F2G-Pose (arXiv 2610.31623)", "checkpoint": os.path.basename(checkpoint),
                           "radio": os.path.basename(radio_checkpoint), "feature": "RGBDEncoder global_feature "
                           "(max-pooled, before the pose/size/shape heads)", "dim": self.FEATURE_DIM,
                           "pointnet2_ops": self.ops, "image_size": self.image_size, "input_points": self.n_points}

    def embed(self, rgb: np.ndarray, depth_m: np.ndarray, K: np.ndarray, mask: np.ndarray,
              diagnostics: bool = True, T_CO: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """One camera view; depth in metres (depth_scale 1). Raises ValueError on < 50 valid masked points.

        ``T_CO`` (object -> camera, e.g. F2G's own pose estimate) also returns ``feature_object``: the same encoder on
        the same points and pixels, with the points in the object frame, p_O = R_COᵀ (p_cam - t_CO), instead of the
        camera frame minus their median. The RADIO features are looked up per point by pixel (rows, cols), so only
        the xyz input changes. F2G was trained on camera-frame input; this is outside its training distribution."""
        import torch
        obs = self._prepare(rgb, depth_m.astype(np.float32), K, mask.astype(np.uint8), 1.0, seed=self.seed,
                            image_size=self.image_size, n_points=self.n_points)
        xyz, img, rows, cols = obs.tensors(self.device)
        with torch.inference_mode():
            _, g = self.model.base_model(xyz, img, rows, cols, return_shape=False)
            out = {"feature": g[0].float().cpu().numpy(), "observed_center_cam_m": obs.center.astype(np.float32),
                   "n_valid_depth_px": int(obs.valid_depth_pixels)}
            if T_CO is not None:
                T_CO = np.asarray(T_CO, np.float64)
                p_O = (obs.points.astype(np.float64) + obs.center - T_CO[:3, 3]) @ T_CO[:3, :3]
                xo = torch.as_tensor(p_O[None], dtype=xyz.dtype, device=xyz.device)
                _, go = self.model.base_model(xo, img, rows, cols, return_shape=False)
                out["feature_object"] = go[0].float().cpu().numpy()
            if diagnostics:
                from f2g_pose.geometry import compute_rotation_matrix_from_ortho6d
                ret = self.model(xyz, img, rows, cols, return_shape=True)
                out["size_m"] = ret[4][0].float().cpu().numpy()
                out["R_cam_obj"] = compute_rotation_matrix_from_ortho6d(ret[2])[0].float().cpu().numpy()
                out["t_cam_obj_m"] = (ret[3][0].float().cpu().numpy() + obs.center).astype(np.float32)
                out["shape_cam_m"] = (ret[1][0].float().cpu().numpy() + obs.center).astype(np.float32)
        return out


def embedder_from_index(geo: Dict[str, Any], device: str, root: Optional[str] = None) -> F2GEmbedder:
    """Rebuild the embedder from a cache index "geo" entry (paths relative to the repo root unless absolute)."""
    j = (lambda p: p if os.path.isabs(p) or root is None else os.path.join(root, p))  # noqa: E731
    return F2GEmbedder(j(geo["repo"]), j(geo["checkpoint_path"]), j(geo["radio_repository"]),
                       j(geo["radio_checkpoint_path"]), device=device, seed=geo.get("seed", 0))

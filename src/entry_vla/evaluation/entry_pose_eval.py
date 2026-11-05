"""Offline entry-pose metrics for sampled models (diffusion): held-out position / rotation error of the deployed
choice (medoid), one random sample, the oracle minimum over K samples, sample spread, and two non-learned baselines.

All poses are in the canonical object frame of the query (p_C = p_W - centroid, R_C = R_W), so a position error in
p_C equals the world error. Rotation errors are gripper-symmetric geodesic angles (a parallel gripper is unchanged by
a pi turn about its z axis).

Baselines (computed from the TRAIN split only, per group, e.g. task/skill kind/arm):
  task_mean     mean train entry of the group: mean p_C, chordal-mean rotation
  nearest_demo  the entry of the train demo of the same group whose object centroid (world) is nearest to the query's,
                re-applied relative to the query object: p_C = p_C(demo), R = R(demo). "Nearest demo entry".
Metrics are offline agreement with demo entry poses, not task success.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

RZ_PI = np.diag([-1.0, -1.0, 1.0])
ROT_WEIGHT_M_PER_RAD = 0.1


def so3_project(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def geodesic(Ra, Rb):
    c = (np.trace(np.swapaxes(Ra, -1, -2) @ Rb, axis1=-2, axis2=-1) - 1) / 2
    return np.arccos(np.clip(c, -1, 1))


def sym_geodesic(Ra, Rb):
    return np.minimum(geodesic(Ra, Rb), geodesic(Ra, Rb @ RZ_PI))


def medoid_order(P: np.ndarray, R: np.ndarray, w: float = ROT_WEIGHT_M_PER_RAD) -> np.ndarray:
    """Sample indices ranked by summed distance to the other samples (P (S, 3), R (S, 3, 3)); [0] is the medoid."""
    d = np.linalg.norm(P[:, None] - P[None], axis=-1) + w * sym_geodesic(R[:, None], R[None])
    return np.argsort(d.sum(1), kind="stable")


def nearest_demo(train: Dict[str, np.ndarray], centroid: np.ndarray, groups: np.ndarray):
    """(pos_C (B, 3), rot (B, 3, 3), demo index (B,)) of the nearest train demo of the same group (by object centroid).
    Queries whose group has no train demo use all train demos."""
    P, R, idx = [], [], []
    for c, g in zip(centroid, groups):
        cand = np.flatnonzero(train["group"] == g)
        if not len(cand):
            cand = np.arange(len(train["group"]))
        j = cand[np.linalg.norm(train["centroid"][cand] - c, axis=1).argmin()]
        P.append(train["tgt_pos_C"][j])
        R.append(train["tgt_rot"][j])
        idx.append(j)
    return np.stack(P), np.stack(R), np.asarray(idx)


def pose_metrics(P: np.ndarray, R: np.ndarray, tgt_pos: np.ndarray, tgt_rot: np.ndarray, groups: np.ndarray,
                 centroid: np.ndarray, train: Dict[str, np.ndarray], first_sample: int = 0,
                 w: float = ROT_WEIGHT_M_PER_RAD) -> Dict:
    """P (B, K, 3), R (B, K, 3, 3) samples; targets (B, 3), (B, 3, 3); ``train`` has group, centroid, tgt_pos_C,
    tgt_rot (rotations as used for training). Means over queries, plus per group and per query."""
    B, K = P.shape[:2]
    pe = np.linalg.norm(P - tgt_pos[:, None], axis=-1)                   # (B, K)
    re = sym_geodesic(R, tgt_rot[:, None])
    b = np.arange(B)
    med = np.array([medoid_order(P[i], R[i], w)[0] for i in range(B)])
    best = (pe + w * re).argmin(1)
    per = {"medoid_pos_m": pe[b, med], "medoid_rot_rad": re[b, med],
           "sample1_pos_m": pe[:, first_sample], "sample1_rot_rad": re[:, first_sample],
           "min_over_K_pos_m": pe[b, best], "min_over_K_rot_rad": re[b, best],
           "sample_spread_m": np.linalg.norm(P - P.mean(1, keepdims=True), axis=-1).mean(1)}
    means = {}
    for g in np.unique(train["group"]):
        m = train["group"] == g
        means[g] = (train["tgt_pos_C"][m].mean(0), so3_project(train["tgt_rot"][m].sum(0)))
    glob_ = (train["tgt_pos_C"].mean(0), so3_project(train["tgt_rot"].sum(0)))
    mp = np.stack([means.get(g, glob_)[0] for g in groups])
    mR = np.stack([means.get(g, glob_)[1] for g in groups])
    per["task_mean_pos_m"], per["task_mean_rot_rad"] = np.linalg.norm(mp - tgt_pos, axis=1), sym_geodesic(mR, tgt_rot)
    nP, nR, nidx = nearest_demo(train, centroid, groups)
    per["nearest_demo_pos_m"], per["nearest_demo_rot_rad"] = np.linalg.norm(nP - tgt_pos, axis=1), sym_geodesic(nR, tgt_rot)
    res = {k: float(v.mean()) for k, v in per.items()}
    res["K"], res["n"] = int(K), int(B)
    res["per_group"] = {str(g): {**{k: float(v[groups == g].mean()) for k, v in per.items()}, "n": int((groups == g).sum())}
                        for g in np.unique(groups)}
    res["per_query"] = {k: [round(float(x), 5) for x in v] for k, v in per.items()}
    res["per_query"]["nearest_demo_index"] = nidx.tolist()
    return res


def summary_line(res: Optional[Dict]) -> Dict:
    keys = ("medoid_pos_m", "medoid_rot_rad", "min_over_K_pos_m", "min_over_K_rot_rad", "sample_spread_m",
            "nearest_demo_pos_m", "nearest_demo_rot_rad", "task_mean_pos_m", "task_mean_rot_rad")
    return {k: round(res[k], 4) for k in keys} if res else {}


def ranked_candidates(P: np.ndarray, R: np.ndarray, centroid: np.ndarray, top: int,
                      w: float = ROT_WEIGHT_M_PER_RAD, T_WO: Optional[np.ndarray] = None) -> list:
    """World-frame candidates (quaternion xyzw), medoid first. P (K, 3), R (K, 3, 3) in the model frame:
    centroid frame (p_W = p_C + centroid, R_W = R) or, with T_WO, the object frame (p_W = R_WO p + t_WO,
    R_W = R_WO R). The medoid ranking is the same in either frame (rigid transform)."""
    from scipy.spatial.transform import Rotation
    d = np.linalg.norm(P[:, None] - P[None], axis=-1) + w * sym_geodesic(R[:, None], R[None])
    order = medoid_order(P, R, w)
    if T_WO is None:
        PW, RW = P + np.asarray(centroid, np.float64), R
    else:
        T_WO = np.asarray(T_WO, np.float64)
        PW, RW = P @ T_WO[:3, :3].T + T_WO[:3, 3], T_WO[:3, :3] @ R
    return [{"rank": i, "pos_world": PW[k].tolist(), "quat_xyzw": Rotation.from_matrix(RW[k]).as_quat().tolist(),
             "pos_canonical": P[k].tolist(), "rot_canonical": np.asarray(R[k]).tolist(),
             "medoid_score": float(d[k].sum())} for i, k in enumerate(order[:top])]

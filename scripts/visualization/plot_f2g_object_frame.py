#!/usr/bin/env python3
"""Figure for one entry sample: the F2G-Pose estimate on the frame-0 head image and the object cloud in its frame.

Panels
  (a) head RGB (F2G only, no entry poses): Qwen3-VL detection box (2D), F2G 3D bounding box (centred on t_CO, axes R_CO, extents = predicted size,
      the convention of F2G's demo.py), object axes (x red, y green = object up, z blue), F2G completed shape (dots)
  (b, c) the merged three-camera object cloud in the object frame (p_O = R_WOᵀ (p_W - t_WO)) from two viewpoints, with
      the F2G box, the object axes and the demo entry TCP pose of this sample (--approach-axis: RoboTwin hand x, real Franka TCP z)
Predictions (--ckpt, repeatable): each checkpoint's K DDIM samples for this sample, from the inputs stored in its own
training cache (no re-detection), mapped to the world with that cache's frame (centroid or F2G object frame) and drawn
with the demo entry: medoid (the deployed choice) as a TCP pose, the other samples as dots, errors to the demo in the
legend (position m, gripper-symmetric rotation rad). Mark train-split samples as such: they are not held-out.
Reads the caches and the frame-0 RGB-D; only the entry models are run (one forward pass each, GPU or CPU).

  python scripts/visualization/plot_f2g_object_frame.py \\
      --cache data/entry_train/robotwin_place_mug_cardbox_s2gt_objf --sample place_mug_cardbox/episode_0000000_S1_right.npz \\
      --out runs/figures/f2g_object_frame/ep00_S1_right.png \
      --ckpt objf_pointnet=runs/entry_diffusion/objf_compare/objf_textcloud_seed0/best.pt \
      --ckpt centroid_stage4=runs/entry_diffusion/robotwin_place_mug_cardbox_s2gt/best.pt
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if (SIGNS[a] != SIGNS[b]).sum() == 1]
AXIS_COLORS = ("tab:red", "tab:green", "tab:blue")


def box_corners(R, t, size):
    return (SIGNS * np.asarray(size) / 2) @ np.asarray(R).T + np.asarray(t)


def project(K, P):
    P = np.atleast_2d(P)
    uv = P[:, :2] / P[:, 2:3]
    return uv * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


PRED_COLORS = ("magenta", "deepskyblue", "gold", "red")
REFINED_C = "lime"


def predict_from_cache(ckpt_path, sample, K, device, seed):
    """World-frame samples (P (K, 3), R (K, 3, 3)) and the medoid index of one checkpoint on one cached sample."""
    import torch
    from entry_vla.evaluation.entry_pose_eval import medoid_order
    from entry_vla.models.entry_diffusion import EntryDiffusion, EntryDiffusionConfig
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    targs, fn = ck["args"], ck["feat_norm"]
    index = json.load(open(os.path.join(targs["cache"], "index.json")))
    z = np.load(os.path.join(targs["cache"], sample))
    n = z["obj_points"].shape[0]
    pts = z["obj_points"][np.linspace(0, n - 1, targs["n_points"]).astype(int)]
    cf = z["crop_feat"].astype(np.float32)[:targs["max_views"]]
    crop = np.zeros((targs["max_views"], cf.shape[1]), np.float32)
    crop[:len(cf)] = (cf - fn["mu_v"]) / fn["sd_v"]
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x)[None], dtype=dt, device=dev)  # noqa: E731
    batch = {"obj_points": T(pts), "centroid": T(z["centroid"]), "crop_feat": T(crop),
             "text_feat": T((z["text_feat"].astype(np.float32) - fn["mu_t"]) / fn["sd_t"]),
             "crop_mask": T(np.arange(targs["max_views"]) < len(cf), torch.bool)}
    if ck["config"].get("point_encoder", "pointnet") != "pointnet":
        batch["geo_feat"] = T((z["geo_feat"].astype(np.float32) - fn["mu_g"]) / fn["sd_g"])
    model = EntryDiffusion(EntryDiffusionConfig(**ck["config"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    g = torch.Generator(device=dev).manual_seed(seed)
    P, R = model.sample(batch, K, targs["ddim_steps"], targs["guidance"], g)
    P, R = P[0].float().cpu().numpy().astype(float), R[0].float().cpu().numpy().astype(float)
    med = int(medoid_order(P, R)[0])
    if (index.get("pose_frame") or {}).get("kind") == "f2g_object":
        T_WO = z["T_WO"].astype(float)
        P, R = P @ T_WO[:3, :3].T + T_WO[:3, 3], T_WO[:3, :3] @ R
        frame = "F2G object frame"
    else:
        P, frame = P + z["centroid"].astype(float), "centroid frame"
    cfg = ck["config"]
    shape = {"pointnet": "PointNet++ on the {f} cloud", "f2g": "F2G encoder feature ({g} points)",
             "both": "PointNet++ + F2G feature"}[cfg.get("point_encoder", "pointnet")]
    shape = shape.format(f="object-frame" if "object" in frame else "merged",
                         g="object-frame" if (index.get("geo") or {}).get("frame") == "object" else "camera-frame")
    inputs = [x for x, on in (("instruction text", cfg.get("use_text", True)), (shape, True),
                              ("head image crop", cfg.get("use_vision", True)),
                              ("world centroid", cfg.get("use_centroid", True))) if on]
    how = ("pose (position + rotation) relative to the F2G-estimated object pose" if "object" in frame else
           "position relative to the object-cloud centroid, rotation in world axes")
    return P, R, med, {"frame": frame, "step": ck["step"], "split": next(
        x["split"] for x in index["episodes"] if x["file"] == sample),
        "description": f"diffusion; {how}; inputs: {', '.join(inputs)}"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="data/entry_train/robotwin_place_mug_cardbox_s2gt_objf")
    ap.add_argument("--sample", default="place_mug_cardbox/episode_0000000_S1_right.npz", help="file in the cache index")
    ap.add_argument("--out", default="runs/figures/f2g_object_frame/ep00_S1_right.png")
    ap.add_argument("--ckpt", action="append", default=[], help="NAME=path/best.pt, repeatable (max 4); the method note under the figure is "
                                                                    "built from the checkpoint and its cache")
    ap.add_argument("--samples", type=int, default=16, help="K samples per checkpoint (1-64)")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--approach-axis", choices=("x", "y", "z"), default="x",
                    help="TCP axis that points along the approach (label only): x = RoboTwin hand, z = Franka fr3_hand_tcp "
                         "(real dual-arm data)")
    a = ap.parse_args()
    if len(a.ckpt) > len(PRED_COLORS) or not 1 <= a.samples <= 64:
        raise SystemExit(f"at most {len(PRED_COLORS)} --ckpt and 1 <= --samples <= 64")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from entry_vla.data.robotwin_entry import load_frame0

    index = json.load(open(os.path.join(a.cache, "index.json")))
    if (index.get("pose_frame") or {}).get("kind") != "f2g_object":
        raise SystemExit(f"{a.cache} is not an object-frame cache (build_object_frame_cache.py)")
    e = next(x for x in index["episodes"] if x["file"] == a.sample)
    z = np.load(os.path.join(a.cache, a.sample))
    cam = index["pose_frame"]["camera"]
    v = load_frame0(f"{index['frame0']}/{e['task']}/{e['episode']}/frame0_rgbd.npz")[cam]
    R, t, size = z["f2g_R_cam_obj"].astype(float), z["f2g_t_cam_obj_m"].astype(float), z["f2g_size_m"].astype(float)
    det = json.loads(str(z["detections"]))[cam]
    from entry_vla.data.object_frame import pose_to_object
    from entry_vla.evaluation.entry_pose_eval import sym_geodesic
    T_WO = z["T_WO"].astype(float)
    refined = "T_WO_f2g" in z.files and bool(z["yaw_refine_applied"])  # cache built with --refine-yaw, applied
    if refined:                                                        # frame = corrected pose; raw F2G pose drawn too
        T_CW = np.linalg.inv(v.T_WC)
        T_C = T_CW @ T_WO
        R_ref_c, t_ref_c, size_ref = T_C[:3, :3], T_C[:3, 3], z["obj_size_m"].astype(float)
        T_rel = np.linalg.inv(T_WO) @ z["T_WO_f2g"].astype(float)     # raw F2G pose in the corrected frame
    p_E, R_E = z["tgt_pos_C"].astype(float), z["tgt_rot"].astype(float)          # demo entry, object frame
    poses, notes = [("demo entry", "black", p_E, R_E, None, "")], []
    for c, spec in zip(PRED_COLORS, a.ckpt):
        name, path = spec.split("=", 1)
        PW, RW, med, info = predict_from_cache(path, a.sample, a.samples, a.device, a.seed)
        PO, RO = pose_to_object(T_WO, PW, RW)
        ep_, er_ = np.linalg.norm(PO[med] - p_E), float(sym_geodesic(RO[med], R_E))
        notes.append(f"{name}: {info['description']}")
        poses.append((f"{name} (medoid): {ep_ * 100:.1f} cm, {er_:.2f} rad from demo", c, PO[med], RO[med], PO,
                      info["split"]))
        print(json.dumps({"ckpt": name, "pos_err_m": round(ep_, 4), "rot_err_rad": round(er_, 3), **info}))

    fig = plt.figure(figsize=(17, 5.6))
    # (a) image
    ax = fig.add_subplot(1, 3, 1)
    ax.imshow(v.rgb)
    shape_uv = project(v.K, z["f2g_shape_cam_m"])
    ax.scatter(shape_uv[:, 0], shape_uv[:, 1], s=0.6, c="yellow", alpha=0.5, label="F2G completed shape")
    x0, y0, x1, y1 = det["bbox_xyxy"]
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=1.5, ls="--",
                               label="detection box (Qwen3-VL)"))
    cuv = project(v.K, box_corners(R, t, size))
    for i, (p, q) in enumerate(EDGES):
        ax.plot(*cuv[[p, q]].T, c="orange", lw=1.4 if refined else 1.8, ls="--" if refined else "-",
                label="F2G 3D box" + (" (raw)" if refined else "") if i == 0 else None)
    Ra, ta, sa = (R_ref_c, t_ref_c, size_ref) if refined else (R, t, size)
    if refined:
        cuv = project(v.K, box_corners(Ra, ta, sa))
        for i, (p, q) in enumerate(EDGES):
            ax.plot(*cuv[[p, q]].T, c=REFINED_C, lw=1.8, label="corrected box (yaw fitted to cloud)" if i == 0 else None)
    o = project(v.K, ta)[0]
    for k in range(3):
        tip = project(v.K, ta + Ra[:, k] * sa.max() * 0.6)[0]
        ax.plot([o[0], tip[0]], [o[1], tip[1]], c=AXIS_COLORS[k], lw=2.5,
                label=f"object {'xyz'[k]}" + (" (corrected)" if refined else ""))
    pad = 1.2 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.set_xlim(max(cx - pad, 0), min(cx + pad, v.rgb.shape[1]))
    ax.set_ylim(min(cy + pad, v.rgb.shape[0]), max(cy - pad, 0))
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title(f"(a) {cam} camera, frame 0: F2G-Pose estimate" + (" and its yaw correction" if refined else "")
                 + f"\nF2G size {np.round(size, 3).tolist()} m" + (
                     f"; corrected {np.round(size_ref, 3).tolist()} m, yaw {float(z['yaw_correction_deg']):+.1f} deg"
                     if refined else ""), fontsize=9)
    ax.axis("off")

    # (b, c) object-frame cloud
    P, C = z["obj_points"][:, :3], np.clip(z["obj_points"][:, 3:6], 0, 1)
    if C.max() > 1.0 or z["obj_points"][:, 3:6].max() > 1.0:
        C = np.clip(z["obj_points"][:, 3:6] / 255.0, 0, 1)
    corners_O = box_corners(np.eye(3), np.zeros(3), size_ref if refined else size)
    corners_raw = box_corners(T_rel[:3, :3], T_rel[:3, 3], size) if refined else None
    L = (size_ref if refined else size).max() * 0.6
    for j, (elev, azim) in enumerate(((20, -60), (89, -90))):
        ax = fig.add_subplot(1, 3, 2 + j, projection="3d")
        ax.scatter(*P.T, c=C, s=1.5, depthshade=False)
        for p, q in EDGES:
            ax.plot(*corners_O[[p, q]].T, c=REFINED_C if refined else "orange", lw=1.2)
            if refined:
                ax.plot(*corners_raw[[p, q]].T, c="orange", lw=1.0, ls="--")
        for k in range(3):
            ax.plot([0, L * (k == 0)], [0, L * (k == 1)], [0, L * (k == 2)], c=AXIS_COLORS[k], lw=2.5)
        for name, c, p, Rp, samp, _ in poses:                   # entry TCP poses
            if samp is not None:
                ax.scatter(*samp.T, c=c, s=6, alpha=0.5, depthshade=False)
            ax.scatter(*p, c=c, s=40, marker="x", depthshade=False, label=name if j == 0 else None)
            for k in range(3):
                ax.plot(*np.stack([p, p + Rp[:, k] * L * 0.6]).T, c=AXIS_COLORS[k], lw=2,
                        ls="-." if samp is None else "--")
        pts = np.vstack([P, corners_O] + ([corners_raw] if refined else []) + [p[None] for _, _, p, _, _, _ in poses])
        mid, r = (pts.max(0) + pts.min(0)) / 2, (pts.max(0) - pts.min(0)).max() / 2
        ax.set_xlim(mid[0] - r, mid[0] + r), ax.set_ylim(mid[1] - r, mid[1] + r), ax.set_zlim(mid[2] - r, mid[2] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim, vertical_axis="y")       # object y = up
        ax.set_xlabel("x_O [m]"), ax.set_ylabel("y_O [m] (up)"), ax.set_zlabel("z_O [m]")
        ax.tick_params(labelsize=6)
        if j == 1:                                              # top view: the up axis points at the viewer
            ax.set_yticklabels([]), ax.set_ylabel("")
        ax.set_title(f"({'bc'[j]}) merged cloud in the {'corrected ' if refined else ''}F2G object frame, "
                     f"{'side view' if j == 0 else 'top view'}\n"
                     f"TCP axes x / y / z = R / G / B, {a.approach_axis} = approach; demo dash-dot, predictions dashed",
                     fontsize=9)
        if j == 0:
            ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(-0.05, 1.02))
    fig.suptitle(f"{e['task']} {e['episode']} {e['skill_id']} {e['skill']} ({e['arm']} arm), object {e['object']!r}; "
                 f"|t_WO - cloud centroid| = {np.linalg.norm(z['T_WO'][:3, 3] - z['centroid']):.3f} m; split {e['split']}"
                 + (" (training sample: predictions are not held-out)" if e["split"] == "train" else "")
                 + f"; K = {a.samples}", fontsize=10)
    if notes:
        fig.text(0.01, 0.01, "\n".join(notes), fontsize=9, va="bottom", ha="left")
    fig.tight_layout(rect=(0, 0.035 * len(notes), 1, 1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=140)
    print(a.out)


if __name__ == "__main__":
    main()

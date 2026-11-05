#!/usr/bin/env python3
"""Figure for one entry sample: the F2G-Pose estimate on the frame-0 head image and the object cloud in its frame.

Panels
  (a) head RGB: Qwen3-VL detection box (2D), F2G 3D bounding box (centred on t_CO, axes R_CO, extents = predicted size,
      the convention of F2G's demo.py), object axes (x red, y green = object up, z blue), F2G completed shape (dots)
  (b, c) the merged three-camera object cloud in the object frame (p_O = R_WOᵀ (p_W - t_WO)) from two viewpoints, with
      the F2G box, the object axes and the demo entry TCP pose of this sample (its gripper z axis = approach)
Reads the object-frame cache (build_object_frame_cache.py) and the frame-0 RGB-D; no models are run.

  python scripts/visualization/plot_f2g_object_frame.py \\
      --cache data/entry_train/robotwin_place_mug_cardbox_s2gt_objf --sample place_mug_cardbox/episode_0000000_S1_right.npz \\
      --out runs/figures/f2g_object_frame/ep00_S1_right.png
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="data/entry_train/robotwin_place_mug_cardbox_s2gt_objf")
    ap.add_argument("--sample", default="place_mug_cardbox/episode_0000000_S1_right.npz", help="file in the cache index")
    ap.add_argument("--out", default="runs/figures/f2g_object_frame/ep00_S1_right.png")
    a = ap.parse_args()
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
        ax.plot(*cuv[[p, q]].T, c="orange", lw=1.8, label="F2G 3D box" if i == 0 else None)
    o = project(v.K, t)[0]
    for k in range(3):
        tip = project(v.K, t + R[:, k] * size.max() * 0.6)[0]
        ax.plot([o[0], tip[0]], [o[1], tip[1]], c=AXIS_COLORS[k], lw=2.5, label=f"object {'xyz'[k]}")
    pad = 1.2 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.set_xlim(max(cx - pad, 0), min(cx + pad, v.rgb.shape[1]))
    ax.set_ylim(min(cy + pad, v.rgb.shape[0]), max(cy - pad, 0))
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title(f"(a) {cam} camera, frame 0: F2G-Pose estimate\nsize {np.round(size, 3).tolist()} m", fontsize=9)
    ax.axis("off")

    # (b, c) object-frame cloud
    P, C = z["obj_points"][:, :3], np.clip(z["obj_points"][:, 3:6], 0, 1)
    if C.max() > 1.0 or z["obj_points"][:, 3:6].max() > 1.0:
        C = np.clip(z["obj_points"][:, 3:6] / 255.0, 0, 1)
    corners_O = box_corners(np.eye(3), np.zeros(3), size)
    p_E, R_E = z["tgt_pos_C"].astype(float), z["tgt_rot"].astype(float)
    L = size.max() * 0.6
    for j, (elev, azim) in enumerate(((20, -60), (89, -90))):
        ax = fig.add_subplot(1, 3, 2 + j, projection="3d")
        ax.scatter(*P.T, c=C, s=1.5, depthshade=False)
        for p, q in EDGES:
            ax.plot(*corners_O[[p, q]].T, c="orange", lw=1.2)
        for k in range(3):
            ax.plot([0, L * (k == 0)], [0, L * (k == 1)], [0, L * (k == 2)], c=AXIS_COLORS[k], lw=2.5)
        for k in range(3):                                      # entry TCP frame (shorter axes)
            ax.plot(*np.stack([p_E, p_E + R_E[:, k] * L * 0.5]).T, c=AXIS_COLORS[k], lw=1.5, ls="--")
        ax.scatter(*p_E, c="k", s=25, marker="x")
        ax.text(*p_E, "  entry TCP (demo)", fontsize=7)
        pts = np.vstack([P, corners_O, p_E[None]])
        mid, r = (pts.max(0) + pts.min(0)) / 2, (pts.max(0) - pts.min(0)).max() / 2
        ax.set_xlim(mid[0] - r, mid[0] + r), ax.set_ylim(mid[1] - r, mid[1] + r), ax.set_zlim(mid[2] - r, mid[2] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim, vertical_axis="y")       # object y = up
        ax.set_xlabel("x_O [m]"), ax.set_ylabel("y_O [m] (up)"), ax.set_zlabel("z_O [m]")
        ax.tick_params(labelsize=6)
        if j == 1:                                              # top view: the up axis points at the viewer
            ax.set_yticklabels([]), ax.set_ylabel("")
        ax.set_title(f"({'bc'[j]}) merged cloud in the F2G object frame ({len(P)} pts)\n"
                     f"{'view from the side' if j == 0 else 'top view (looking down -y_O)'}; solid: object axes + F2G box, dashed: entry TCP", fontsize=9)
    fig.suptitle(f"{e['task']} {e['episode']} {e['skill_id']} {e['skill']} ({e['arm']} arm), object {e['object']!r}; "
                 f"|t_WO - cloud centroid| = {np.linalg.norm(z['T_WO'][:3, 3] - z['centroid']):.3f} m", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=140)
    print(a.out)


if __name__ == "__main__":
    main()

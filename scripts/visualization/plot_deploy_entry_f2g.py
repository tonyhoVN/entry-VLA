#!/usr/bin/env python3
"""Figure for one deployed trial (no demo): the F2G-Pose estimate of the entry object on the frame-0 head image, the
merged object cloud in the F2G object frame, and each method's deployed entry predictions.

Inputs are the files a stage-5 trial already wrote: the frame-0 RGB-D (`seed_*_frame0_rgbd.npz`) and each method's
entry prediction JSON (`entry_predictions/*.json`, from predict_robotwin_entry.py). Nothing is re-detected: the
stored per-camera boxes are re-segmented with SAM 2.1 (the same segmenter, deterministic) to rebuild the cloud the
model saw (rejected cameras left out, views merged, not filtered), and F2G-Pose is run once on the head view for its
box and completed shape. The F2G object pose of the first prediction that has one (Method 2) is the figure's object
frame; the re-run pose is checked against it. Predictions are the saved candidates (medoid = rank 0, the deployed
entry; the other ranked candidates as dots), not re-sampled.

Panels
  (a) head RGB, F2G only: detection box, F2G 3D box, object axes (x red, y green = object up, z blue), completed shape
  (b, c) merged cloud in the F2G object frame, side and top views, with the entry predictions
  (d) world frame seen along world x (the lean of a tilted mug is in the y-z plane), with the predictions
--scene-info (e.g. the tilt check JSON of a tilted-mug scene) adds the mug axis from the scene construction, drawn
as an oracle reference: diagnostics only, never a model input.

  python scripts/visualization/plot_deploy_entry_f2g.py \\
      --frame0 runs/deploy/mug_cardbox/round7_tilt45_rim2robot/m2_rim2robot/seed_103_t0_frame0_rgbd.npz \\
      --pred "Method 1=runs/deploy/mug_cardbox/round7_tilt45_rim2robot/m1_rim2robot/entry_predictions/seed_103_t0_frame0_rgbd_S1_left.json" \\
      --pred "Method 2=runs/deploy/mug_cardbox/round7_tilt45_rim2robot/m2_rim2robot/entry_predictions/seed_103_t0_frame0_rgbd_S1_left.json" \\
      --scene-info runs/robotwin_diag/tilt45_rim2robot/s103/tilt_check.json \\
      --out runs/figures/f2g_object_frame/tilt45_rim2robot_s103_t0_S1_left.png
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, HERE)
from plot_f2g_object_frame import AXIS_COLORS, EDGES, PRED_COLORS, box_corners, project  # noqa: E402

AXIS_C = "lime"                                         # oracle mug axis
DESCRIPTIONS = {"centroid": "position relative to the object-cloud centroid, rotation in world axes",
                "f2g_object": "pose (position + rotation) relative to the F2G-estimated object pose"}


def load_pred(spec):
    name, path = spec.split("=", 1)
    d = json.load(open(path))
    from scipy.spatial.transform import Rotation
    c = d["candidates"]                                   # ranked, [0] = medoid = the deployed entry
    P = np.array([x["pos_world"] for x in c], float)
    R = Rotation.from_quat([x["quat_xyzw"] for x in c]).as_matrix()     # quaternion order xyzw (JSON field)
    trial = os.path.join(os.path.dirname(os.path.dirname(path)),
                         os.path.basename(path).split("_frame0_rgbd")[0] + ".json")
    ok = json.load(open(trial))["task_success_predicate"]["value"] if os.path.exists(trial) else None
    return {"name": name, "d": d, "P": P, "R": R, "ok": ok}


def mug_axis(info):
    """Oracle mug axis (bottom -> rim) from the tilted-scene construction record."""
    a = np.radians(info["tilt_deg_after_settle"])
    u = np.cos(a) * np.array([0.0, 0.0, 1.0]) + np.sin(a) * np.asarray(info["lean_dir_world"], float)
    return np.asarray(info["bottom_world_m"], float), u / np.linalg.norm(u)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame0", required=True, help="trial frame-0 RGB-D (seed_*_frame0_rgbd.npz)")
    ap.add_argument("--pred", action="append", required=True, help="NAME=entry prediction JSON, repeatable (max 4)")
    ap.add_argument("--scene-info", default=None, help="optional tilt_check.json: oracle mug axis (diagnostics only)")
    ap.add_argument("--camera", default="head")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:1")
    a = ap.parse_args()
    if len(a.pred) > len(PRED_COLORS):
        raise SystemExit(f"at most {len(PRED_COLORS)} --pred")
    preds = [load_pred(s) for s in a.pred]
    ref = next((p for p in preds if p["d"].get("geo") and p["d"]["geo"].get("T_WO")), None)
    if ref is None:
        raise SystemExit("no prediction with an F2G object pose (pose_frame f2g_object): nothing defines the frame")
    for p in preds[1:]:
        if p["d"]["detections"][a.camera]["bbox_xyxy"] != preds[0]["d"]["detections"][a.camera]["bbox_xyxy"]:
            print(f"warning: {p['name']} saw a different {a.camera} detection box than {preds[0]['name']}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from entry_vla.data.entry_diffusion_data import voxel_grid
    from entry_vla.data.object_frame import T_WO_from_camera, pose_to_object
    from entry_vla.data.robotwin_entry import load_frame0
    from entry_vla.geometry.camera import backproject_to_world
    from entry_vla.models.f2g_embed import embedder_from_index
    from entry_vla.perception.segmentation import make_segmenter

    views = load_frame0(a.frame0)
    v = views[a.camera]
    ck = torch.load(ref["d"]["ckpt"], map_location="cpu", weights_only=False)
    index = json.load(open(os.path.join(ck["args"]["cache"], "index.json")))
    det_cfg, geo = index["detector"], index["geo"]
    segmenter = make_segmenter(det_cfg["segmenter"], a.device)
    dets = ref["d"]["detections"]
    pts, cols, masks = [], [], {}
    for cam, d in dets.items():                           # rebuild the merged cloud from the stored boxes
        if not isinstance(d, dict) or "bbox_xyxy" not in d or d.get("rejected") or cam not in det_cfg["cloud_cams"]:
            continue
        w = views[cam]
        m = np.asarray(segmenter.segment(w.rgb, np.asarray(d["bbox_xyxy"])), bool) & w.valid
        masks[cam] = m
        pts.append(backproject_to_world(w.depth_m, w.K, w.T_WC, m))
        cols.append(w.rgb[m].astype(np.float32) / 255.0)
    PW, CW = voxel_grid(np.concatenate(pts), np.concatenate(cols), det_cfg["voxel_m"])
    cloud_check = {"cams": sorted(masks), "n_points": len(PW), "n_points_saved": ref["d"]["n_object_points"],
                   "centroid_diff_m": round(float(np.linalg.norm(PW.mean(0) - ref["d"]["centroid_world"])), 4)}
    gmask = masks.get(geo["camera"])
    if gmask is None:
        gmask = np.asarray(segmenter.segment(v.rgb, np.asarray(dets[geo["camera"]]["bbox_xyxy"])), bool) & v.valid
    f2g = embedder_from_index(geo, a.device).embed(v.rgb, np.where(v.valid, v.depth_m, 0.0), v.K, gmask)
    T_WO = np.array(ref["d"]["geo"]["T_WO"], float)        # the frame Method 2 used at deployment
    T_re = T_WO_from_camera(views[geo["camera"]].T_WC, f2g["R_cam_obj"], f2g["t_cam_obj_m"])
    rot_diff = np.degrees(np.arccos(np.clip((np.trace(T_re[:3, :3].T @ T_WO[:3, :3]) - 1) / 2, -1, 1)))
    cloud_check.update(f2g_rerun_vs_saved={"pos_m": round(float(np.linalg.norm(T_re[:3, 3] - T_WO[:3, 3])), 4),
                                           "rot_deg": round(float(rot_diff), 2)})
    print(json.dumps(cloud_check))
    size = np.asarray(ref["d"]["geo"]["f2g_size_m"], float)
    T_CW = np.linalg.inv(v.T_WC)
    R_c, t_c = (T_CW @ T_WO)[:3, :3], (T_CW @ T_WO)[:3, 3]

    scene = json.load(open(a.scene_info)) if a.scene_info else None
    axis = mug_axis(scene) if scene and "lean_dir_world" in scene else None
    rows, notes = [], []
    for c, p in zip(PRED_COLORS, preds):
        appr = p["R"][0][:, 0]                            # RoboTwin TCP: hand x = approach
        s = (f"{p['name']} (deployed medoid)" + (f", task {'success' if p['ok'] else 'failure'}" if p["ok"] is not None
                                                  else "") + f": tilt from straight down "
             f"{np.degrees(np.arccos(np.clip(-appr[2], -1, 1))):.0f} deg")
        if axis is not None:
            s += f", {np.degrees(np.arccos(np.clip(appr @ -axis[1], -1, 1))):.0f} deg off the mug axis"
        rows.append((s, c, p))
        notes.append(f"{p['name']}: diffusion; {DESCRIPTIONS[p['d']['pose_frame']]}; {p['d']['point_encoder']} "
                     f"shape encoder; checkpoint {os.path.relpath(p['d']['ckpt'], os.path.expanduser('~/ws_tony/entry-VLA'))}")
        print(s)

    fig = plt.figure(figsize=(15, 13))
    # (a) image, F2G only
    ax = fig.add_subplot(2, 2, 1)
    ax.imshow(v.rgb)
    suv = project(v.K, f2g["shape_cam_m"])
    ax.scatter(suv[:, 0], suv[:, 1], s=0.6, c="yellow", alpha=0.5, label="F2G completed shape")
    x0, y0, x1, y1 = dets[a.camera]["bbox_xyxy"]
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=1.5, ls="--",
                               label="detection box (Qwen3-VL)"))
    cuv = project(v.K, box_corners(R_c, t_c, size))
    for i, (p, q) in enumerate(EDGES):
        ax.plot(*cuv[[p, q]].T, c="orange", lw=1.8, label="F2G 3D box" if i == 0 else None)
    o = project(v.K, t_c)[0]
    for k in range(3):
        tip = project(v.K, t_c + R_c[:, k] * size.max() * 0.6)[0]
        ax.plot([o[0], tip[0]], [o[1], tip[1]], c=AXIS_COLORS[k], lw=2.5, label=f"object {'xyz'[k]}")
    if axis is not None:
        b, u = (T_CW[:3, :3] @ x + T_CW[:3, 3] for x in (axis[0], axis[0] + axis[1] * 0.12))
        buv, uuv = project(v.K, b)[0], project(v.K, u)[0]
        ax.annotate("", uuv, buv, arrowprops=dict(arrowstyle="-|>", color=AXIS_C, lw=3, mutation_scale=18))
        ax.plot([], [], c=AXIS_C, lw=3, label="mug axis, bottom -> rim (oracle)")
    pad = 1.2 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.set_xlim(max(cx - pad, 0), min(cx + pad, v.rgb.shape[1]))
    ax.set_ylim(min(cy + pad, v.rgb.shape[0]), max(cy - pad, 0))
    ax.legend(fontsize=8, loc="lower left")
    up_w = T_WO[:3, 1]
    ax.set_title(f"(a) {a.camera} camera, frame 0: F2G-Pose estimate\nF2G size {np.round(size, 3).tolist()} m; "
                 f"object up (y) {np.degrees(np.arccos(np.clip(up_w[2], -1, 1))):.0f} deg from world z"
                 + (f", true mug axis {np.degrees(np.arccos(axis[1][2])):.0f} deg" if axis is not None else ""),
                 fontsize=9)
    ax.axis("off")

    # (b, c) object frame; (d) world frame
    PO = pose_to_object(T_WO, PW, np.eye(3))[0]
    corners_O = box_corners(np.eye(3), np.zeros(3), size)
    L = size.max() * 0.6
    for j, (elev, azim) in enumerate(((20, -60), (89, -90), (0, 0))):
        world = j == 2
        ax = fig.add_subplot(2, 2, 2 + j, projection="3d")
        P = PW if world else PO
        ax.scatter(*P.T, c=np.clip(CW, 0, 1), s=1.5, depthshade=False)
        box = box_corners(T_WO[:3, :3], T_WO[:3, 3], size) if world else corners_O
        for p, q in EDGES:
            ax.plot(*box[[p, q]].T, c="orange", lw=1.2)
        org, Rf = (T_WO[:3, 3], T_WO[:3, :3]) if world else (np.zeros(3), np.eye(3))
        for k in range(3):
            ax.plot(*np.stack([org, org + Rf[:, k] * L]).T, c=AXIS_COLORS[k], lw=2.5)
        extra = [box]
        if axis is not None:
            b, u = (axis[0], axis[0] + axis[1] * 0.12) if world else pose_to_object(
                T_WO, np.stack([axis[0], axis[0] + axis[1] * 0.12]), np.eye(3))[0]
            ax.plot(*np.stack([b, u]).T, c=AXIS_C, lw=3.5, zorder=10, label="mug axis, bottom -> rim (oracle)" if j == 0 else None)
            extra.append(np.stack([b, u]))
        for s, c, p in rows:
            Pp, Rp = (p["P"], p["R"]) if world else pose_to_object(T_WO, p["P"], p["R"])
            ax.scatter(*Pp[1:].T, c=c, s=8, alpha=0.5, depthshade=False)
            ax.scatter(*Pp[0], c=c, s=40, marker="x", depthshade=False, label=s if j == 0 else None)
            for k in range(3):
                ax.plot(*np.stack([Pp[0], Pp[0] + Rp[0][:, k] * L * 0.6]).T, c=AXIS_COLORS[k], lw=2, ls="--")
            extra.append(Pp)
        allp = np.vstack([P] + extra)
        mid, r = (allp.max(0) + allp.min(0)) / 2, (allp.max(0) - allp.min(0)).max() / 2
        ax.set_xlim(mid[0] - r, mid[0] + r), ax.set_ylim(mid[1] - r, mid[1] + r), ax.set_zlim(mid[2] - r, mid[2] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.tick_params(labelsize=6)
        if world:
            ax.view_init(elev=elev, azim=azim)                  # looking along -x: y right, z up
            ax.set_xlabel(""), ax.set_xticklabels([]), ax.set_ylabel("y_W [m]"), ax.set_zlabel("z_W [m] (up)")
            ax.set_title("(d) world frame, viewed along world x\nrobot side = -y; TCP axes R / G / B dashed",
                         fontsize=9)
        else:
            ax.view_init(elev=elev, azim=azim, vertical_axis="y")
            ax.set_xlabel("x_O [m]"), ax.set_ylabel("y_O [m] (up)"), ax.set_zlabel("z_O [m]")
            if j == 1:
                ax.set_yticklabels([]), ax.set_ylabel("")
            ax.set_title(f"({'bc'[j]}) merged cloud in the F2G object frame, {'side' if j == 0 else 'top'} view\n"
                         "TCP axes x (approach) / y / z = R / G / B; predictions dashed", fontsize=9)
        if j == 0:
            ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    d0 = preds[0]["d"]
    fig.suptitle(f"{os.path.basename(a.frame0).split('_frame0')[0]}: {d0['skill']} ({d0['arm']} arm), object "
                 f"{d0['object']!r}, instruction {d0['instruction']!r}\nno demo for this scene (held-out deployment); "
                 f"medoid x, other ranked candidates dots", fontsize=11)
    fig.text(0.01, 0.01, "\n".join(notes + ["mug axis: from the scene construction (oracle), diagnostics only, "
                                            "not a model input"] if axis is not None else notes), fontsize=9,
             va="bottom", ha="left")
    fig.tight_layout(rect=(0, 0.02 * (len(notes) + 1), 1, 0.97))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=140)
    print(a.out)


if __name__ == "__main__":
    main()

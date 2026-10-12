#!/usr/bin/env python3
"""Draw the recorded wrist-camera frames (and TCP frames) of a DualRLBench episode into an exo camera image.

Per wrist camera: OpenCV axes x (red, image right), y (green, image down), z (blue, optical axis), the image
frustum (near rectangle, top edge thicker) and its optical centre; per arm, the URDF TCP axes (thin).
Poses come from the episode's recorded ``misc`` (what RLBench rendered), normalised to OpenCV with
``normalize_negative_focal``; the TCP is the RLBench tip mapped through ``duo_layout.json``.

  python scripts/visualization/dual_rlbench_camera_frames.py \
      --episode data/raw/dual_rlbench_v2/right_close_microwave/all_variations/episodes/episode0 \
      --out runs/dual_rlbench/wrist_camera_frames.png --frames 0 25 40 --view front
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from entry_vla.data.peract2_raw import demo_observations, load_pickle  # noqa: E402
from entry_vla.geometry.camera import normalize_negative_focal  # noqa: E402
from entry_vla.geometry.transforms import apply_T, invert_T, pose_to_T  # noqa: E402

AXIS_COLORS = [(230, 40, 40), (40, 200, 40), (40, 90, 255)]   # x, y, z (RGB)


def camera(misc, name):
    return normalize_negative_focal(np.asarray(misc[f"{name}_camera_intrinsics"], dtype=np.float64),
                                    np.asarray(misc[f"{name}_camera_extrinsics"], dtype=np.float64))


def project(K, T_WC, P_W):
    Pc = apply_T(invert_T(T_WC), np.atleast_2d(P_W))
    uv = (K @ Pc.T).T
    return uv[:, :2] / uv[:, 2:3], Pc[:, 2]


def main():
    import cv2
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=[0])
    ap.add_argument("--view", default="front", help="exo camera to draw into")
    ap.add_argument("--arms", nargs="+", default=["right", "left"])
    ap.add_argument("--axis-len", type=float, default=0.08, help="camera axis length (m)")
    ap.add_argument("--frustum-depth", type=float, default=0.06, help="frustum near-rectangle depth (m)")
    ap.add_argument("--scale", type=int, default=3, help="upscale of the exo image before drawing")
    a = ap.parse_args()

    obs = demo_observations(load_pickle(os.path.join(a.episode, "low_dim_obs.pkl")))
    rep = json.load(open(os.path.join(a.episode, "duo_layout.json")))["layout_report"]
    panels = []
    for f in a.frames:
        o = obs[f]
        K, T_WV = camera(o.misc, a.view)
        im = np.asarray(Image.open(os.path.join(a.episode, f"{a.view}_rgb", f"rgb_{f:04d}.png")).convert("RGB"))
        s = a.scale
        im = np.ascontiguousarray(cv2.resize(im, (im.shape[1] * s, im.shape[0] * s), interpolation=cv2.INTER_CUBIC))
        Ks = np.diag([s, s, 1.0]) @ K
        pt = lambda p: tuple(int(round(v)) for v in p)  # noqa: E731
        for arm in a.arms:
            # URDF TCP (thin axes) from the recorded RLBench tip
            g = getattr(o, arm).gripper_pose
            T_ft = np.asarray(rep["arms"][arm]["T_flange_rlbench_tip"])
            T_W_tcp = pose_to_T(g[:3], g[3:7], "xyzw") @ invert_T(T_ft) @ np.asarray(rep["layout"]["T_flange_tcp"][arm])
            P = np.vstack([T_W_tcp[:3, 3], T_W_tcp[:3, 3] + 0.05 * T_W_tcp[:3, :3].T])
            uv, z = project(Ks, T_WV, P)
            if (z > 0).all():
                for k in range(3):
                    cv2.line(im, pt(uv[0]), pt(uv[k + 1]), AXIS_COLORS[k], 1, cv2.LINE_AA)
            # wrist camera: axes, frustum, centre
            Kc, T_WC = camera(o.misc, f"wrist_{arm}")
            W, H = 2 * Kc[0, 2], 2 * Kc[1, 2]
            c, R = T_WC[:3, 3], T_WC[:3, :3]
            d = a.frustum_depth
            corners = [c + R @ (np.array([(u - Kc[0, 2]) / Kc[0, 0], (v - Kc[1, 2]) / Kc[1, 1], 1.0]) * d)
                       for u, v in ((0, 0), (W, 0), (W, H), (0, H))]   # top-left, top-right, bottom-right, bottom-left
            P = np.vstack([c, c + a.axis_len * R.T] + corners)
            uv, z = project(Ks, T_WV, P)
            if not (z > 0).all():
                continue
            q = [pt(p) for p in uv]
            for k in range(4):
                cv2.line(im, q[0], q[4 + k], (255, 200, 0), 1, cv2.LINE_AA)
                cv2.line(im, q[4 + k], q[4 + (k + 1) % 4], (255, 200, 0), 3 if k == 0 else 1, cv2.LINE_AA)
            for k in range(3):
                cv2.arrowedLine(im, q[0], q[k + 1], AXIS_COLORS[k], 2, cv2.LINE_AA, tipLength=0.15)
            cv2.circle(im, q[0], 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(im, f"cam_{arm}", (q[0][0] + 6, q[0][1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, f"cam_{arm}", (q[0][0] + 6, q[0][1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(im, f"{a.view} frame {f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        # matching wrist image (right arm first), same height
        wr = np.asarray(Image.open(os.path.join(a.episode, f"wrist_{a.arms[0]}_rgb", f"rgb_{f:04d}.png")).convert("RGB"))
        wr = cv2.resize(wr, (round(wr.shape[1] * im.shape[0] / wr.shape[0]), im.shape[0]), interpolation=cv2.INTER_AREA)
        wr = np.ascontiguousarray(wr)
        cv2.putText(wr, f"wrist_{a.arms[0]} frame {f} (x right, y down)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(np.concatenate([im, wr], 1))
    legend = np.full((28, panels[0].shape[1], 3), 255, np.uint8)
    cv2.putText(legend, "camera axes: x red (image right), y green (image down), z blue (optical axis); "
                        "yellow = frustum, thick edge = image top; thin axes = URDF TCP",
                (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    Image.fromarray(np.concatenate([legend] + panels, 0)).save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()

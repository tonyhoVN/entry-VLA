#!/usr/bin/env python3
"""Demo video of one DualRLBench episode: 2x2 camera grid with instruction, frame/time and arm TCP readouts.

Reads the episode dir written by ``scripts/data_gen/dual_rlbench_generate.py``; needs ffmpeg + cv2
(``entryvla`` env). Time axis assumes RLBench's 0.05 s per recorded frame.

  python scripts/visualization/dual_rlbench_video.py \
      --episode data/raw/dual_rlbench/right_close_microwave/all_variations/episodes/episode0 \
      --out runs/dual_rlbench/right_close_microwave_ep0.mp4
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from entry_vla.data.peract2_raw import load_pickle  # noqa: E402

RLBENCH_DT = 0.05
CAMERAS = ["front", "overhead", "over_shoulder_right", "wrist_right"]


def write_video(path, frames, fps):
    h, w = frames[0].shape[:2]
    cmd = [shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def text(img, s, org, scale=0.55, color=(255, 255, 255)):
    import cv2
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    import cv2
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=10, help="playback rate (recording is 20 Hz)")
    ap.add_argument("--tile", type=int, default=384, help="per-camera tile size (px)")
    ap.add_argument("--cameras", nargs=4, default=CAMERAS)
    a = ap.parse_args()

    demo = load_pickle(os.path.join(a.episode, "low_dim_obs.pkl"))
    obs = demo._observations if hasattr(demo, "_observations") else list(demo)
    descr = load_pickle(os.path.join(a.episode, "variation_descriptions.pkl"))
    meta_path = os.path.join(a.episode, "duo_layout.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    ok = meta.get("episode", {}).get("success")
    n, T = len(obs), a.tile
    banner_h = 84
    frames = []
    for i in range(n):
        tiles = []
        for cam in a.cameras:
            im = np.asarray(Image.open(os.path.join(a.episode, f"{cam}_rgb", f"rgb_{i:04d}.png")).convert("RGB"))
            h, w = im.shape[:2]       # fit inside T x T, aspect kept, black letterbox
            r = T / max(h, w)
            im = cv2.resize(im, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
            box = np.zeros((T, T, 3), np.uint8)
            y0, x0 = (T - im.shape[0]) // 2, (T - im.shape[1]) // 2
            box[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
            im = box
            text(im, cam, (8, T - 10))
            tiles.append(im)
        grid = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
        banner = np.zeros((banner_h, grid.shape[1], 3), np.uint8)
        text(banner, f'DualRLBench (FR3 duo)  |  "{descr[0] if descr else "?"}"  |  acting arm: right',
             (10, 24), 0.6)
        pr, pl = obs[i].right.gripper_pose[:3], obs[i].left.gripper_pose[:3]
        text(banner, f"frame {i:03d}/{n - 1}   t = {i * RLBENCH_DT:4.2f} s", (10, 50), 0.5)
        text(banner, f"TCP (world, m)  right [{pr[0]:+.3f} {pr[1]:+.3f} {pr[2]:+.3f}]   "
                     f"left [{pl[0]:+.3f} {pl[1]:+.3f} {pl[2]:+.3f}]", (10, 74), 0.45)
        if i == n - 1 and ok is not None:
            text(banner, "SUCCESS" if ok else "FAILED", (grid.shape[1] - 120, 50), 0.6,
                 (80, 255, 80) if ok else (255, 80, 80))
        frames.append(np.concatenate([banner, grid], 0))
    frames += [frames[-1]] * a.fps   # hold the final state for 1 s
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_video(a.out, frames, a.fps)
    print(json.dumps({"video": a.out, "frames": n, "fps": a.fps, "cameras": a.cameras, "success": ok}))


if __name__ == "__main__":
    main()

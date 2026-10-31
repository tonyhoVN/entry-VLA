#!/usr/bin/env python3
"""Videos of the pi0.5 skill training segments exactly as stored in the LeRobot export
(scripts/pi05/export_pi05_skill_lerobot.py): head RGB | skill-arm wrist RGB side by side, a banner with
task / episode / skill / arm / Stage-3 label / coordination, the prompt the VLA was trained on, the
segment frame (and source demo frame), and the state's gripper closedness and the action's gripper command.

Writes one mp4 per segment and one per demo episode (all its segments in skill order, 1 s title card
between them). Reads only the dataset and its *_segments.json index; the dataset is not modified.

  python scripts/visualization/pi05_skill_dataset_video.py \
      --dataset data/pi05/local/robotwin_skill_wristhead_train --task place_dual_shoes --episodes 0 1 2 \
      --out runs/visualization/pi05_skill_dataset/place_dual_shoes
"""

import argparse
import io
import json
import os
import shutil
import subprocess

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

BANNER_H = 72


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def decode(cell):
    return np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))


def segment_frames(dataset, seg, cameras, scale):
    ep = seg["lerobot_episode"]
    t = pq.read_table(os.path.join(dataset, "data", f"chunk-{ep // 1000:03d}", f"episode_{ep:06d}.parquet")).to_pylist()
    f_big, f_small = font(16), font(14)
    title = (f"{seg['task']}  {seg['episode']}  {seg['skill_id']} {seg['skill']}  arm={seg['arm']}  "
             f"label={seg['label']}  coord={seg['coordination']}  lerobot_ep={ep}")
    out = []
    for k, row in enumerate(t):
        tiles = [decode(row[c]) for c in cameras]
        body = np.concatenate(tiles, axis=1)
        if scale != 1:
            body = np.asarray(Image.fromarray(body).resize((body.shape[1] * scale, body.shape[0] * scale), Image.NEAREST))
        img = Image.new("RGB", (body.shape[1], body.shape[0] + BANNER_H), (20, 20, 20))
        img.paste(Image.fromarray(body), (0, BANNER_H))
        d = ImageDraw.Draw(img)
        d.text((8, 4), title, fill=(255, 220, 120), font=f_small)
        d.text((8, 24), f'prompt: "{seg["prompt"]}"', fill=(255, 255, 255), font=f_big)
        d.text((8, 48), f"frame {k + 1}/{len(t)}  (demo frame {seg['start_frame'] + k})  "
               f"state gripper closedness={row['state'][9]:.2f}  action gripper cmd={row['actions'][9]:.0f} (1=close)",
               fill=(180, 200, 255), font=f_small)
        w = body.shape[1] // len(cameras)
        for i, c in enumerate(cameras):
            d.text((i * w + 6, BANNER_H + 4), c, fill=(255, 255, 0), font=f_big)
        out.append(np.asarray(img))
    return out


def card(shape, lines):
    img = Image.new("RGB", (shape[1], shape[0]), (0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, s in enumerate(lines):
        d.text((20, shape[0] // 2 - 30 + 26 * i), s, fill=(255, 255, 255), font=font(18))
    return np.asarray(img)


def write_video(path, frames, fps, ffmpeg):
    h0, w0 = frames[0].shape[:2]
    if h0 % 2 or w0 % 2:   # libx264 + yuv420p needs even dimensions
        frames = [np.pad(f, ((0, h0 % 2), (0, w0 % 2), (0, 0))) for f in frames]
    h, w = frames[0].shape[:2]
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="LeRobot dataset dir; its index is <dataset>_segments.json")
    ap.add_argument("--task", required=True)
    ap.add_argument("--episodes", type=int, nargs="+", required=True, help="demo episode indices")
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--fps", type=int, default=17, help="playback rate (dataset fps label is 17, steps are 0.06 s)")
    ap.add_argument("--scale", type=int, default=2, help="upscale per tile (stored 240 x 320)")
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    ap.add_argument("--dry-run", action="store_true", help="list the matching segments only")
    a = ap.parse_args()

    index = json.load(open(a.dataset.rstrip("/") + "_segments.json"))
    cameras = index.get("cameras") or ["head", "wrist"]
    cameras = sorted(cameras, key=lambda c: c != "head")   # head left, wrist right
    segs = [s for s in index["segments"] if s["task"] == a.task and s["episode_index"] in a.episodes]
    segs.sort(key=lambda s: (s["episode_index"], s["skill_id"], s["run"]))
    for e in a.episodes:
        if not any(s["episode_index"] == e for s in segs):
            print(f"episode {e}: no segments in {a.dataset} (other split, or no skill passed the export filters)")
    for s in segs:
        print(f"ep{s['episode_index']} {s['skill_id']} {s['skill']:8s} {s['arm']:5s} {s['label']:13s} "
              f"frames {s['start_frame']}-{s['end_frame']} -> lerobot {s['lerobot_episode']}: {s['prompt']}")
    if a.dry_run or not segs:
        return

    os.makedirs(a.out, exist_ok=True)
    for e in sorted({s["episode_index"] for s in segs}):
        ep_frames = []
        for s in [s for s in segs if s["episode_index"] == e]:
            fr = segment_frames(a.dataset, s, cameras, a.scale)
            name = f"ep{e:02d}_{s['skill_id']}_r{s['run']}_{s['arm']}_{s['skill']}.mp4"
            write_video(os.path.join(a.out, name), fr, a.fps, a.ffmpeg)
            print(f"{os.path.join(a.out, name)}: {len(fr)} frames")
            ep_frames += [card(fr[0].shape, [f"{a.task}  episode {e}  {s['skill_id']}  ({s['arm']} arm, {s['label']})",
                                             s["prompt"]])] * a.fps + fr
        path = os.path.join(a.out, f"ep{e:02d}_all_skills.mp4")
        write_video(path, ep_frames, a.fps, a.ffmpeg)
        print(f"{path}: {len(ep_frames)} frames")


if __name__ == "__main__":
    main()

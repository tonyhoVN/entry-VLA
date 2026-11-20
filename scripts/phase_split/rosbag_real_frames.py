#!/usr/bin/env python3
"""Training images of one real teleop rosbag, on the frames of its processed episode (rosbag_real_episode.py).

The episode / signal cache keep no camera images (the views/*.mp4 are resized and arm-tinted, for viewing only), so
this re-reads the bag (system python + ROS 2 Humble: rosbag2_py) and writes <episode>/frames.npz:
  jpeg/<cam>, jpeg_off/<cam>   untinted full-resolution RGB of every episode frame as JPEG (one uint8 buffer + N+1
                               offsets; no pickle), cam in ego | wrist_left | wrist_right; ego = the time base, wrist
                               frames = nearest message in time (as the episode's resampling)
  depth0/<arm>                 frame-0 wrist depth (float32 m, aligned to that wrist's colour image; 0 = invalid)
  depth0/ego                   frame-0 EGO depth, only when the bag has topics.ego_depth (older bags: absent)
  t_bag_ns                     the episode's frame times (copied, for checking)
Read by scripts/phase_split/real_to_robotwin_layout.py.

  source /opt/ros/humble/setup.bash && python3 scripts/phase_split/rosbag_real_frames.py \\
      --bag data/raw/real_dual_arm/place_mug_cardbox/<bag> --episode data/entry_process/real_dual_arm/place_mug_cardbox/<bag>
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from entry_vla.data import rosbag_real as rr  # noqa: E402
from entry_vla.utils.config import load_config  # noqa: E402

DEFAULT_CONFIG = os.path.join(HERE, "..", "..", "configs", "real_dual_arm.yaml")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", required=True)
    ap.add_argument("--episode", required=True, help="processed episode folder (episode.npz from rosbag_real_episode.py)")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--dry-run", action="store_true", help="list topics and frame count; no bag read")
    a = ap.parse_args()
    if not 50 <= a.jpeg_quality <= 100:
        ap.error("--jpeg-quality must be in [50, 100]")
    cfg = load_config(a.config, [])
    tp = cfg["topics"]
    ep = np.load(os.path.join(a.episode, "episode.npz"))
    t_ep = ep["t_bag_ns"].astype(np.int64)      # episode frame times (bag receive time, ns)
    rgb_topics = {"ego": tp["ego_rgb"], **{f"wrist_{arm}": tp["wrist_rgb"][arm] for arm in rr.ARMS}}
    depth_topics = {arm: tp["wrist_depth"][arm] for arm in rr.ARMS}
    if tp.get("ego_depth"):
        depth_topics["ego"] = tp["ego_depth"]       # frame-0 EGO depth, when the bag recorded it (key depth0/ego)
    if a.dry_run:
        print(json.dumps({"bag": a.bag, "frames": len(t_ep), "rgb": rgb_topics, "depth": depth_topics}, indent=1))
        return
    import cv2

    # 1) read only the image topics
    bag, _ = rr.read_bag(a.bag, list(rgb_topics.values()) + list(depth_topics.values()))
    out = {"t_bag_ns": t_ep}
    for cam, topic in rgb_topics.items():
        msgs = bag.get(topic, [])
        if not msgs:
            raise SystemExit(f"{a.bag}: no messages on {topic} ({cam}); every training camera must be present")
        ts = np.array([t for t, _ in msgs], np.int64)
        # 2) one message per episode frame: nearest in time (the ego time base matches its own messages exactly)
        k = rr.nearest_index(ts, t_ep)
        bufs = []
        for i in k:
            img = rr.image_array(msgs[i][1])                       # RGB uint8
            ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
            if not ok:
                raise SystemExit(f"JPEG encoding failed ({cam}, message {i})")
            bufs.append(enc.ravel())
        out[f"jpeg/{cam}"] = np.concatenate(bufs)
        out[f"jpeg_off/{cam}"] = np.r_[0, np.cumsum([len(b) for b in bufs])].astype(np.int64)
        out[f"dt_ms/{cam}"] = ((ts[k] - t_ep) / 1e6).astype(np.float32)  # time offset of the chosen message
        print(f"{cam}: {len(k)} frames, {out[f'jpeg/{cam}'].nbytes / 1e6:.1f} MB, max |dt| "
              f"{np.abs(out[f'dt_ms/{cam}']).max():.1f} ms", flush=True)
    # 3) frame-0 wrist depth, uint16 mm -> float32 m (32FC1 is already metric); 0 stays invalid
    for arm, topic in depth_topics.items():
        msgs = bag.get(topic, [])
        if not msgs:
            print(f"depth {arm}: unavailable ({topic} not in the bag)")
            continue
        ts = np.array([t for t, _ in msgs], np.int64)
        i = int(rr.nearest_index(ts, t_ep[:1])[0])
        d = rr.image_array(msgs[i][1])
        out[f"depth0/{arm}"] = (d.astype(np.float32) / 1000.0) if d.dtype == np.uint16 else d.astype(np.float32)
        out[f"depth0_dt_ms/{arm}"] = np.float32((ts[i] - t_ep[0]) / 1e6)
        print(f"depth {arm}: {d.shape} {d.dtype}, dt {out[f'depth0_dt_ms/{arm}']:.1f} ms")
    np.savez(os.path.join(a.episode, "frames.npz"), **out)
    print("wrote", os.path.join(a.episode, "frames.npz"))


if __name__ == "__main__":
    main()

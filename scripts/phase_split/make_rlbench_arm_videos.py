#!/usr/bin/env python3
"""Per-arm videos of one bimanual RLBench / DualRLBench episode for Stages 1 and 3 (any env with cv2 + ffmpeg):
arm_<arm>.mp4 = FRONT | that arm's WRIST camera, wrist_<arm>.mp4 = the WRIST camera alone, each with a sidecar .json
holding the camera context (scripts/robotwin/make_multiview_video.arm_context). Frame i = saved demo frame i, written at
1 / dt fps (20 fps for RLBench's 0.05 s step) so video seconds equal the demo's time axis.

Where each arm appears in the FRONT view comes from extract_rlbench_signals.py (TCP projected into the front camera),
stated relative to the other arm.

  python scripts/phase_split/make_rlbench_arm_videos.py \\
      --episode data/raw/dual_rlbench_eval/right_pick_up_cup/all_variations/episodes/episode0 \\
      --signals data/entry_process/rlbench_signals/right_pick_up_cup/episode0 \\
      --out data/entry_process/rlbench_views/right_pick_up_cup/episode0
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path[:0] = [os.path.join(HERE, "..", "..", "src"), os.path.join(HERE, "..", "robotwin")]
from entry_vla.perception.video_segment import _ClipWriter, shutil_which_ffmpeg  # noqa: E402
from make_multiview_video import arm_context  # noqa: E402

ARMS = ("left", "right")


def load(ep, cam, i, h):
    import cv2
    img = cv2.cvtColor(cv2.imread(os.path.join(ep, f"{cam}_rgb", f"rgb_{i:04d}.png")), cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)


def caption(img, text):
    import cv2
    cv2.rectangle(img, (0, 0), (8 * len(text) + 10, 18), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--signals", required=True, help="extract_rlbench_signals.py output dir (frames, dt, sides)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixed-camera", default="front")
    ap.add_argument("--height", type=int, default=256)
    a = ap.parse_args()
    J = json.load(open(os.path.join(a.signals, "signals.json")))
    n, fps = J["frames"], 1.0 / J["dt_s"]
    cols = J.get("front_tcp_column_fraction") or {}
    os.makedirs(a.out, exist_ok=True)
    ff = shutil_which_ffmpeg()
    fixed = a.fixed_camera.upper()
    for arm in ARMS:
        other = "left" if arm == "right" else "right"
        side = None
        if cols.get(arm) is not None and cols.get(other) is not None and abs(cols[arm] - cols[other]) > 0.03:
            side = ("the arm you annotate is to the " + ("left" if cols[arm] < cols[other] else "right")
                    + " of the other arm")
        for kind, wrist_only in (("arm", False), ("wrist", True)):
            path = os.path.join(a.out, f"{kind}_{arm}.mp4")
            w = None
            for i in range(n):
                wr = caption(load(a.episode, f"wrist_{arm}", i, a.height), "WRIST")
                frame = wr if wrist_only else np.concatenate(
                    [caption(load(a.episode, a.fixed_camera, i, a.height), fixed), wr], 1)
                frame = np.ascontiguousarray(frame)
                if w is None:
                    w = _ClipWriter(path, fps, (frame.shape[1], frame.shape[0]), ff, "h264")
                w.write(frame)
            w.close()
            meta = {"video": os.path.abspath(path), "episode": os.path.abspath(a.episode), "frames": n, "fps": fps,
                    "arm": arm, "views": [f"wrist_{arm}"] if wrist_only else [a.fixed_camera, f"wrist_{arm}"],
                    "frame_map": "video frame i == demo frame i", "front_tcp_column_fraction": cols,
                    "camera_context": arm_context(None if wrist_only else side, wrist_only, fixed)}
            with open(os.path.splitext(path)[0] + ".json", "w") as f:
                json.dump(meta, f, indent=1)
    print(json.dumps({"out": a.out, "frames": n, "fps": fps, "context_right": meta["camera_context"]}))


if __name__ == "__main__":
    main()

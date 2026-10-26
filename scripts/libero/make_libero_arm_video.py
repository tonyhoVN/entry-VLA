#!/usr/bin/env python3
"""Stage 1 / 3 video of one LIBERO demonstration (one Panda, recorded as arm 'right'): arm_right.mp4 = AGENTVIEW |
WRIST, from the renders of scripts/libero/replay_libero_states.py, with a sidecar arm_right.json holding the camera
context. Frame i = replayed state i, written at 1 / timestep fps so video seconds equal the demo's time axis.
No arm tint: there is only one arm.

  python scripts/libero/make_libero_arm_video.py --states data/entry_process/libero_states/libero_10/<task>/demo_0 \\
      --out data/entry_process/libero_views/libero_10/<task>/demo_0
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path[:0] = [os.path.join(HERE, "..", "..", "src"), os.path.join(HERE, "..", "phase_split")]
from entry_vla.perception.video_segment import _ClipWriter, shutil_which_ffmpeg  # noqa: E402
from make_rlbench_arm_videos import caption  # noqa: E402

CONTEXT = ("The video shows 2 camera panels side by side: AGENTVIEW (left panel), a fixed camera looking at the robot "
           "workspace, and WRIST (right panel), a camera mounted on the gripper of the robot arm. Each panel has its "
           "name in its top-left corner. The robot has only ONE arm: the arm you annotate. The WRIST camera moves with "
           "it; its fingers are near the bottom of the WRIST panel, and an object held between them is held by the "
           "arm. While the arm holds and moves an object, the object stays still in the WRIST image and the "
           "background moves; after it releases an object and moves away, the object shifts away from the fingers. "
           "No colour overlay is drawn.")


def read_frames(path):
    import imageio
    return [np.asarray(f) for f in imageio.mimread(path, memtest=False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", required=True, help="replay_libero_states.py output dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, default=384)
    a = ap.parse_args()
    import cv2
    J = json.load(open(os.path.join(a.states, "states.json")))
    fps = 1.0 / J["timestep_s"]
    cams = {k: read_frames(os.path.join(a.states, f"{k}.mp4")) for k in ("agentview", "eye_in_hand")}
    n = min(len(v) for v in cams.values())
    if n != J["num_frames"]:
        raise SystemExit(f"{n} rendered frames != {J['num_frames']} replayed states")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "arm_right.mp4")
    rs = lambda im: cv2.resize(im, (round(im.shape[1] * a.height / im.shape[0]), a.height),  # noqa: E731
                               interpolation=cv2.INTER_AREA)
    w = None
    for i in range(n):
        frame = np.ascontiguousarray(np.concatenate([caption(rs(cams["agentview"][i]).copy(), "AGENTVIEW"),
                                                     caption(rs(cams["eye_in_hand"][i]).copy(), "WRIST")], 1))
        if w is None:
            w = _ClipWriter(path, fps, (frame.shape[1], frame.shape[0]), shutil_which_ffmpeg(), "h264")
        w.write(frame)
    w.close()
    meta = {"video": os.path.abspath(path), "states": os.path.abspath(a.states), "frames": n, "fps": fps,
            "arm": "right", "views": ["agentview", "eye_in_hand"], "frame_map": "video frame i == replayed state i",
            "arm_masks": None, "camera_context": CONTEXT, "instruction": J.get("instruction")}
    with open(os.path.join(a.out, "arm_right.json"), "w") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(a.out, "instruction.json"), "w") as f:  # skill_segment.py --instruction-json
        json.dump({"seen": [J.get("instruction")]}, f)
    print(json.dumps({"out": a.out, "frames": n, "fps": fps}))


if __name__ == "__main__":
    main()

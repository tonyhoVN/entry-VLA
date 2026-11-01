#!/usr/bin/env python3
"""Multi-view video of one RoboTwin demo for video-language segmentation: head | left wrist | right wrist RGB from the
demo HDF5, tiled per frame with a caption per panel. Frame i of the output is HDF5 frame i (= mp4 / replay frame i),
written at --fps (default 30, the rate RoboTwin writes its own mp4 at, so seconds match that video).

--arm left|right writes the per-arm layout instead: HEAD | that arm's wrist camera, captioned just "WRIST", so the
model annotates "the arm carrying the WRIST camera" and never has to tell left from right itself.

--arm-masks tints each arm with its own transparent colour in every panel (configs/arm_masks.yaml, robotwin section):
masks rendered from the fr3-duo URDF, the recorded joint states and each camera's recorded K / extrinsics (no image
analysis); the camera context names the colours. The FK-vs-recorded TCP residual is written to the sidecar.

The sidecar JSON (<out>.json) holds the frame map and a camera description for the prompt. Which side of the head
image each arm appears on is computed from the recorded calibration (TCP projected into the head camera, OpenGL
camera-to-world extrinsics), not assumed.

  python scripts/robotwin/make_multiview_video.py \\
      --hdf5 data/raw/robotwin/demo_robodojo_fr3duo/hanging_mug/fr3_duo/data/episode_0000000.hdf5 \\
      --out data/entry_process/robotwin_views/hanging_mug/episode_0000000/multiview.mp4
"""

import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from entry_vla.perception.video_segment import _ClipWriter, shutil_which_ffmpeg  # noqa: E402

VIEWS = {"head": ("cam_head", "HEAD"), "left_wrist": ("cam_left_wrist", "LEFT WRIST"),
         "right_wrist": ("cam_right_wrist", "RIGHT WRIST")}


WRIST_HINT = ("While this arm holds and moves an object, the object stays still in the WRIST image and the background "
              "moves; after it releases an object and moves away, the object shifts away from the fingers.")


def tint_text(own, other):
    """Context sentence for arm tints: own = colour of the arm being annotated, other = the other arm's."""
    return (f"Both robot arms (not their grippers) are drawn with a transparent colour overlay: the arm you annotate is "
            f"tinted {own}, the other arm {other}. Use the tint to tell the two arms apart; it is not part of the scene.")


def arm_context(side_phrase, wrist_only, fixed="HEAD", tint=None):
    """Camera description for one arm's video. side_phrase: where that arm is in the fixed view, e.g. "the arm you
    annotate is on the right side" (from calibration), or None. tint: (own colour, other colour) or None."""
    if wrist_only:
        return ("The video shows one camera, WRIST, mounted on the gripper of ONE robot arm: the arm you annotate. "
                "The camera moves with that arm; its fingers are near the bottom of the image, and an object held "
                "between them is held by that arm. " + WRIST_HINT + (" " + tint_text(*tint) if tint else ""))
    ctx = [f"The video shows 2 camera panels side by side: {fixed} (left panel), a fixed camera looking at the robot "
           "workspace, and WRIST (right panel), a camera mounted on the gripper of ONE robot arm: the arm you "
           "annotate. Each panel has its name in its top-left corner.",
           "The WRIST camera moves with that arm; its fingers are near the bottom of the WRIST panel, and an object "
           "held between them is held by that arm. " + WRIST_HINT]
    if side_phrase:
        ctx.append(f"In the {fixed} image, {side_phrase}. The robot has a second arm; ignore what it does.")
    if tint:
        ctx.append(tint_text(*tint))
    return " ".join(ctx)


def mask_section(hdf5, section="auto"):
    """configs/arm_masks.yaml section of a RoboTwin HDF5: 'auto' picks the soft-finger fr3-duo from the embodiment
    folder in the path (.../<task>/fr3_duo_soft/data/...), else the rigid fr3-duo."""
    if section != "auto":
        return section
    return "robotwin_fr3duo_soft" if "fr3_duo_soft" in os.path.normpath(hdf5).split(os.sep) else "robotwin"


def robotwin_tint(f, mask_config, repo_root, section="robotwin"):
    """(ArmTint for this RoboTwin HDF5, per-frame URDF joint dicts, TCP check) from configs/arm_masks.yaml."""
    import yaml
    from scipy.spatial.transform import Rotation
    from entry_vla.perception.arm_masks import ArmTint
    cfg = yaml.safe_load(open(mask_config))
    emb = yaml.safe_load(open(os.path.join(repo_root, cfg[section]["embodiment_config"])))
    x, y, z, qw, qx, qy, qz = emb["robot_pose"][0]  # SAPIEN Pose: position + quaternion (w, x, y, z)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    T[:3, 3] = [x, y, z]
    tint = ArmTint(cfg, section, T, repo_root)
    n = len(f["state/left_ee_poses"])
    arm_q = {arm: f[f"state/{arm}_arm_joint_states"][:] for arm in tint.arms}
    grip = {arm: np.clip(f[f"state/{arm}_ee_joint_states"][:, 0], 0, 1) * cfg[section]["finger_open_m"]
            for arm in tint.arms}
    qs = [tint.joints({arm: arm_q[arm][i] for arm in tint.arms}, {arm: [grip[arm][i]] for arm in tint.arms})
          for i in range(n)]
    check = tint.check(qs[::5], {arm: f[f"state/{arm}_ee_poses"][::5, :3] for arm in tint.arms})
    return tint, qs, check


def head_side(f, arm, stride=10):
    """Median image column of the arm's TCP projected into the head camera (in front of it), as a fraction of the
    width; None if never in front. Extrinsics are OpenGL camera-to-world (x right, y up, looking along -z)."""
    W = int(f["vision/cam_head/shape"][1])
    us = []
    for i in range(0, len(f[f"state/{arm}_ee_poses"]), stride):
        K, T = f["vision/cam_head/intrinsic_matrix"][i], f["vision/cam_head/extrinsics_matrix"][i]
        x, y, z = (np.linalg.inv(T) @ np.r_[f[f"state/{arm}_ee_poses"][i, :3], 1])[:3]
        if -z <= 0:
            continue
        us.append((K[0, 0] * x / -z + K[0, 2]) / W)  # outside [0, 1] = beyond that image edge, still that side
    return float(np.median(us)) if us else None


def main():
    import cv2
    import h5py
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", default="head,left_wrist,right_wrist")
    ap.add_argument("--arm", choices=["left", "right"], default=None,
                    help="per-arm video: head + this arm's wrist (overrides --views)")
    ap.add_argument("--wrist-only", action="store_true", help="with --arm: only that arm's wrist camera")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--height", type=int, default=240, help="panel height (px)")
    ap.add_argument("--arm-masks", action="store_true", help="tint each arm with its colour (URDF + joints + cameras)")
    ap.add_argument("--mask-config", default=os.path.join(REPO, "configs", "arm_masks.yaml"))
    ap.add_argument("--mask-section", default="auto",
                    help="arm_masks.yaml section; auto = robotwin_fr3duo_soft for fr3_duo_soft data, else robotwin")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    views = ([f"{a.arm}_wrist"] if a.wrist_only else ["head", f"{a.arm}_wrist"]) if a.arm else a.views.split(",")
    with h5py.File(a.hdf5, "r") as f:
        n = len(f["state/left_ee_poses"])
        if a.dry_run:
            print(json.dumps({"frames": n, "views": views, "out": a.out}))
            return
        sides = {arm: head_side(f, arm) for arm in ("left", "right")}

    def side_text(arm):
        s_ = sides[arm]
        return None if s_ is None else ("left" if s_ < 0.45 else "right" if s_ > 0.55 else "middle")
    with h5py.File(a.hdf5, "r") as f:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        tint = qs = check = None
        if a.arm_masks:
            from entry_vla.perception.arm_masks import opengl_to_opencv, scale_K
            tint, qs, check = robotwin_tint(f, a.mask_config, REPO, mask_section(a.hdf5, a.mask_section))
            print(json.dumps({"tcp_check_m": check}))
        w = None
        for i in range(n):
            tiles = []
            links = tint.fk(qs[i]) if tint else None
            for v in views:
                key, cap = VIEWS[v]
                cap = "WRIST" if a.arm and v.endswith("_wrist") else cap
                img = cv2.imdecode(np.frombuffer(f[f"vision/{key}/colors"][i], np.uint8), cv2.IMREAD_COLOR)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                sc = a.height / img.shape[0]
                img = cv2.resize(img, (round(img.shape[1] * sc), a.height), interpolation=cv2.INTER_AREA)
                if tint:  # extrinsics: OpenGL camera-to-world
                    img, _ = tint.apply(img, links, scale_K(f[f"vision/{key}/intrinsic_matrix"][i], sc),
                                        opengl_to_opencv(f[f"vision/{key}/extrinsics_matrix"][i]))
                cv2.rectangle(img, (0, 0), (8 * len(cap) + 10, 18), (0, 0, 0), -1)
                cv2.putText(img, cap, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(img)
            frame = np.ascontiguousarray(np.concatenate(tiles, 1))
            if w is None:
                w = _ClipWriter(a.out, a.fps, (frame.shape[1], frame.shape[0]), shutil_which_ffmpeg(), "h264")
            w.write(frame)
        w.close()

    names = tint.cfg["color_names"] if tint else None
    masks = {**tint.describe(), "tcp_check_m": check} if tint else None
    if a.arm:
        side = side_text(a.arm)
        other = "left" if a.arm == "right" else "right"
        ctx = arm_context(None if a.wrist_only else (f"the arm you annotate is on the {side} side" if side else None),
                          a.wrist_only, tint=(names[a.arm], names[other]) if names else None)
        meta = {"video": os.path.abspath(a.out), "hdf5": os.path.abspath(a.hdf5), "frames": n, "fps": a.fps,
                "views": views, "arm": a.arm, "frame_map": "video frame i == HDF5 frame i == replay frame i",
                "head_tcp_column_fraction": sides, "arm_masks": masks, "camera_context": ctx}
        with open(os.path.splitext(a.out)[0] + ".json", "w") as fh:
            json.dump(meta, fh, indent=1)
        print(json.dumps({k: meta[k] for k in ("frames", "arm", "camera_context")}, indent=1))
        return
    panels = ", ".join(VIEWS[v][1] for v in views)
    ctx = [f"The video shows {len(views)} camera panels side by side, left to right: {panels}. "
           "Each panel has its name written in its top-left corner."]
    if "head" in views:
        hs = {arm: side_text(arm) for arm in ("left", "right")}
        if hs["left"] and hs["right"] and hs["left"] != hs["right"]:
            ctx.append(f"HEAD is a fixed camera looking at the robot: the robot's LEFT arm appears on the "
                       f"{hs['left']} side of the HEAD image and its RIGHT arm on the {hs['right']} side.")
    for arm in ("left", "right"):
        if f"{arm}_wrist" in views:
            ctx.append(f"{arm.upper()} WRIST is mounted on the robot's {arm} gripper: its fingers are near the bottom "
                       f"of that panel, and an object held between them is held by the {arm} arm.")
    if names:
        ctx.append(f"Both robot arms (not their grippers) are drawn with a transparent colour overlay in every panel: the robot's LEFT arm "
                   f"is tinted {names['left']}, its RIGHT arm {names['right']}. The tint is not part of the scene.")
    meta = {"video": os.path.abspath(a.out), "hdf5": os.path.abspath(a.hdf5), "frames": n, "fps": a.fps,
            "views": views, "frame_map": "video frame i == HDF5 frame i == replay frame i",
            "head_tcp_column_fraction": sides, "arm_masks": masks, "camera_context": " ".join(ctx)}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({k: meta[k] for k in ("frames", "head_tcp_column_fraction", "camera_context")}, indent=1))


if __name__ == "__main__":
    main()

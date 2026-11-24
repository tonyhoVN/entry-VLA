#!/usr/bin/env python3
"""Render one RoboTwin scene (the reset state of a task seed) as high-resolution stills, e.g. for figures.

Resets --task at --seed (no expert, no policy; arms at the task's reset pose) and adds one --width x --height camera,
placed in turn at each view:
  head      the pose of RoboTwin's head camera (the policy's view), same vertical field of view
  overview  across the table from the robot (world +y side), looking back at the table centre
  closeup   front-right of the entry object (the mug), looking at it
  front     far across the table, near table height, wide: the arms' bases against the table surface
Run in the robotwin env from the entry-VLA root (server, tmux train_VLA_tony):
  CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robotwin/bin/python scripts/robotwin/render_scene_hd.py \
      --task place_mug_cardbox_tilt45 --seed 105
  ... --dry-run      # check the task and config files exist; no simulator
Output: --out/<task>_s<seed>/<view>.png (+ views.json with each camera pose and field of view)
"""

import argparse
import importlib.util
import json
import os
import sys

import numpy as np

VIEWS = ("head", "overview", "closeup", "front")


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """SAPIEN camera pose (x forward, y left, z up) at ``eye`` looking at ``target``: 4x4."""
    eye, target, up = (np.asarray(v, np.float64) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    left = np.cross(up, f)
    left /= np.linalg.norm(left)
    T = np.eye(4)
    T[:3, :3] = np.stack([f, left, np.cross(f, left)], 1)
    T[:3, 3] = eye
    return T


def run(env, args, a):
    import sapien
    import transforms3d as t3d
    from PIL import Image

    out = os.path.join(a.out, f"{a.task}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    env.setup_demo(now_ep_num=0, seed=a.seed, **dict(args, need_plan=False, save_data=False, render_freq=0))
    cams = env.cameras
    head = cams.static_camera_list[cams.head_camera_id]
    T_head = head.entity.get_pose().to_transformation_matrix()
    fovy_head = float(head.fovy)
    mug = np.asarray(env.cup.get_pose().p, np.float64)
    lo, hi = env.box_body_world()
    table_c = np.array([(mug[0] + (lo[0] + hi[0]) / 2) / 2, (mug[1] + (lo[1] + hi[1]) / 2) / 2, float(lo[2])])
    side = 1.0 if mug[0] > table_c[0] else -1.0
    views = {
        "head": (T_head, fovy_head),
        "overview": (look_at(table_c + [0.0, 0.60, 0.45], table_c), np.deg2rad(55)),
        "closeup": (look_at(mug + [side * 0.18, -0.30, 0.16], mug + [0.0, 0.0, 0.01]), np.deg2rad(35)),
        # fixed world y 1.5 (in front of the table, just inside RoboTwin's background wall at y ~1.6; a position
        # relative to the objects ends up behind the wall when they move away from the robots), 0.25 m above the
        # table, looking at the robot's base
        "front": (look_at([table_c[0], 1.5, table_c[2] + 0.25], [table_c[0], -0.45, table_c[2] + 0.15]),
                  np.deg2rad(50)),
    }
    cam = env.scene.add_camera(name="hd_render", width=a.width, height=a.height, fovy=fovy_head, near=0.01, far=100)
    meta = {"task": a.task, "seed": a.seed, "width": a.width, "height": a.height, "views": {}}
    for v in a.views:
        T, fovy = views[v]
        cam.set_fovy(float(fovy), compute_x=True)
        cam.entity.set_pose(sapien.Pose(T[:3, 3], t3d.quaternions.mat2quat(T[:3, :3])))
        env._update_render()
        cam.take_picture()
        rgb = (np.clip(cam.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
        Image.fromarray(rgb).save(os.path.join(out, f"{v}.png"))
        meta["views"][v] = {"T_W_cam_sapien": np.round(T, 5).tolist(), "fovy_deg": round(float(np.degrees(fovy)), 2)}
        print(f"{v}: {rgb.shape[1]}x{rgb.shape[0]} -> {os.path.join(out, v + '.png')}", flush=True)
    if hasattr(env, "tilt_info"):
        meta["tilt_info"] = env.tilt_info
    json.dump(meta, open(os.path.join(out, "views.json"), "w"), indent=1)
    env.close_env(clear_cache=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="place_mug_cardbox_tilt45")
    ap.add_argument("--task-config", default="demo_robodojo_fr3duo_soft")
    ap.add_argument("--seed", type=int, default=105)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--views", nargs="+", default=list(VIEWS), choices=VIEWS)
    ap.add_argument("--robotwin-root", default="ext/RoboTwin")
    ap.add_argument("--out", default="runs/robotwin_diag/render_hd")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not (64 <= a.width <= 3840 and 64 <= a.height <= 2160):
        raise SystemExit("--width in [64, 3840], --height in [64, 2160]")
    root = os.path.abspath(a.robotwin_root)
    a.out = os.path.abspath(a.out)
    for p in (os.path.join(root, "envs", f"{a.task}.py"),
              os.path.join(root, "env_cfg", "task_config", f"{a.task_config}.yml")):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
    if a.dry_run:
        print(f"dry run: {a.task} / {a.task_config} found; {a.width}x{a.height}, views {a.views}; no simulator")
        return
    os.chdir(root)
    sys.path[:0] = [root, os.path.join(root, "scripts")]
    spec = importlib.util.spec_from_file_location("robotwin_collect_data", os.path.join(root, "scripts", "collect_data.py"))
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    cd.run = lambda env, args: run(env, args, a)
    cd.main(task_name=a.task, task_config=a.task_config)


if __name__ == "__main__":
    main()

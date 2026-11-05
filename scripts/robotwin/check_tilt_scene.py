#!/usr/bin/env python3
"""Reset one seed of place_mug_cardbox_tilt45 (no expert, no policy) and check the tilted mug is stable.

Prints the task's tilt_info (set / settled tilt, body size, cradle), then holds the arms for --hold-steps physics steps
and reports the mug's tilt and position drift; saves the head and wrist images before and after the hold.
Run in the robotwin env from the entry-VLA root (server, tmux train_VLA_tony):
  CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robotwin/bin/python scripts/robotwin/check_tilt_scene.py --seed 105
  ... --dry-run      # check the task and config files exist; no simulator
Output: --out/s<seed>/{tilt_check.json, before_<cam>.png, after_<cam>.png}
"""

import argparse
import importlib.util
import json
import os
import sys

import numpy as np


def save_images(env, out, tag):
    from PIL import Image
    env._update_render()
    env.cameras.update_picture()
    for cam, d in env.cameras.get_rgb().items():
        Image.fromarray(d["rgb"]).save(os.path.join(out, f"{tag}_{cam}.png"))


def run(env, args, a):
    out = os.path.join(a.out, f"s{a.seed}")
    os.makedirs(out, exist_ok=True)
    env.setup_demo(now_ep_num=0, seed=a.seed, **dict(args, need_plan=False, save_data=False, render_freq=0))
    info = dict(env.tilt_info)
    p0 = env.cup.get_pose().p.copy()
    save_images(env, out, "before")
    # tilt = angle between the mug's up axis (model +y, which is world z when upright) and world z
    up_axis = lambda: env.cup.get_pose().to_transformation_matrix()[:3, :3] @ np.array([0.0, 1.0, 0.0])  # noqa: E731
    t_before = float(np.degrees(np.arccos(np.clip(up_axis()[2], -1, 1))))
    for _ in range(a.hold_steps):
        env.scene.step()
    t_after = float(np.degrees(np.arccos(np.clip(up_axis()[2], -1, 1))))
    save_images(env, out, "after")
    info.update({"seed": a.seed, "tilt_deg_model_y_before_hold": round(t_before, 2),
                 "tilt_deg_model_y_after_hold": round(t_after, 2), "hold_steps": a.hold_steps,
                 "mug_drift_m": round(float(np.linalg.norm(env.cup.get_pose().p - p0)), 4),
                 "mug_xyz_m": np.round(env.cup.get_pose().p, 4).tolist(),
                 "box_body_m": [np.round(x, 4).tolist() for x in env.box_body_world()]})
    json.dump(info, open(os.path.join(out, "tilt_check.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)
    env.close_env(clear_cache=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="place_mug_cardbox_tilt45")
    ap.add_argument("--task-config", default="demo_robodojo_fr3duo_soft")
    ap.add_argument("--seed", type=int, default=105)
    ap.add_argument("--hold-steps", type=int, default=500, help="physics steps after reset (4 ms each), <= 5000")
    ap.add_argument("--robotwin-root", default="ext/RoboTwin")
    ap.add_argument("--out", default="runs/robotwin_diag/tilt45")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not 0 <= a.hold_steps <= 5000:
        raise SystemExit("--hold-steps in [0, 5000]")
    root = os.path.abspath(a.robotwin_root)
    a.out = os.path.abspath(a.out)
    for p in (os.path.join(root, "envs", f"{a.task}.py"),
              os.path.join(root, "env_cfg", "task_config", f"{a.task_config}.yml")):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
    if a.dry_run:
        print(f"dry run: {a.task} / {a.task_config} found; no simulator")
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

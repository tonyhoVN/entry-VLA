#!/usr/bin/env python3
"""Play one RoboTwin seed (planner + physics, no data saved) and log why it fails.

After every task.move() call it records plan_success, both gripper commands (0 closed .. 1 open), the measured
finger joint positions, both TCP positions and the poses of the task's actors, and saves the head + wrist images.
Ends with check_success(). Diagnostic only: no demos are written and seed.txt is untouched.

Run in the robotwin env from the entry-VLA root (server, tmux train_VLA_tony, GPU 1):
  CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/robotwin/bin/python scripts/robotwin/diagnose_seed.py \
      --task stack_blocks_three --task-config demo_robodojo_fr3duo_soft --seed 0
  ... --dry-run      # check the task and config exist; no simulator
Output: --out/<task_config>/<task>_s<seed>/{log.json, NN_<cam>.png}
"""

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np


def actors(env):
    """Actor-like attributes of the task (have get_pose), by attribute name."""
    out = {}
    for k, v in vars(env).items():
        if k.startswith("_") or k in ("robot", "cameras", "scene", "table", "wall"):
            continue
        if hasattr(v, "get_pose") and hasattr(v, "get_functional_point"):
            out[k] = v
    return out


def snapshot(env, label):
    r = env.robot
    fingers = {}
    for ent in (r.left_entity, r.right_entity):
        q = ent.get_qpos()
        for i, j in enumerate(ent.get_active_joints()):
            if "finger" in j.get_name():
                fingers[j.get_name()] = round(float(q[i]), 4)
    contacts = {}                                  # finger-link contacts with nonzero impulse: "a / b" -> |impulse|
    for c in env.scene.get_contacts():
        names = sorted(b.entity.name for b in c.bodies)
        imp = sum(np.linalg.norm(p.impulse) for p in c.points)
        if any("finger" in n for n in names) and imp > 1e-6:
            k = " / ".join(names)
            contacts[k] = round(contacts.get(k, 0.0) + float(imp), 5)
    return {
        "label": label,
        "plan_success": bool(env.plan_success),
        "gripper_cmd": [round(float(r.get_left_gripper_val()), 3), round(float(r.get_right_gripper_val()), 3)],
        "finger_qpos": fingers,
        "finger_contacts": contacts,
        "tcp": {s: np.round(getattr(r, f"get_{s}_tcp_pose")()[:3], 4).tolist() for s in ("left", "right")},
        "actors": {k: np.round(a.get_pose().p, 4).tolist() for k, a in actors(env).items()},
    }


def save_images(env, out, idx):
    from PIL import Image
    env._update_render()
    env.cameras.update_picture()
    for cam, d in env.cameras.get_rgb().items():
        Image.fromarray(d["rgb"]).save(os.path.join(out, f"{idx:02d}_{cam}.png"))


def run(env, args, a):
    out = os.path.join(a.out, a.task_config, f"{a.task}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    args = dict(args, need_plan=True, save_data=False, render_freq=0)
    env.setup_demo(now_ep_num=0, seed=a.seed, **args)
    log = [snapshot(env, "setup")]
    save_images(env, out, 0)
    move = env.move

    def logged_move(*m, **kw):
        names = [f"{x[0]}:{','.join(act.action for act in x[1])}" for x in m if x is not None]
        res = move(*m, **kw)
        log.append(snapshot(env, " | ".join(names)))
        save_images(env, out, len(log) - 1)
        print(json.dumps(log[-1]), flush=True)
        return res

    env.move = logged_move
    t, err = time.time(), None
    try:
        env.play_once()
    except Exception as e:                         # UnStableError, planner errors: logged, not raised
        err = f"{type(e).__name__}: {e}"
    ok = bool(env.plan_success) and err is None and bool(env.check_success())
    summary = {"task": a.task, "task_config": a.task_config, "seed": a.seed, "error": err,
               "plan_success": bool(env.plan_success), "check_success": ok, "seconds": round(time.time() - t, 1),
               "steps": log}
    with open(os.path.join(out, "log.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"{a.task} seed {a.seed}: plan_success={env.plan_success} success={ok} error={err} -> {out}", flush=True)
    env.close_env(clear_cache=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="stack_blocks_three")
    ap.add_argument("--task-config", default="demo_robodojo_fr3duo_soft", help="RoboTwin task_config name")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--robotwin-root", default="ext/RoboTwin")
    ap.add_argument("--out", default="runs/robotwin_diag")
    ap.add_argument("--dry-run", action="store_true", help="check task and config files only; no simulator")
    a = ap.parse_args()
    root = os.path.abspath(a.robotwin_root)
    a.out = os.path.abspath(a.out)
    for p in (os.path.join(root, "envs", f"{a.task}.py"), os.path.join(root, "env_cfg", "task_config", f"{a.task_config}.yml")):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
    if a.dry_run:
        print(f"dry run: {a.task} / {a.task_config} found; no simulator")
        return
    os.chdir(root)                                   # RoboTwin resolves assets and configs from its root
    sys.path[:0] = [root, os.path.join(root, "scripts")]
    spec = importlib.util.spec_from_file_location("robotwin_collect_data", os.path.join(root, "scripts",
                                                                                        "collect_data.py"))
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    cd.run = lambda env, args: run(env, args, a)
    cd.main(task_name=a.task, task_config=a.task_config)


if __name__ == "__main__":
    main()

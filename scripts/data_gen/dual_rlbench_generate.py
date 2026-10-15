#!/usr/bin/env python3
"""Generate scripted (waypoint + motion-planning) demos in DualRLBench (run in the ``peract2`` env).

The duo layout comes from ``configs/scene/dual_rlbench.yaml`` (URDF mounts, FR3
limits). Demos are RLBench's automatic waypoint/planner rollouts, not
teleoperation. Output follows the PerAct2 bimanual episode layout:
  <out>/<task>/all_variations/episodes/episode<N>/{<cam>_{rgb,depth,mask}/..., low_dim_obs.pkl,
  variation_number.pkl, variation_descriptions.pkl, duo_layout.json, front_preview.gif}
Depth PNGs are RGB-packed linear buffers (DEPTH_SCALE = 2**24 - 1) unless depth_in_meters is set.

  python scripts/data_gen/dual_rlbench_generate.py --task right_close_microwave --out data/raw/dual_rlbench --episodes 1 --seed 0
  python scripts/data_gen/dual_rlbench_generate.py --task right_close_microwave --out /tmp/x --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from entry_vla.sim.dual_rlbench.environment import SCENE_ID, make_environment, paint_background  # noqa: E402
from entry_vla.sim.dual_rlbench.layout import DuoFrankaLayout, WristCameraSpec  # noqa: E402
from entry_vla.sim.dual_rlbench.tasks import TASKS, get_task_class  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MAX_EPISODES = 50


def load_cfg(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    urdf = cfg["urdf"] if os.path.isabs(cfg["urdf"]) else os.path.join(REPO, cfg["urdf"])
    layout = DuoFrankaLayout.from_urdf(urdf, cfg["rail_xyz"], float(cfg.get("rail_yaw", 0.0)),
                                       float(cfg.get("slider", 0.0)))
    home = {a: list(map(float, v)) for a, v in cfg["home_tcp"].items()}
    for a in ("right", "left"):
        layout.home_q(a, home[a])     # fail early if the home pose is outside FR3 limits
    wc = cfg.get("wrist_camera")
    cfg["_wrist_spec"] = WristCameraSpec(**wc) if wc else None
    return cfg, layout, home


def camera_size(cfg, cam):
    """(W, H) for ``cam``: wrist cameras follow ``wrist_camera.resolution`` when configured."""
    if cam.startswith("wrist") and cfg.get("_wrist_spec") is not None:
        return tuple(int(x) for x in cfg["_wrist_spec"].resolution)
    return tuple(cfg["image_size"])


def save_episode(demo, path, variation, descriptions, cameras, meta, white_ids=()):
    from PIL import Image
    from rlbench.backend import utils
    from rlbench.backend.const import DEPTH_SCALE, LOW_DIM_PICKLE, VARIATION_DESCRIPTIONS, VARIATION_NUMBER

    frames = []
    for i, obs in enumerate(demo):
        for cam in cameras:
            for dtype in ("rgb", "depth", "mask"):
                data = obs.perception_data.get(f"{cam}_{dtype}")
                if data is None:
                    continue
                if dtype == "rgb":
                    mask = obs.perception_data.get(f"{cam}_mask")
                    if white_ids and mask is not None:   # background (walls/roof) -> white, by mask id
                        data = paint_background(data, mask, white_ids)
                    img = Image.fromarray(data)
                    if cam == "front":
                        frames.append(img.copy())
                elif dtype == "depth":
                    img = utils.float_array_to_rgb_image(data, scale_factor=DEPTH_SCALE)
                else:
                    img = Image.fromarray((data * 255).astype(np.uint8))
                d = os.path.join(path, f"{cam}_{dtype}")
                os.makedirs(d, exist_ok=True)
                img.save(os.path.join(d, f"{dtype}_{i:04d}.png"))
        obs.perception_data.clear()
    with open(os.path.join(path, LOW_DIM_PICKLE), "wb") as f:
        pickle.dump(demo, f)
    with open(os.path.join(path, VARIATION_NUMBER), "wb") as f:
        pickle.dump(variation, f)
    with open(os.path.join(path, VARIATION_DESCRIPTIONS), "wb") as f:
        pickle.dump(descriptions, f)
    with open(os.path.join(path, "duo_layout.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if frames:
        frames[0].save(os.path.join(path, "front_preview.gif"), save_all=True, append_images=frames[1::2],
                       duration=100, loop=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(REPO, "configs/scene/dual_rlbench.yaml"))
    p.add_argument("--task", required=True, choices=sorted(TASKS))
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=0, help="numpy global seed (RLBench samples placements with it)")
    p.add_argument("--variation", type=int, default=None, help="fixed task variation (default: random per episode)")
    p.add_argument("--max-attempts", type=int, default=10, help="placement/planning retries per episode")
    p.add_argument("--no-headless", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="validate config/layout only; no simulator")
    args = p.parse_args()
    if not 1 <= args.episodes <= MAX_EPISODES:
        p.error(f"--episodes must be in [1, {MAX_EPISODES}]")
    cfg, layout, home = load_cfg(args.config)
    if args.dry_run:
        print(json.dumps({"task": args.task, "scene_id": SCENE_ID, "layout": layout.as_dict(), "home_tcp": home,
                          "home_q": {a: layout.home_q(a, home[a]).tolist() for a in home},
                          "camera_sizes": {c: camera_size(cfg, c) for c in cfg["cameras"]},
                          "wrist_camera": None if cfg["_wrist_spec"] is None else {
                              "K": cfg["_wrist_spec"].K().tolist(),
                              "perspective_angle_deg": cfg["_wrist_spec"].perspective_angle_deg(),
                              "T_flange_cam_opencv": cfg["_wrist_spec"].T_flange_cam(layout, "right").tolist()},
                          "white_background": cfg.get("white_background")}, indent=1))
        return
    if not os.environ.get("COPPELIASIM_ROOT"):
        sys.exit("COPPELIASIM_ROOT is not set (source scripts/setup/RLBench_env.sh)")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from rlbench.action_modes.action_mode import BimanualMoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import BimanualJointPosition
    from rlbench.action_modes.gripper_action_modes import BimanualDiscrete
    from rlbench.backend.const import EPISODE_FOLDER
    from rlbench.backend.exceptions import BoundaryError, DemoError, InvalidActionError, TaskEnvironmentError, \
        WaypointError
    from rlbench.observation_config import CameraConfig, ObservationConfig

    oc = ObservationConfig()
    oc.set_all(True)
    oc.camera_configs = {c: CameraConfig(image_size=camera_size(cfg, c),
                                         depth_in_meters=bool(cfg.get("depth_in_meters", False)),
                                         masks_as_one_channel=False) for c in cfg["cameras"]}
    np.random.seed(args.seed)
    env = make_environment(BimanualMoveArmThenGripper(BimanualJointPosition(), BimanualDiscrete()), oc, layout,
                           home, headless=not args.no_headless, wrist_camera=cfg["_wrist_spec"],
                           white_background=cfg.get("white_background") or ())
    env.launch()
    task_cls = get_task_class(args.task)
    ep_root = os.path.join(args.out, args.task, "all_variations", "episodes")
    os.makedirs(ep_root, exist_ok=True)
    summary = {"task": args.task, "scene_id": SCENE_ID, "seed": args.seed, "episodes": [],
               "layout_report": env.layout_report}
    try:
        for ep in range(args.episodes):
            for attempt in range(args.max_attempts):
                t0 = time.time()
                try:
                    task_env = env.get_task(task_cls)
                    variation = args.variation if args.variation is not None else int(np.random.randint(task_env.variation_count()))
                    task_env.set_variation(variation)
                    descriptions, _ = task_env.reset()
                    demo, = task_env.get_demos(amount=1, live_demos=True)
                except (BoundaryError, WaypointError, InvalidActionError, TaskEnvironmentError, DemoError, RuntimeError) as e:
                    logging.warning("episode %d attempt %d failed: %s", ep, attempt, e)
                    summary["episodes"].append({"episode": ep, "attempt": attempt, "ok": False, "error": str(e)})
                    continue
                success, _ = task_env._task.success()
                path = os.path.join(ep_root, EPISODE_FOLDER % ep)
                os.makedirs(path, exist_ok=True)
                tips = np.array([o.right.gripper_pose[:3] for o in demo])
                rec = {"episode": ep, "attempt": attempt, "ok": True, "success": bool(success), "frames": len(demo),
                       "variation": variation, "descriptions": descriptions, "time_s": round(time.time() - t0, 1),
                       "right_tip_path_len_m": float(np.linalg.norm(np.diff(tips, axis=0), axis=1).sum()),
                       "left_tip_max_disp_m": float(np.linalg.norm(
                           np.array([o.left.gripper_pose[:3] for o in demo]) - demo[0].left.gripper_pose[:3],
                           axis=1).max())}
                save_episode(demo, path, variation, descriptions, cfg["cameras"],
                             {"scene_id": SCENE_ID, "acting_arm": "right", "provenance":
                              "RLBench scripted waypoints + motion planning (not teleoperation)",
                              "layout_report": env.layout_report, "episode": rec,
                              "rgb_background": "pixels of white_background shapes (by mask id) painted white; "
                                                "depth and masks unchanged"},
                             white_ids=list(env.layout_report["white_background"].values()))
                summary["episodes"].append(rec)
                logging.info("saved %s: %s", path, rec)
                break
            else:
                logging.error("episode %d: no demo after %d attempts", ep, args.max_attempts)
    finally:
        with open(os.path.join(args.out, args.task, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        env.shutdown()


if __name__ == "__main__":
    main()

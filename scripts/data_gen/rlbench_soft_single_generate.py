#!/usr/bin/env python3
"""Single-arm RLBench demos with the soft-gripper FR3 hand and ego / exo / wrist cameras (run in the ``peract2`` env).

Scene: ``configs/scene/rlbench_single_soft.yaml`` (scene_id rlbench_single_fr3soft_v1; soft pads, D405 mount,
TCP at the pads, ego + exo D435 and wrist D405, 640 x 480). Demos are RLBench's scripted waypoint / motion-planning
rollouts, not teleoperation. Output (same layout as scripts/data_gen/rlbench_single_generator.py):
  <save_path>/<task>/variation<V>/seed<S>/episodes/episode<N>/{low_dim_obs.pkl, variation_number.pkl,
  variation_descriptions.pkl, scene_report.json, {ego,exo,wrist}_{rgb,depth,mask}/<dtype>_0000.png}
Depth PNGs are RGB-packed linear buffers (DEPTH_SCALE = 2**24 - 1, depth_in_meters false). ``low_dim_obs.pkl``
misc holds each camera's extrinsics / intrinsics per frame; ``gripper_pose`` is the soft TCP.

  python scripts/data_gen/rlbench_soft_single_generate.py --task close_box --save_path data/raw/rlbench_single_soft --seed 1
  python scripts/data_gen/rlbench_soft_single_generate.py --task close_box --save_path /tmp/x --dry-run
"""

import argparse
import json
import logging
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from entry_vla.sim.rlbench_soft import SCENE_ID, load_config  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, help="task file name in rlbench/tasks, e.g. close_box")
    p.add_argument("--save_path", required=True)
    p.add_argument("--config", default=os.path.join(REPO, "configs/scene/rlbench_single_soft.yaml"))
    p.add_argument("--episodes", type=int, default=1, help="episodes for this seed (1..50)")
    p.add_argument("--variation", type=int, default=0, help="variation index; -1 samples one per episode")
    p.add_argument("--attempts", type=int, default=10, help="retries per episode on planning failures")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--no-headless", dest="headless", action="store_false")
    p.add_argument("--dry-run", action="store_true", help="check config, URDF, meshes and the task file; no simulator")
    args = p.parse_args()
    if not 1 <= args.episodes <= 50 or not 1 <= args.attempts <= 100:
        raise SystemExit("--episodes must be in 1..50 and --attempts in 1..100")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    cams = list(cfg["cameras"])
    if args.dry_run:
        task_py = os.path.join(REPO, "ext/RLBench/rlbench/tasks", f"{args.task}.py")
        print(f"dry run: {SCENE_ID}, cameras {cams} at {cfg['image_size']}, urdf {cfg['urdf']}, "
              f"task file {'found' if os.path.isfile(task_py) else 'MISSING: ' + task_py}; no simulator")
        return

    from rlbench_single_generator import JointVelocityCompat, _patch_unimanual_release, save_demo

    from rlbench import ObservationConfig
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.backend.const import EPISODE_FOLDER, EPISODES_FOLDER, VARIATION_DESCRIPTIONS, VARIATIONS_FOLDER
    from rlbench.backend.exceptions import BoundaryError, InvalidActionError, TaskEnvironmentError, WaypointError
    from rlbench.backend.utils import task_file_to_task_class
    from rlbench.observation_config import CameraConfig

    import rlbench_single_generator as stock
    from entry_vla.sim.rlbench_soft import make_environment

    stock.CAMERAS = cams                     # save_demo iterates this list
    np.random.seed(args.seed)
    _patch_unimanual_release()

    obs_config = ObservationConfig()
    obs_config.set_all(True)
    obs_config.camera_configs = {
        cam: CameraConfig(image_size=tuple(cfg["image_size"]), depth_in_meters=bool(cfg["depth_in_meters"]),
                          masks_as_one_channel=False)
        for cam in cams}
    env = make_environment(MoveArmThenGripper(JointVelocityCompat(), Discrete()), obs_config, cfg,
                           headless=args.headless)
    env.launch()
    try:
        task_env = env.get_task(task_file_to_task_class(args.task, False))
        n_var = task_env.variation_count()
        if args.variation >= n_var:
            raise SystemExit(f"{args.task} has {n_var} variations; got --variation {args.variation}")
        for ex in range(args.episodes):
            for attempt in range(args.attempts):
                variation = np.random.randint(n_var) if args.variation < 0 else args.variation
                try:
                    task_env.set_variation(variation)
                    descriptions, _ = task_env.reset()
                    demo, = task_env.get_demos(amount=1, live_demos=True)
                    break
                except (BoundaryError, WaypointError, InvalidActionError, TaskEnvironmentError) as e:
                    logging.warning("episode %d attempt %d failed: %s", ex, attempt, e)
            else:
                raise SystemExit(f"episode {ex}: all {args.attempts} attempts failed")
            ep_path = os.path.join(args.save_path, task_env.get_name(), VARIATIONS_FOLDER % variation,
                                   f"seed{args.seed}", EPISODES_FOLDER, EPISODE_FOLDER % ex)
            os.makedirs(ep_path, exist_ok=True)
            save_demo(demo, ep_path, variation)
            with open(os.path.join(ep_path, VARIATION_DESCRIPTIONS), "wb") as f:
                pickle.dump(descriptions, f)
            with open(os.path.join(ep_path, "scene_report.json"), "w") as f:
                json.dump({**env.scene_report, "task": args.task, "variation": variation, "seed": args.seed,
                           "attempts": attempt + 1, "frames": len(demo),
                           "demo_source": "RLBench scripted waypoints + motion planning (not teleoperation)"},
                          f, indent=1)
            logging.info("saved %s (%d frames)", ep_path, len(demo))
    finally:
        env.shutdown()


if __name__ == "__main__":
    main()

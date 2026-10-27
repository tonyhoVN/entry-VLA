"""Runs OpenVLA's experiments/robot/libero/regenerate_libero_dataset.py unchanged, without its model package.

The regenerate script only uses get_libero_env and get_libero_dummy_action from libero_utils, but libero_utils imports
experiments.robot.robot_utils -> prismatic (OpenVLA's model code, which needs dlimp, timm, ...). This wrapper registers
a libero_utils module holding verbatim copies of those two helpers, then executes the original script as __main__.
Run from the OpenVLA repo root (the script writes ./experiments/robot/libero/<suite>_metainfo.json); same arguments:
  python <entry-VLA>/scripts/libero/regenerate_libero_dataset_lite.py --libero_task_suite libero_10 \
      --libero_raw_data_dir <dir> --libero_target_dir <dir>
"""

import os
import runpy
import sys
import types

from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def get_libero_env(task, model_family, resolution=256):  # verbatim: openvla experiments/robot/libero/libero_utils.py
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(0)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def get_libero_dummy_action(model_family: str):  # verbatim: openvla experiments/robot/libero/libero_utils.py
    """Get dummy/no-op action, used to roll out the simulation while the robot does nothing."""
    return [0, 0, 0, 0, 0, 0, -1]


if __name__ == "__main__":
    utils = types.ModuleType("experiments.robot.libero.libero_utils")
    utils.get_libero_env, utils.get_libero_dummy_action = get_libero_env, get_libero_dummy_action
    sys.modules[utils.__name__] = utils
    script = os.path.join(os.getcwd(), "experiments/robot/libero/regenerate_libero_dataset.py")
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")

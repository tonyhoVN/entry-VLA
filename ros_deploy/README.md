# ROS 2 deployment: entry pose → MoveIt → SmolVLA

This folder runs the place_mug_cardbox pipeline of the RoboTwin deployment through ROS 2 controllers. It is tested
first on the Isaac Sim scene `~/Projects/cup_cardbox_isaac_sim` and then meant for the real fr3-duo, which has the
same ROS interfaces.

The skills run in order (S1 pick up the mug, then S2 insert it into the box). Each skill has two phases:

1. **Free motion.** The entry-pose diffusion model predicts ranked entry poses from the live frame-0 RGB-D. MoveIt
   plans to them in rank order and the first candidate that plans is executed by `<arm>_arm_controller`
   (JointTrajectoryController). MoveIt replaces RoboTwin's cuRobo here.
2. **VLA phase.** At the entry pose the arm stops and settles, and the controller switches to
   `<arm>_cartesian_controller` (crisp WholeBodyController). The SmolVLA skill policy is queried 20 times. Each query
   returns 16 targets; the first 8 are sent as `PoseStamped` targets, one every 0.06 s. The gripper uses the MoveIt
   group `<arm>_hand` with the named states `open` and `close`. There is no termination check yet.

The notebook `notebooks/deploy_place_mug_cardbox.ipynb` runs each stage in its own cell and shows its output. Only
the 20-query loop runs continuously. Every stage also writes a JSON record to `runs/ros_deploy/<timestamp>/`.

## Frames

| Side | Base frame | End-effector frame | Used by |
|---|---|---|---|
| ROS | `rail_link` | `<arm>_fr3_hand_tcp` (0.195 m below the hand) | MoveIt goals, Cartesian controller targets |
| Models | RoboTwin world W | RoboTwin TCP | entry-pose model, SmolVLA state and actions |

- `T_W_rail` is RoboTwin's `robot_pose` for fr3-duo-soft: position (0, −0.475, 0.755) with a yaw of +90°.
- `T_handtcp_rttcp` is fixed. The RoboTwin TCP x axis is the approach axis (`hand_tcp` z), and its origin is
  0.0234 m (0.195 − gripper_bias 0.1716) behind `hand_tcp`. It was measured from demo 0 of place_mug_cardbox by
  comparing URDF forward kinematics of `hand_tcp` with RoboTwin's recorded pose. At frame 0 it matches to within
  0.2 mm for both arms (`tests/test_ros_deploy.py`).
- Without this transform, the VLA's entry-frame actions would be applied along the wrong axes.
- Camera poses for the entry model are `T_WC = T_W_rail · T_rail_C`, with `T_rail_C` taken from TF.
- ROS quaternions are (x, y, z, w). The predictor's JSON uses xyzw too.

## TCP state: forward kinematics or TF

Both sources compute `hand_tcp` from the same `/joint_states`.

- **FK** runs forward kinematics in this process on the newest joint message, using the URDF from
  `/robot_description`.
- **TF** looks up `rail_link → hand_tcp`, which `robot_state_publisher` broadcasts.

Measured on Isaac Sim on 2026-11-06 (notebook stage 1b, 200 samples):

| | Data age, median / p95 | Lookup, median / p95 | Pose difference |
|---|---|---|---|
| FK | 16.7 / 16.7 ms | 0.62 / 0.88 ms | |
| TF | 16.7 / 16.7 ms | 0.14 / 0.22 ms | < 0.001 mm, 0° |

The data age is the same because both sources update from the same joint messages (one physics step, 1/60 s). TF is
faster to look up and needs no URDF in this process, so the config uses `robot.tcp_source: tf`. FK is the fallback
when TF is missing. Stage 1b re-measures both on every setup, for example on the real robot.

## MoveIt from Python

`moveit.backend` selects one of two Python clients with the same interface (plan to a pose, execute, named states):

- **`moveit_py`** (default): the MoveIt Python API. MoveItCpp runs inside this process with the URDF and SRDF that
  `move_group` publishes, plus the config package's kinematics, joint limits, OMPL pipeline and controller list. It
  executes through the same FollowJointTrajectory controllers.
- **`action`**: plain rclpy clients of `move_group`'s `/move_action` (plan only) and `/execute_trajectory`.

Neither needs C++ code in this repository. Pose goals are solved as **IK seeded with the current joints, then a joint
goal** (`moveit.pose_goal: ik_seeded`). OMPL's own pose-goal sampling picks a random IK branch: a plan to the arm's
*current* pose changed the joints by up to 2.45 rad, against 0.004 rad with seeded IK. If seeded IK fails, the pose
constraints are used.

Two Humble problems are handled in `rosdeploy/motion.py`:

- With sim time, MoveItCpp aborted at start-up (`qos_overrides./clock.subscription.durability could not be set`).
  The `/clock` subscription declares its QoS parameters after the planning scene monitor has added a parameter
  callback that rejects undeclared names. Declaring them in advance, at `rclcpp::ClockQoS` values, fixes it.
- Destroying the MoveItPy object segfaults. `shutdown()` therefore stops its node but keeps the object, and
  `check_deploy.py` exits with `os._exit`.

## Files

| Path | Role |
|---|---|
| `rosdeploy/frames.py` | RoboTwin ↔ ROS frames, gripper opening, step and workspace safety checks (numpy) |
| `rosdeploy/images.py` | decoding of raw, JPEG/PNG and Isaac's H.264 colour, and depth (16UC1 mm → m; 32FC1 m kept) |
| `rosdeploy/ros_io.py` | the ROS node: cameras, `/joint_states`, TCP by FK or TF, latency benchmark |
| `rosdeploy/motion.py` | controller switching, MoveIt (`moveit_py` or `action`), Cartesian targets |
| `rosdeploy/entry.py` | frame-0 RGB-D capture in the entry model's format; predictor modes ssh, local and file |
| `rosdeploy/vla.py` | SmolVLA client: state and actions in the checkpoint's frame, mapped to `rail_link` |
| `rosdeploy/session.py` | the stages, each storing its output |
| `config/isaac_place_mug_cardbox.yaml` | topics, controllers, MoveIt, models, safety limits, skills |
| `check_deploy.py` | the same stages from the command line, with bounded options (`--dry-run`, `--ros`, `--motion`, `--entry`, `--vla`) |
| `notebooks/make_notebook.py` | writes the notebook |
| `env/install_moveit_py.sh` | installs `moveit_py` without sudo (see below) |
| `env/ros_env.sh` | the shell for the notebook and `check_deploy.py`: ROS 2, `dual_arm_ws`, `moveit_py` |

## Installed on this machine (2026-11-06)

| Package | How | Undo |
|---|---|---|
| `ros-humble-moveit-py` 2.5.10 | `sudo apt install ros-humble-moveit-py` (by the user, 2026-11-06). Before that, `env/install_moveit_py.sh` had unpacked the same .deb into `~/.local/opt/ros_humble_extra` without sudo; that copy is removed. `env/ros_env.sh` uses the system copy and falls back to the user-local one. | `sudo apt remove ros-humble-moveit-py` |
| `matplotlib-inline` 0.1.6 (was 0.2.2) | `pip install --user "matplotlib-inline==0.1.6"`. Version 0.2.2, pulled in by Jupyter, calls `rcParams._get`, which the system matplotlib 3.5.1 lacks, so `import matplotlib.pyplot` failed in the kernel. | `pip install --user -U matplotlib-inline` (needs matplotlib ≥ 3.7) |

Jupyter itself (`jupyterlab` 4.6.6, `ipykernel` 7.3.0) was installed by the user. Its `anyio` pytest plugin breaks the
system pytest 6, so run the tests with `python3 -m pytest -p no:anyio tests/test_ros_deploy.py`.

## Run (Isaac Sim)

1. **Isaac Sim.** Use a shell without system ROS:
   `source ~/isaac_ros.sh; cd ~/Projects/cup_cardbox_isaac_sim; ~/isaacsim/python.sh scripts/run_simulation.py --task mug --seed 0`.
   It runs in `direct_force_g_compensation` mode, which is that project's default.
2. **ROS 2 control and MoveIt:**
   `source /opt/ros/humble/setup.bash; source ~/Projects/dual_arm_ws/install/local_setup.bash; ros2 launch prismatic_fr3_duo_moveit_config simulation.launch.py`.
   Check that the Cartesian controllers are loaded (`ros2 control list_controllers`). In one launch on 2026-11-06,
   the spawner for the inactive controllers timed out and died. Load them by hand if so:
   `ros2 run controller_manager spawner dual_arm_controller base_controller left_cartesian_controller right_cartesian_controller --inactive`.
3. **SmolVLA server**, on the GPU server in `~/ws_tony/entry-VLA` (tmux `train_VLA_tony`, smolvla env):
   `~/miniconda3/envs/smolvla/bin/python scripts/smolvla/smolvla_policy_server.py --checkpoint runs/smolvla/place_mug_cardbox_wristhead_h16_s1000_seed0/checkpoint_001000 --device cuda:1 --port 6030`.
   On this machine, open a tunnel to it: `ssh -N -L 6030:localhost:6030 hierlab@10.154.19.84`.
4. **Entry model.** No setup is needed. With `entry.mode: ssh`, every prediction copies the frame-0 npz to the
   server, runs `scripts/entry_model/predict_robotwin_entry.py` in the entrytrain env, and copies the JSON back.
5. **Notebook:** `cd ~/Projects/entryVLA; source ros_deploy/env/ros_env.sh; jupyter lab ros_deploy/notebooks`.
6. **Without the notebook:** in the same shell, `python3 ros_deploy/check_deploy.py --ros --motion --arm left`
   (connection, cameras, TCP, joint hold, controller switch, MoveIt, gripper and Cartesian checks), then `--entry`
   and `--vla`.

## Re-verifying after a simulator change

Use this after editing the Isaac project, for example the robot URDF. On 2026-11-06 the arm joint friction in
`cup_cardbox_isaac_sim/env/urdf/prismatic_fr3_duo_soft.urdf` was changed from 0.2 to 0.02.

1. **Rebuild the scene.** `run_simulation.py` opens the pre-built `assets/generated/cup_cardbox_scene.usda`, so an
   edited URDF has no effect until the scene is rebuilt. In the Isaac shell:
   `source ~/isaac_ros.sh; cd ~/Projects/cup_cardbox_isaac_sim; ~/isaacsim/python.sh env/build_scene.py`.
   The robot import is cached by a hash of the URDF's content. It should print `Imported soft-gripper dual-FR3
   asset`. `Using cached robot asset` means the URDF was not re-read.
2. **Start Isaac Sim and MoveIt** as in run steps 1 and 2, and check that the Cartesian controllers are loaded.
3. **Arm checks, both arms:**
   `source ros_deploy/env/ros_env.sh; python3 ros_deploy/check_deploy.py --ros --motion --arm left`, then
   `--arm right`. Compare with the baseline below. `hold_check.json` gives each joint's peak-to-peak motion while
   both arms hold still under their trajectory controllers (`--hold-s`, 5 s by default).
4. **Grasp test, only if step 3 looks fine.** Start the SmolVLA server and tunnel (run step 3). Then run the
   notebook, or `check_deploy.py --entry --vla`. In the S1 records (`vla_S1.json`, `vla_S1_*.npz`), check whether
   the opening stays above 0 after the lift.

Baseline with joint friction 0.2 (Isaac, mug seed 0; runs `20261106_115738`, `20261106_121928`, `20261106_120818`):

| Check | Value at friction 0.2 |
|---|---|
| Joint 6 peak-to-peak while holding | 0.12 rad (left), 0.16 rad (right); joint 7 up to 0.04 rad, others < 0.025 rad |
| MoveIt arrival error after settling (5 cm offset and back) | 10–20 mm |
| Cartesian hold drift over 2 s | ≤ 3.2 mm |
| Gripper close / open | 0.000 / 0.070 m |
| S1 grasp | mug grasped at the rim, lifted, slipped out after ~0.3 s (two episodes) |

URDF `<dynamics friction>` is joint friction. It does not change the contact between the finger pads and the mug, so
on its own it is not expected to fix the grasp slip. Lower joint friction also removes damping, so the joint 6
oscillation may grow rather than shrink. If the mug still slips, the contact side is the next place to look: the
finger-pad and mug materials, the mug's mass, and `OBJECT_STATIC_FRICTION` / `OBJECT_DYNAMIC_FRICTION` used in
`scripts/run_simulation.py`.

## Live check on Isaac Sim (2026-11-06, second round)

Isaac Sim ran headless (mug, seed 0) with `simulation.launch.py`, the `moveit_py` backend and the SmolVLA server.
This round ran `check_deploy.py --ros --motion` for each arm and the whole notebook once (one episode, S1 then S2).
The executed notebook is `runs/ros_deploy/notebook_run_20261106/deploy_place_mug_cardbox_executed.ipynb` and its
records are in `runs/ros_deploy/20261106_120818/`. These are mechanism checks of one episode, not success rates.

| Stage | Result |
|---|---|
| Observation | 3 cameras at 640 × 480 (H.264 decoded), depth in metres, both openings 0.07 m |
| Entry S1 (ssh) | 7.9 s; right arm (mug centroid on the right); 8 candidates at the mug |
| Plan + execute S1 | rank 0 planned in 21 ms; arrival after settling 11.5 mm / 3.2° (warning above 10 mm) |
| Handoff | controller switch OK; policy latency 0.24–0.29 s per query |
| VLA S1 | closed on the mug rim (query 6), lifted it, the mug slipped out (opening 0.009 → 0 m, query 13); safety stop at query 15 (target step 5.6 cm > 5 cm) |
| Lift S1 | TIMED_OUT (fixed afterwards, see below) |
| Entry S2 | 7.8 s; ranks 0–2 found no plan in 5 s each, rank 3 planned (rejections are in `plan_S2.json`) |
| VLA S2 | ran without the mug; safety stop at query 5 (6.3 cm step) |
| `ready` | rejected (fixed afterwards, see below) |

`check_deploy.py --motion`, per arm: MoveIt plan and execute succeeded 4 of 4. The gripper closed to 0.000 m and
opened to 0.070 m. The Cartesian hold drift was ≤ 3 mm in 2 s, down from 11 mm in the first round, after the
`dynamics: {use_gravity: false}` change in `ros2_controllers.yaml`.

Fixes made during this round and checked live afterwards (not in a new full episode):

- `ready` moves each arm with its own trajectory controller. The two-arm trajectory went to `dual_arm_controller`,
  which the bringup leaves inactive. Both arms now reach `ready`.
- `vla_run` records a safety stop and ends the loop instead of raising, so the next cells still run.
- The SmolVLA client reads replies from a numpy 2 server (`numpy._core` → `numpy.core`). The first run failed here.
- For Isaac only, the config raises MoveIt's start tolerance to 0.2 rad and its execution-time scaling to 3.0. With
  those, the 0.30 m lift and its return both succeed. Both values are commented in the config; the real robot should
  keep the package values.

## Open problems

These limit what the Isaac runs can show about the method; none is in this folder.

- **Wrist oscillation under the trajectory controller.** Joint 6 of both arms oscillates 0.12–0.16 rad peak-to-peak
  while holding a pose (joint 7 up to 0.04 rad). Isaac's physics runs at 60 Hz (`PHYSICS_DT = 1/60`) and the
  effort-mode PD (p 250, d 10) is closed over ROS at that rate, so delay is the likely cause. This produces the 5–20 mm
  arrival errors and, at MoveIt's default 0.1 rad start tolerance, aborted 2 of 7 executions. Possible fixes are a
  faster physics step or lower wrist gains. Neither has been tried.
- **The mug renders black in Isaac.** The instruction and the training images show a beige mug, which is a visual
  domain gap for the VLA (`cup_cardbox_isaac_sim`, mug material).
- **Grasp slip.** In both runs the policy grasped the mug by its rim and lost it during the lift. Whether this comes
  from the policy, the soft-finger contact or the mug's mass and friction in Isaac is not known.
- **Gripper open width.** The SRDF `open` state is 0.035 m per finger, a 0.07 m opening. The policy was trained with
  0.08 m as open. The current checkpoint uses a continuous gripper state, so open reads as 0.125 instead of 0.
  A binary checkpoint would read it as closed. Setting the SRDF `open` state to 0.04 m per finger would match.
- **Scene geometry.** With the Isaac project's `RAIL_HEIGHT_ABOVE_TABLE = None`, the table is 0.6 cm below the rail
  instead of RoboTwin's 1.5 cm, so objects sit about 9 mm higher than in training.
- **No termination.** The VLA phase always makes 20 queries, unless a safety stop ends it earlier.
- **Real robot.** Set `ros.use_sim_time: false`, the RealSense topics (raw `sensor_msgs/Image`, 16UC1 depth),
  `moveit.moveit_py.controllers_file: config/moveit_controllers_real.yaml`, and null for the two Isaac tolerance
  overrides. Check the hand-eye TF. Real depth is unconfirmed.

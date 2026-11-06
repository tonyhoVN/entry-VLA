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
  0.0234 m (0.195 − gripper_bias 0.1716) behind `hand_tcp`. I measured it from demo 0 of place_mug_cardbox by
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

I measured both on Isaac Sim on 2026-11-06, with 200 samples per arm (`check_deploy.py --ros`):

| | Data age, median / p95 | Lookup, median / p95 | Pose difference |
|---|---|---|---|
| FK | 0 / 16.7 ms | 0.4–0.5 / 0.8–1.0 ms | |
| TF | 0 / 16.7 ms | 0.11–0.12 / 0.18 ms | ≤ 0.05 mm, ≤ 0.01° |

The data age is the same because both sources update from the same joint messages, about 48 Hz here. TF is faster to
look up and needs no URDF in the notebook, so the config uses `robot.tcp_source: tf`. FK is the fallback when TF is
missing. Stage 1b of the notebook re-measures both on every setup, for example on the real robot.

## Files

| Path | Role |
|---|---|
| `rosdeploy/frames.py` | RoboTwin ↔ ROS frames, gripper opening, step and workspace safety checks (numpy) |
| `rosdeploy/images.py` | decoding of raw, JPEG/PNG and Isaac's H.264 colour, and depth (16UC1 mm → m; 32FC1 m kept) |
| `rosdeploy/ros_io.py` | the ROS node: cameras, `/joint_states`, TCP by FK or TF, latency benchmark |
| `rosdeploy/motion.py` | controller switching, MoveIt through `move_group`'s actions (Python), Cartesian targets |
| `rosdeploy/entry.py` | frame-0 RGB-D capture in the entry model's format; predictor modes ssh, local and file |
| `rosdeploy/vla.py` | SmolVLA client: state and actions in the checkpoint's frame, mapped to `rail_link` |
| `rosdeploy/session.py` | the stages, each storing its output |
| `config/isaac_place_mug_cardbox.yaml` | topics, controllers, MoveIt, models, safety limits, skills |
| `check_deploy.py` | the same stages from the command line, with bounded options (`--dry-run`, `--ros`, `--motion`, `--entry`, `--vla`) |
| `notebooks/make_notebook.py` | writes the notebook |

MoveIt is called from Python through `move_group`'s actions (`/move_action` with plan-only goals, then
`/execute_trajectory`). `moveit_py` is not installed on this machine.

## Run (Isaac Sim)

1. **Isaac Sim.** Use a shell without system ROS:
   `unset PYTHONPATH AMENT_PREFIX_PATH; source ~/isaac_ros.sh; cd ~/Projects/cup_cardbox_isaac_sim; ~/isaacsim/python.sh scripts/run_simulation.py --task mug --seed 0`.
   It runs in `direct_force_g_compensation` mode, which is that project's default.
2. **ROS 2 control and MoveIt:**
   `source /opt/ros/humble/setup.bash; source ~/Projects/dual_arm_ws/install/local_setup.bash; ros2 launch prismatic_fr3_duo_moveit_config simulation.launch.py`
3. **SmolVLA server**, on the GPU server in `~/ws_tony/entry-VLA` (smolvla env):
   `~/miniconda3/envs/smolvla/bin/python scripts/smolvla/smolvla_policy_server.py --checkpoint runs/smolvla/place_mug_cardbox_wristhead_h16_s1000_seed0/checkpoint_001000 --device cuda:1 --port 6030`.
   On this machine, open a tunnel to it: `ssh -N -L 6030:localhost:6030 hierlab@10.154.19.84`.
4. **Entry model.** No setup is needed. With `entry.mode: ssh`, every prediction copies the frame-0 npz to the
   server, runs `scripts/entry_model/predict_robotwin_entry.py` in the entrytrain env, and copies the JSON back.
5. **Notebook.** In a shell with ROS and the workspace overlay sourced:
   `cd ~/Projects/entryVLA; jupyter lab ros_deploy/notebooks`.
   The system Python needs Jupyter first, which is not installed: `pip install --user jupyterlab ipykernel`.
6. **Without the notebook:**
   `python3 ros_deploy/check_deploy.py --ros --motion` (connection, cameras, TCP, controller switch, MoveIt,
   gripper and Cartesian checks), then `--entry` and `--vla`.

## Live check on Isaac Sim (2026-11-06)

I ran `check_deploy.py --ros --motion` for each arm and `--entry` once, with Isaac Sim (headless, mug seed 0) and
`simulation.launch.py` running. RViz did not start, because of a snap libpthread conflict; the rest of the stack ran.

- **Cameras.** The head and both wrist cameras decode at 640 × 480, including Isaac's H.264, with depth in metres.
  The focal lengths are 616.67 (head) and 390 (wrists), and the frame IDs match.
- **Controller switching.** Every switch between `<arm>_arm_controller` and `<arm>_cartesian_controller` succeeded.
- **MoveIt.** Planning and execution, and the gripper `close` and `open` states, all work.
- **Entry model.** It ran over ssh in 8 s, with 5 s of that inside the model. The 8 candidates lie at the mug, which
  is on the right, so the right arm was chosen. Rank 0 planned on the first try. Only the head view was used: the
  predictor rejected both wrist detections, since in the start pose the wrist cameras look back at the robot.
- **Not run.** The VLA phase (`--vla`, the notebook's stages 5–6), because no SmolVLA server was running.

The controllers track poorly in this setup. Neither problem is in this folder; both are in
`dual_arm_ws/.../ros2_controllers.yaml`.

- **Trajectory controller.** `<arm>_arm_controller` reports success while the arm still lags the plan by up to
  0.7 rad, and the arm catches up 2–4 s later. The controller has no goal or path tolerances, so it never flags the
  lag. `session.execute_entry` therefore measures the arrival error only after the arm settles, and warns above
  1 cm or 0.05 rad.
- **Cartesian controller.** `<arm>_cartesian_controller` does not hold its pose: it drifts about 11 mm in 2 s at a
  constant target, mostly upward, and 1 cm steps leave 10–26 mm errors. These controllers set no `dynamics` block,
  so they use crisp's default `use_gravity: true`. Isaac's `direct_force_g_compensation` mode also adds gravity, so
  gravity is compensated twice. `dual_arm_controller_wbc` sets `use_gravity: false`. Adding
  `dynamics: {use_gravity: false}` to `left/right_cartesian_controller` for the Isaac profile should remove the
  drift; that change has not been tested.

## Known limits and open choices

- **Gripper open width.** The SRDF `open` state is 0.035 m per finger, a 0.07 m opening. The policy was trained with
  0.08 m as open. The current checkpoint uses a continuous gripper state, so open reads as 0.125 instead of 0.
  A binary checkpoint would read it as closed. The handoff record warns about this. Setting the SRDF `open` state
  to 0.04 m per finger would match training.
- **Scene geometry.** The Isaac scene is placed relative to the rail as RoboTwin's is. With the Isaac project's
  `RAIL_HEIGHT_ABOVE_TABLE = None`, the table is 0.6 cm below the rail instead of RoboTwin's 1.5 cm, so objects sit
  about 9 mm higher than the models saw in training.
- **No termination.** The VLA phase always makes 20 queries. Safety stops (a step larger than 5 cm or 0.35 rad, or a
  target outside the workspace box) hold the measured pose and stop the loop.
- **Real robot.** Set `ros.use_sim_time: false` and the RealSense topics (raw `sensor_msgs/Image`, 16UC1 depth), and
  check the hand-eye TF. Real depth is unconfirmed.

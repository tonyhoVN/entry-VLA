# ROS 2 deployment: entry pose → MoveIt → SmolVLA

This folder runs the place_mug_cardbox pipeline of the RoboTwin deployment through ROS 2 controllers. It is tested
first on the Isaac Sim scene `~/Projects/cup_cardbox_isaac_sim` and then meant for the real fr3-duo, which has the
same ROS interfaces.

The skills run in order (S1 pick up the mug, then S2 insert it into the box). Only the operational-space
controllers `<arm>_cartesian_controller` (crisp WholeBodyController) move the arms, in both phases. They are
activated once when the session connects, and nothing switches afterwards. Every arm motion goes through one action
queue (a `hand_tcp` target in `rail_link` plus an optional gripper command) that is popped every 2 ms of sim time
(`execution.control_dt_s`, 500 Hz). Both phases are interpolated to that period; the VLA waypoints stay 0.06 s apart
(`execution.step_dt_s`, the demos' control period). Each skill has two phases:

1. **Free motion.** The entry-pose diffusion model predicts ranked entry poses from the live frame-0 RGB-D. MoveIt
   plans to them in rank order (planning only; MoveIt replaces RoboTwin's cuRobo here). The first plan found is
   resampled with cubic interpolation every 2 ms, each joint vector is turned into a `hand_tcp` target by forward
   kinematics, and the targets go into the queue.
2. **VLA phase, without a stop.** The SmolVLA client is connected when the session starts and the policy is reset
   before the entry motion, so nothing has to happen at the entry pose. The first query starts while the last 5
   entry targets (0.30 s) are still playing, which covers the policy's latency (about 0.25 s). The SmolVLA skill
   policy is queried 20 times. Each query returns 16 waypoints, 0.06 s apart; 8 of them are interpolated every 2 ms
   (cubic in position, slerp in rotation), each waypoint's gripper command on the first point of its segment. The gripper uses the MoveIt group `<arm>_hand` with the named states
   `open` and `close`. There is no termination check yet.

A worker thread pops the queue from connect to close, so the arm never waits for the Python side (planning, policy
queries). `execution.handoff: settle` restores a stop at the entry pose (see "Action queue").

Before 2026-11-07 the free motion was executed by `<arm>_arm_controller` (JointTrajectoryController), and the arm
stopped and settled at the entry pose before a switch to the Cartesian controller. The live results in the reference
part were measured with that design.

The guide below goes in order: install (step 1), create the scene (step 2), start the stack (step 3), test it
(step 4), then run the experiment (step 5). Reference material (frames, design choices, measured results, open
problems) follows the guide.

| Machine | Runs |
|---|---|
| Workstation (this machine, RTX 4090) | Isaac Sim, ros2_control + MoveIt, this folder's notebook and checks |
| GPU server `hierlab@10.154.19.84` (`~/ws_tony/entry-VLA`) | entry-pose model (called over ssh per prediction), SmolVLA policy server (port 6030) |

## Folder layout

| folder | contents |
|---|---|
| `rosdeploy/` | the library (session, ROS I/O, MoveIt, Cartesian queue, VLA client, entry model client, success check) |
| `scripts/` | runnable entry points: `check_deploy.py`, `run_episode.py`, `run_batch.py`, `record_video.py`, `tune_cartesian_gains.py`, and the notebook generators `make_notebook.py`, `make_bare_vla_notebook.py` |
| `notebooks/` | the notebooks only (`deploy_place_mug_cardbox.ipynb`, `deploy_bare_vla.ipynb`) |
| `config/` | YAML configs |
| `env/` | shell environments and installers (ROS env, Jupyter kernel, moveit_py) |

New runnable code goes into `scripts/` (run from the repo root, e.g. `python3 ros_deploy/scripts/run_batch.py`),
tests into the repo's `tests/` folder (`tests/test_ros_deploy.py`).

## Step 1: Install (once)

### 1.1 ROS 2 Humble, MoveIt and the MoveIt Python API

```bash
sudo apt install ros-humble-desktop ros-humble-moveit ros-humble-moveit-py
```

`ros-humble-moveit-py` is the MoveIt Python API used by default (`moveit.backend: moveit_py`). Without sudo,
`ros_deploy/env/install_moveit_py.sh` unpacks the same package into `~/.local/opt/ros_humble_extra`, and
`ros_deploy/env/ros_env.sh` picks it up. Without either, set `moveit.backend: action` in the config, which only needs
a running `move_group`.

### 1.2 The robot workspace `~/Projects/dual_arm_ws`

It holds the fr3-duo description, the MoveIt config `prismatic_fr3_duo_moveit_config` (SRDF, `ros2_controllers.yaml`,
`simulation.launch.py`) and the crisp Cartesian controllers. Build it with symlinks, so that config edits apply
without a rebuild:

```bash
cd ~/Projects/dual_arm_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
```

For the Isaac profile, `left/right_cartesian_controller` in `ros2_controllers.yaml` need
`dynamics: {use_gravity: false}`. Isaac's `direct_force_g_compensation` mode already adds gravity; with both, the arm
drifted upward by 11 mm in 2 s.

### 1.3 Isaac Sim

Isaac Sim 6.0.1 is installed at `~/isaacsim`. It uses its own Python 3.12 and must not see the system ROS
(Python 3.10). `~/isaac_ros.sh` prepares such a shell:

```bash
# ~/isaac_ros.sh
unset PYTHONPATH AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '^/opt/ros' | paste -sd:)
export isaac_sim_package_path=$HOME/isaacsim
export ROS_DISTRO=humble
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$isaac_sim_package_path/exts/isaacsim.ros2.core/humble/lib
```

Use this shell only for Isaac Sim. Every other terminal uses `ros_deploy/env/ros_env.sh` (step 3).

### 1.4 Notebook tools (system Python 3.10)

```bash
pip install --user jupyterlab ipykernel
pip install --user "matplotlib-inline==0.1.6"   # 0.2.x needs matplotlib >= 3.7; the system has 3.5.1
bash ros_deploy/env/install_ros_kernel.sh        # Jupyter kernel "ROS 2 Humble (ros_deploy)"
```

The kernel runs the system Python 3.10 after sourcing `ros_env.sh`, so it finds `rclpy` and `moveit` even when the
editor was not started from a ROS shell (the VS Code snap, for example). Select this kernel for the notebook; the
default "Python 3 (ipykernel)" kernel only works when Jupyter itself was started from a `ros_env.sh` shell.

Jupyter's `anyio` pytest plugin breaks the system pytest 6, so run the tests with `-p no:anyio` (step 4.1).

### 1.5 GPU server

- Passwordless ssh: `ssh hierlab@10.154.19.84 true` must succeed without a prompt.
- Conda envs `entrytrain` (entry model) and `smolvla` (policy server), and the repo at `~/ws_tony/entry-VLA`.
- Checkpoints (paths in `config/isaac_place_mug_cardbox.yaml`):
  - entry model `runs/entry_diffusion/robotwin_place_mug_cardbox_d1104_objf_noarm_full/last.pt`: the final weights of a
    6000-step run without early stopping (command in the config's `entry.model` comment; since 2026-11-07; config
    `configs/entry_model/robotwin_place_mug_cardbox_d1104_objf_noarm.yaml`). It predicts in the F2G-Pose object frame, so
    each prediction also runs F2G-Pose on the head view (weights in `ext/F2G-Pose/weights/`, RADIO in `ext/RADIO`);
  - SmolVLA `runs/smolvla/place_mug_cardbox_d1104_noarm_wristhead_bingrip_h16_s5000_seed0/checkpoint_005000` (since
    2026-11-07): binary gripper state, direction gripper action, prompt without the arm name.
  - Previous pair (until 2026-11-06): `runs/entry_diffusion/robotwin_place_mug_cardbox_s2gt/best.pt` and
    `runs/smolvla/place_mug_cardbox_wristhead_h16_s1000_seed0/checkpoint_001000` (continuous gripper state).

## Step 2: Create the Isaac scene (once, and after every robot URDF edit)

In the Isaac shell, from `~/Projects/cup_cardbox_isaac_sim` (details in that project's README):

```bash
source ~/isaac_ros.sh
cd ~/Projects/cup_cardbox_isaac_sim
scripts/fetch_robotwin_assets.sh                 # RoboTwin object meshes (~28 MB) from the lab server copy
~/isaacsim/python.sh env/robotwin_objects.py     # cup / mug URDFs from the GLBs
~/isaacsim/python.sh env/build_scene.py          # robot, table, lights, cameras -> assets/generated/cup_cardbox_scene.usda
```

`run_simulation.py` opens this pre-built stage. After editing `env/urdf/prismatic_fr3_duo_soft.urdf`, re-run
`build_scene.py`. The robot import is cached by a hash of the URDF's content, so it must print
`Imported soft-gripper dual-FR3 asset`. If it prints `Using cached robot asset`, the URDF was not re-read. Lights,
gripper colour and object placement are applied at every start and need no rebuild.

## Step 3: Start the stack

Four terminals, started in this order:

| | Terminal | Command |
|---|---|---|
| A | Isaac Sim (Isaac shell) | `source ~/isaac_ros.sh; cd ~/Projects/cup_cardbox_isaac_sim; ~/isaacsim/python.sh scripts/run_simulation.py --task mug --seed 0` (add `--headless` without a display) |
| B | ros2_control + MoveIt | `source /opt/ros/humble/setup.bash; source ~/Projects/dual_arm_ws/install/local_setup.bash; ros2 launch prismatic_fr3_duo_moveit_config simulation.launch.py` |
| C | SmolVLA server (only for the VLA phase) | on the server, in tmux `train_VLA_tony`: `cd ~/ws_tony/entry-VLA; ~/miniconda3/envs/smolvla/bin/python scripts/smolvla/smolvla_policy_server.py --checkpoint runs/smolvla/place_mug_cardbox_d1104_noarm_wristhead_bingrip_h16_s5000_seed0/checkpoint_005000 --device cuda:1 --port 6030`; on this machine: `ssh -N -L 6030:localhost:6030 hierlab@10.154.19.84` |
| D | checks and notebook | `cd ~/Projects/entryVLA; source ros_deploy/env/ros_env.sh` |

Before going on, check in terminal D that all controllers are loaded:

```bash
ros2 control list_controllers
```

After the launch, `left/right_arm_controller` are active and `left/right_cartesian_controller` must be listed (as
inactive). The session's `connect()` swaps them in one STRICT switch, with the measured TCP as the first target. In
one launch on 2026-11-06, the spawner of the inactive controllers timed out and died. Load them by hand if so:

```bash
ros2 run controller_manager spawner dual_arm_controller base_controller left_cartesian_controller right_cartesian_controller --inactive
```

The entry model needs no terminal. With `entry.mode: ssh`, every prediction copies the frame-0 npz to the server,
runs `scripts/entry_model/predict_robotwin_entry.py` in the `entrytrain` env (GPU 1), and copies the JSON back.

## Step 4: Test

### 4.1 Offline (no simulator)

```bash
python3 -m pytest -p no:anyio tests/test_ros_deploy.py        # frames, decoding, safety, client checks
python3 ros_deploy/scripts/check_deploy.py --dry-run                   # config only
```

### 4.2 Live, bounded (`check_deploy.py`, terminal D)

Every live run starts with the `--ros` stages, and each further flag adds its stage. Every run writes its records to
`runs/ros_deploy/<timestamp>/`.

```bash
python3 ros_deploy/scripts/check_deploy.py --ros --motion --arm left
python3 ros_deploy/scripts/check_deploy.py --ros --motion --arm right
python3 ros_deploy/scripts/check_deploy.py --entry          # one entry prediction + planning of its candidates (no motion)
python3 ros_deploy/scripts/check_deploy.py --vla            # entry, MoveIt to it, handoff, ONE policy query (needs terminal C)
```

| Flag | What it checks | Record |
|---|---|---|
| `--ros` | connection and Cartesian controller activation, cameras, joint states, TCP (FK vs TF), joint motion while holding still, frame-0 RGB-D | `connect`, `observe`, `tcp_benchmark`, `hold_check`, `frame0` |
| `--motion` | MoveIt 5 cm offset and back through the queue (interpolation, FK, step sizes, tracking error at the queue's end, arrival after settling), hold after motion, gripper close / open, Cartesian steps and hold | `motion_check` |
| `--entry` | entry prediction over ssh, MoveIt planning of the candidates | `entry_S1`, `plan_S1` |
| `--vla` | the above, plus the entry motion and one policy query without a stop (`run_skill` with 1 query) | `prepare_S1`, `run_S1`, `vla_S1_000.npz` |

Compare with these values, measured on 2026-11-06 with joint friction 0.2 in the Isaac URDF (Isaac, mug seed 0;
runs `20261106_115738`, `20261106_121928`, `20261106_120818`). They were measured with the earlier design (trajectory
controller for free motion), so the MoveIt rows are not yet values for the queue:

| Check | Expected |
|---|---|
| Cameras | 3 × 640 × 480, depth valid (head 100 %, wrists about 88 %) |
| TCP lookup, TF vs FK | about 0.15 vs 0.7 ms, poses identical |
| Joint 6 peak-to-peak while holding | 0.12 rad (left), 0.16 rad (right); joint 7 up to 0.04 rad, the others < 0.025 rad |
| MoveIt arrival error after settling | 10–20 mm |
| Gripper close / open | 0.000 / 0.070 m |
| Cartesian hold drift over 2 s | ≤ 3.2 mm |
| Entry prediction | about 8 s; 8 candidates at the mug; the arm on the mug's side |

With joint friction 0.05 on all 15 joints (left arm, run `20261106_130100`; `physxJoint:jointFriction = 0.05`
confirmed in the imported robot USD), the Cartesian hold drift grew to (11.6, 27.5, 27.2) mm in 2 s, and the MoveIt
arrival error was 26 / 19 mm. At start-up, all joints were still (0.000 rad peak-to-peak). The joint-6 oscillation
appears only after motion, so `--motion` now repeats the hold measurement after the MoveIt moves
(`hold_after_motion` in `motion_check.json`). Franka's `fr3/dynamics.yaml` uses 0.05 (joints 1–4) and 0.01
(joints 5–7).

## Step 5: Run the experiment

One experiment is one episode: one scene (`--task mug --seed N` in terminal A), S1 then S2. Start terminals A–D,
then open the notebook in terminal D:

```bash
jupyter lab ros_deploy/notebooks/deploy_place_mug_cardbox.ipynb
```

Or open it in VS Code and select the kernel **ROS 2 Humble (ros_deploy)** (step 1.4); the notebook names this kernel
in its metadata, so `nbconvert` below uses it too.

Run the cells in order. Each stage is one cell and shows its output:

| Stage | Cell | Shows |
|---|---|---|
| 0 | `s.connect()` | Cartesian controllers activated for both arms, URDF source, SRDF states, MoveIt backend |
| 1 | `s.observe()`, `s.benchmark_tcp()` | camera images and depth, TCPs, gripper openings, TCP source timing |
| 2 | `s.frame0()` | frame-0 RGB-D in the entry model's format, top view of the back-projected points |
| 3 | `s.predict_entry(0)`, `s.plot_entry()` | ranked entry candidates for S1 and the chosen arm; figure (RoboTwin world): 3D egocentric scene with the object points highlighted, the object's box and the candidates; top and side view of the object points and candidates; the selected candidate red, the others grey. The cloud is the model's input when the predictor saved it (`object_points_world`, from the server script after this change), otherwise an approximation from the frame-0 depth in the detector boxes |
| 4 | `s.plan_entry()` | the planned (coarse) joint trajectory, rejected candidates; the entry figure with the planned candidate in red |
| 4b | `s.prepare_entry()` | MoveIt knots vs the cubic resampling, the entry targets, largest step, plan end vs goal; entry frame; policy reset; gripper-width warning (no motion) |
| 5 | `s.run_skill()` | entry motion and 20 policy queries without a stop: per query latency, steps during the query, the waypoint it started from, tracking error, starved time (the arm waited); entry error at the first query; a safety stop ends it and is recorded |
| 6 | `s.end_vla()`, `s.lift()` | hold the measured pose (no switch); lift: MoveIt plan through the queue |
| debug | `s.execute_entry()`, `s.vla_query()`, `s.vla_execute()`, `s.vla_run()` | step by step instead of stage 5; these stop between steps |
| S2 | stages 3–6 with `skill_idx=1` | insertion into the box, same arm and same frame 0 |
| end | `s.ready()`, `s.close()` | both arms to `ready` at the same time; the emergency cell `s.stop()` empties the queue and holds both arms |

**One session at a time.** The policy server serves one client at a time, and each session also runs a ROS node and
the queue worker. Re-running the setup cell closes the previous session first. Shut down notebook kernels you no
longer use (VS Code: "Restart"/"Shut down" kernel; or `ps aux | grep ipykernel` and `kill <pid>`). If another client
still holds the server, `s.connect()` raises `TimeoutError: ... serves one client at a time` after
`vla.connect_timeout_s` (10 s); before 2026-11-07 it hung instead.

To run the whole notebook without the browser and keep its outputs:

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=400 \
  --output-dir runs/ros_deploy/notebook_run_<date> --output deploy_place_mug_cardbox_executed \
  ros_deploy/notebooks/deploy_place_mug_cardbox.ipynb
```

**Records.** The session folder `runs/ros_deploy/<timestamp>/` holds one JSON per stage, the frame-0 npz, the entry
predictions, and one npz per VLA query (`vla_<skill>_<k>.npz`: actions, state, targets, the wrist and head images).
There is no automatic success check yet. Judge S1 from the opening after the lift in `vla_S1.json`, and from the
images. Report every episode with its seed, including planning failures (`plan_<skill>.json` keeps the rejected
candidates) and safety stops.

**Shut down.** Close the notebook session (`s.close()`), stop terminals A and B, and stop the policy server window on
the GPU server so GPU 1 is free.

### Real robot

Copy the config and change:
- `ros.use_sim_time: false`;
- the camera topics (RealSense: raw `sensor_msgs/Image`, `16UC1` depth in mm);
- `moveit.moveit_py.controllers_file: config/moveit_controllers_real.yaml`;
- null for the two Isaac tolerance overrides (`allowed_start_tolerance`, `allowed_execution_duration_scaling`; they
  now affect only the hand executions).

Check the hand-eye TF before the first run. Real depth is unconfirmed.

---

# Reference

## Frames

| Side | Base frame | End-effector frame | Used by |
|---|---|---|---|
| ROS | `rail_link` | `<arm>_fr3_hand_tcp` (0.1716 m below the hand, since 2026-11-07; was 0.195) | MoveIt goals, Cartesian controller targets |
| Models | RoboTwin world W | RoboTwin TCP | entry-pose model, SmolVLA state and actions |

- `T_W_rail` is RoboTwin's `robot_pose` for fr3-duo-soft: position (0, −0.475, 0.755) with a yaw of +90°.
- `T_handtcp_rttcp` is fixed. The RoboTwin TCP sits gripper_bias = 0.1716 m below the hand, with its x axis along
  the approach (`hand_tcp` z). This was measured from demo 0 of place_mug_cardbox by comparing URDF forward kinematics
  with RoboTwin's recorded pose; at frame 0 it matches to within 0.2 mm for both arms (`tests/test_ros_deploy.py`).
- Since 2026-11-07 the ROS `hand_tcp` is at 0.1716 m too (`tcp_xyz` in
  `dual_arm_ws/src/prismatic_fr3_duo_description/config/prismatic_fr3_duo.yaml`, the generated URDF, and the Isaac
  copy), so the two frames share their origin and `T_handtcp_rttcp` is a pure rotation (offset 0; before, 0.0234 m).
  The RoboTwin TCP that the models receive and command is unchanged (checked: 0 µm over 42 poses). RoboTwin's own
  URDF (`configs/robots/prismatic_fr3_duo_soft.urdf`) keeps 0.195, because its wrist cameras are mounted on that
  frame.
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

## Action queue: one controller for both phases

The Cartesian controller tracks one `hand_tcp` pose target at a time. Both phases produce such targets every
`execution.control_dt_s` = 2 ms (500 Hz), and one worker thread sends them (`rosdeploy/action_queue.py`). Two periods
are involved: `step_dt_s` = 0.06 s is the spacing of the VLA waypoints (the control period of the RoboTwin demos,
so the policy's motion keeps its trained speed); `control_dt_s` is the spacing of the points sent to the controller.

1. **Free motion: plan → fine joint path → targets.** MoveIt returns a coarse, time-parameterised joint trajectory
   (positions and velocities at a few knots). Each segment between two knots is replaced by the cubic polynomial that
   matches the positions and velocities at both ends (cubic Hermite interpolation; without velocities, finite
   differences with zero velocity at the start and goal). It is sampled every 2 ms and at the plan's final time, so
   the last target is the goal itself. Forward kinematics with the URDF from `/robot_description` (the model the
   controllers use) turns each joint vector into a `hand_tcp` pose in `rail_link` (0.24 ms per point, so about
   0.6 s for a 5 s plan, spent before the motion starts). The other joints keep their measured values. The plan's
   speed (`moveit.velocity_scaling`) sets the speed of the path.
2. **VLA phase: waypoints → fine pose path.** The waypoints are the knots of a pose trajectory sampled every 2 ms:
   a cubic in position (Catmull-Rom tangents) and slerp in rotation per segment. It starts at the target being sent
   at that moment, with its current velocity, so the motion has no kink where a chunk takes over. Each waypoint's
   gripper command sits on the first point of its segment.
3. **Popping.** The worker runs from `connect()` to `close()`. When a point is due (node time = sim time on Isaac)
   it sends the head of each arm's queue, so both arms can move together (used by `ready`). Isaac's `/clock` moves
   in physics steps (1/200 s), so 2–3 points fall due at once; they are popped together and only the newest is sent.
   The trajectory keeps its timing and nothing is sent in bursts, but on Isaac the effective rate is the physics
   rate (200 Hz). On the real robot (wall clock) the 500 Hz holds, up to Python's thread jitter. When the queue is
   empty, the controller keeps the last target. A gripper command goes to MoveIt only when it changes, from a
   separate thread. Any failure inside the worker holds both arms and is raised in the notebook cell.
4. **From free motion to the VLA phase, and between chunks.** A policy query takes about 0.25 s. Each query starts
   when `prefetch_steps` × `step_dt_s` (5 × 0.06 = 0.30 s) of motion is still queued. The policy predicts from what
   it observed, so its waypoint j is due (j + 1) × `step_dt_s` after the observation. When the chunk arrives, `e`
   seconds have run, so it is used from waypoint k = ⌊e / `step_dt_s`⌋ (the next one if waypoint k is due in less
   than half a step, so the first segment never shrinks to a jump), and it replaces whatever is still queued: for
   the first query the last few entry targets (about 50 ms of motion at the end of the plan, where the arm is almost
   stopped), later the rest of the previous chunk. Because the first observation is taken before the arm reaches the
   entry pose, the policy may steer it back by a little (about 1–2 cm at velocity scaling 0.2); the record gives the
   arm's distance to the entry pose at the first query.

   The policy's entry frame is the commanded entry pose (the last entry target). A due point that finds the queue
   empty during `run_skill` counts as starved time (`starved_s`); 0 means no gap from the start of the entry motion
   to the end of the last chunk.
5. **Safety.** The limits `safety.max_step_m` (5 cm) and `max_step_rad` (0.35 rad) are per `step_dt_s`. They are
   checked (a) on the VLA waypoints and on the fine free-motion path before anything is queued (for the 2 ms points
   scaled by 2 ms / 60 ms × `interp_margin` = 2), and (b) on every sent target, scaled by the time since that arm's
   previous target (merged points get the time they cover), at most the full limit. Every target must lie inside the
   workspace box. A failed check holds both arms at their measured pose, clears the queue, and blocks new targets
   until the session has seen the error. `s.prepare_entry()` reports the largest motion per `step_dt_s` and the top
   speed of the entry path before anything moves.

**Evaluation protocol.** The project's evaluation rules ask for "stop, settle, flush queues, reset policy history"
after arrival. `execution.handoff: continuous` (the default here, for smooth execution) does not stop: the policy is
reset before the entry motion and first sees the arm while it is still finishing it. `execution.handoff: settle`
follows the protocol: the queue drains, the arm settles, the camera and joint queues are flushed, the entry frame is
re-measured and the policy is reset before the first query. Report which mode a result used.
4. **Safety.** Every target is checked against the previous one (the first against the measured TCP): at most
   `safety.max_step_m` (5 cm) and `max_step_rad` (0.35 rad), inside the workspace box. A failed check holds every
   moving arm at its measured pose and clears the queue. `s.prepare_entry()` reports the largest step before anything
   moves.

The Cartesian controller tracks only the TCP. The 7-DoF arm's elbow (its null space) is not commanded, so it can
differ from the configuration MoveIt planned, and MoveIt's collision check holds only approximately for the links
between the base and the hand.

## MoveIt from Python

MoveIt only **plans** the arm motions; the action queue executes them. MoveIt still executes the hand groups (`open`
/ `close`) through `<arm>_hand_controller`. `moveit.backend` selects one of two Python clients with the same
interface (plan to a pose or joint goal, named states):

- **`moveit_py`** (default): the MoveIt Python API. MoveItCpp runs inside this process with the URDF and SRDF that
  `move_group` publishes, plus the config package's kinematics, joint limits, OMPL pipeline and controller list.
- **`action`**: plain rclpy clients of `move_group`'s `/move_action` (plan only; the hands through plan-and-execute
  goals).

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

For Isaac only, the config raises MoveIt's start tolerance to 0.2 rad and its execution-time scaling to 3.0. With the
package values (0.1 rad, 1.2), the wrist oscillation aborted 2 of 7 arm executions under the earlier design, and the
0.30 m lift after S1 was cancelled as TIMED_OUT. They now affect only the hand executions.

## Files

| Path | Role |
|---|---|
| `rosdeploy/frames.py` | RoboTwin ↔ ROS frames, gripper opening, step and workspace safety checks (numpy) |
| `rosdeploy/images.py` | decoding of raw, JPEG/PNG and Isaac's H.264 colour, and depth (16UC1 mm → m; 32FC1 m kept) |
| `rosdeploy/ros_io.py` | the ROS node: cameras, `/joint_states`, TCP by FK or TF, latency benchmark |
| `rosdeploy/motion.py` | Cartesian controller activation, MoveIt planning (`moveit_py` or `action`) and hand execution, Cartesian targets |
| `rosdeploy/action_queue.py` | the action queue and its pop loop, cubic resampling of MoveIt plans, FK to `hand_tcp` targets (numpy, tested offline) |
| `rosdeploy/entry.py` | frame-0 RGB-D capture in the entry model's format; predictor modes ssh, local and file |
| `rosdeploy/vla.py` | SmolVLA client: state and actions in the checkpoint's frame, mapped to `rail_link` |
| `rosdeploy/session.py` | the stages, each storing its output |
| `config/isaac_place_mug_cardbox.yaml` | topics, controllers, MoveIt, models, safety limits, skills |
| `check_deploy.py` | the same stages from the command line, with bounded options (`--dry-run`, `--ros`, `--motion`, `--entry`, `--vla`) |
| `notebooks/make_notebook.py` | writes the notebook (`python3 ros_deploy/scripts/make_notebook.py`) |
| `env/install_moveit_py.sh` | installs `moveit_py` without sudo |
| `env/ros_env.sh` | the shell for the notebook and `check_deploy.py`: ROS 2, `dual_arm_ws`, `moveit_py` |

## Installed on this machine (2026-11-06)

| Package | How | Undo |
|---|---|---|
| `ros-humble-moveit-py` 2.5.10 | `sudo apt install ros-humble-moveit-py` (by the user). Before that, `env/install_moveit_py.sh` had unpacked the same .deb into `~/.local/opt/ros_humble_extra`; that copy is removed. | `sudo apt remove ros-humble-moveit-py` |
| `jupyterlab` 4.6.6, `ipykernel` 7.3.0 | `pip install --user` (by the user) | `pip uninstall jupyterlab ipykernel` |
| Jupyter kernel `ros2-humble-deploy` | `bash ros_deploy/env/install_ros_kernel.sh` (writes `~/.local/share/jupyter/kernels/ros2-humble-deploy/kernel.json`) | `jupyter kernelspec uninstall -y ros2-humble-deploy` |
| `matplotlib-inline` 0.1.6 (was 0.2.2) | `pip install --user "matplotlib-inline==0.1.6"`. Version 0.2.2 calls `rcParams._get`, which the system matplotlib 3.5.1 lacks, so `import matplotlib.pyplot` failed in the kernel. | `pip install --user -U matplotlib-inline` (needs matplotlib ≥ 3.7) |
| `trimesh` 4.4.9 (2026-11-18) | `python3 -m pip install --user --no-deps trimesh==4.4.9` (system Python 3.10), for the arm tint of `scripts/phase_split/rosbag_real_episode.py --arm-masks` | `python3 -m pip uninstall trimesh` |

## Live check on Isaac Sim (2026-11-06, earlier design: trajectory controller for free motion)

Isaac Sim ran headless (mug, seed 0) with `simulation.launch.py`, the `moveit_py` backend and the SmolVLA server,
with joint friction 0.2. The whole notebook ran once (one episode, S1 then S2). The executed notebook is
`runs/ros_deploy/notebook_run_20261106/deploy_place_mug_cardbox_executed.ipynb`, and its records are in
`runs/ros_deploy/20261106_120818/`. These are mechanism checks of one episode, not success rates.

| Stage | Result |
|---|---|
| Observation | 3 cameras at 640 × 480 (H.264 decoded), depth in metres, both openings 0.07 m |
| Entry S1 (ssh) | 7.9 s; right arm (mug centroid on the right); 8 candidates at the mug |
| Plan + execute S1 | rank 0 planned in 21 ms; arrival after settling 11.5 mm / 3.2° (warning above 10 mm) |
| Handoff | controller switch OK; policy latency 0.24–0.29 s per query |
| VLA S1 | closed on the mug rim (query 6), lifted it, the mug slipped out (opening 0.009 → 0 m, query 13); safety stop at query 15 (target step 5.6 cm > 5 cm) |
| Lift S1 | TIMED_OUT (fixed afterwards) |
| Entry S2 | 7.8 s; ranks 0–2 found no plan in 5 s each, rank 3 planned (rejections are in `plan_S2.json`) |
| VLA S2 | ran without the mug; safety stop at query 5 (6.3 cm step) |
| `ready` | rejected (fixed afterwards) |

Fixes made after that episode and checked live, but not in a new full episode:

- `ready` moves each arm with its own trajectory controller. The two-arm trajectory went to `dual_arm_controller`,
  which the bringup leaves inactive.
- `vla_run` records a safety stop and ends the loop instead of raising, so the next cells still run.
- The SmolVLA client reads replies from a numpy 2 server (`numpy._core` → `numpy.core`).
- The Isaac-only MoveIt tolerance overrides (see "MoveIt from Python"). With them, the 0.30 m lift and its return both
  succeeded.

`check_deploy.py --ros --motion` was re-run by the user with the apt `moveit_py` (`runs/ros_deploy/20261106_121928`).
All checks passed, with the values in the table of step 4.2.

## Open problems

These limit what the Isaac runs can show about the method; none is in this folder.

- **Wrist oscillation under the trajectory controller** (earlier design; the arms no longer use it). Joint 6 of both arms oscillated 0.12–0.16 rad peak-to-peak
  while holding a pose. Isaac's physics runs at 60 Hz (`PHYSICS_DT = 1/60`) and the effort-mode PD (p 250, d 10) is
  closed over ROS at that rate, so delay is the likely cause. This produces the 1–2 cm arrival errors. Possible fixes
  are a faster physics step or lower wrist gains. Neither has been tried. The joint friction change to 0.02 has not
  been measured yet.
- **The mug renders black in Isaac.** The instruction and the training images show a beige mug, which is a visual
  domain gap for the VLA (`cup_cardbox_isaac_sim`, mug material).
- **Grasp slip.** In both episodes the policy grasped the mug by its rim and lost it during the lift. Whether this
  comes from the policy, the soft-finger contact or the mug's mass and friction in Isaac is not known. URDF joint
  friction does not affect it; the contact side does: the finger-pad and mug materials, the mug's mass, and
  the grip force. Since 2026-11-06 (cup_cardbox_isaac_sim 3a289a5) the cup/mug and box use friction 1.0 / 0.8 and
  the fingers 1.5 / 1.2 (was 0.5 everywhere), and the cup/mug weighs 70 g (1da3463; density gave 148–425 g for the mugs), set in `cup_cardbox_isaac_sim/env/config.py` and applied when the
  simulation starts; not yet tested live. The grip force is still weak on a thin rim (finger position drive,
  1000 N/m towards 0 m: about 3 N per finger at 3 mm); see that repo's README, "Contact friction".
- **Gripper open width.** The SRDF `open` state is 0.035 m per finger, a 0.07 m opening. The policy was trained with
  0.08 m as open. The current checkpoint uses a continuous gripper state, so open reads as 0.125 instead of 0.
  A binary checkpoint would read it as closed. Setting the SRDF `open` state to 0.04 m per finger would match.
- **Scene geometry.** With the Isaac project's `RAIL_HEIGHT_ABOVE_TABLE = None`, the table is 0.6 cm below the rail
  instead of RoboTwin's 1.5 cm, so objects sit about 9 mm higher than in training.
- **No termination.** The VLA phase always makes 20 queries, unless a safety stop ends it earlier.

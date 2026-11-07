#!/usr/bin/env python3
"""Writes deploy_place_mug_cardbox.ipynb (kept as code so the notebook diff stays reviewable):
  python3 ros_deploy/notebooks/make_notebook.py
"""

import os

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# place_mug_cardbox on ROS 2: entry pose -> MoveIt -> SmolVLA (Isaac Sim first)

Each stage is one cell with its output. Only stage 6c runs continuously. Every stage also writes a JSON record to the
session folder (`s.out`).

**Before running**, start each of these in its own terminal:

| | terminal | command |
|---|---|---|
| A | Isaac Sim (no system ROS in this shell) | `unset PYTHONPATH AMENT_PREFIX_PATH; source ~/isaac_ros.sh; cd ~/Projects/cup_cardbox_isaac_sim; ~/isaacsim/python.sh scripts/run_simulation.py --task mug --seed 0` |
| B | ros2_control + MoveIt | `source /opt/ros/humble/setup.bash; source ~/Projects/dual_arm_ws/install/local_setup.bash; ros2 launch prismatic_fr3_duo_moveit_config simulation.launch.py` |
| C | SmolVLA server (GPU server, smolvla env) + tunnel | on the server: `scripts/smolvla/smolvla_policy_server.py ...` (see ros_deploy/README.md); here: `ssh -N -L 6030:localhost:6030 hierlab@10.154.19.84` |
| D | this notebook (ROS + dual_arm_ws + moveit_py) | `cd ~/Projects/entryVLA; source ros_deploy/env/ros_env.sh; jupyter lab ros_deploy/notebooks` |

**Frames.** ROS commands are `<arm>_fr3_hand_tcp` in `rail_link`. The entry model and the VLA work in the RoboTwin
world and the RoboTwin TCP. `rosdeploy.frames.FrameMap` converts between the two.

**Control.** Only the operational-space controllers `<arm>_cartesian_controller` move the arms, in both phases. They
are activated once in stage 0 and never switched. Every motion goes through one action queue (hand_tcp target +
gripper command) that is popped every `execution.step_dt_s` (0.06 s of sim time):
- free motion: MoveIt plans a coarse joint trajectory, which is resampled with cubic interpolation every `step_dt_s`
  and turned into hand_tcp targets by forward kinematics;
- VLA phase: the predicted waypoints go into the queue as they are (they are already `step_dt_s` apart).

**Emergency.** The second-to-last cell (`s.stop()`) empties the queue and holds both arms at their measured pose."""),
    code("""# setup: repo paths, config, session (no ROS calls yet)
import os, sys, json
import numpy as np
import matplotlib.pyplot as plt
REPO = os.path.expanduser("~/Projects/entryVLA")
os.chdir(REPO)
sys.path[:0] = [os.path.join(REPO, "ros_deploy"), os.path.join(REPO, "src")]
from rosdeploy.session import DeploySession
CONFIG = "ros_deploy/config/isaac_place_mug_cardbox.yaml"
s = DeploySession(CONFIG)
print("session folder:", s.out)
print("skills:", [(k["id"], k["skill"], k["arm"]) for k in s.cfg["skills"]], "| entry mode:", s.cfg["entry"]["mode"])"""),
    md("## Stage 0: connect\nThis cell creates the ROS node and clients, waits for `/joint_states`, the URDF and MoveIt, then activates both arms' Cartesian controllers (one STRICT switch that also deactivates `<arm>_arm_controller`). Each arm first gets its measured TCP as the target, so nothing moves."),
    code("""s.connect()"""),
    md("""## Stage 1: observation
Cameras (RGB + aligned depth + K), the TCP of both arms and the gripper opening from `/joint_states`.
`n_rgb_undecoded` counts H.264 packets that arrived before the first key frame, so it is normal for it to be non-zero."""),
    code("""obs = s.observe()
print(json.dumps({k: v for k, v in obs.items() if k != "cameras"}, indent=1, default=str))
names = list(s.cfg["cameras"])
fig, ax = plt.subplots(2, len(names), figsize=(4 * len(names), 6))
for i, k in enumerate(names):
    c = s.io.camera(k)
    ax[0, i].imshow(c.rgb); ax[0, i].set_title(f"{k} rgb")
    if c.depth is not None:
        ax[1, i].imshow(np.where(c.valid, c.depth, np.nan), cmap="viridis"); ax[1, i].set_title(f"{k} depth (m)")
    for a in ax[:, i]: a.axis("off")
plt.tight_layout(); plt.show()
for k, v in obs["cameras"].items(): print(k, v)"""),
    md("""### Stage 1b: TCP source (FK vs TF)
- **fk** runs forward kinematics on the newest `/joint_states`. Its age is the joint message's age.
- **tf** waits for `robot_state_publisher` to turn the same message into `/tf`.

On Isaac (2026-11-06) both had the same data age and tf was faster to look up (0.12 vs 0.5 ms), so the config
uses `robot.tcp_source: tf`. Re-check this on each new setup (for example the real robot)."""),
    code("""bench = s.benchmark_tcp("left", n=200)
for k in ("fk", "tf"): print(k, {m: round(v, 3) for m, v in bench[k].items()})
print("fk vs tf:", bench["fk_vs_tf"])"""),
    md("""## Stage 2: frame-0 RGB-D
The newest RGB-D of the head and both wrist cameras, saved in the entry model's input format. Camera poses are
`T_WC = T_W_rail · T_rail_C`, with `T_rail_C` from TF. The plot shows a top view of the back-projected points in the
RoboTwin world; the table and the objects should be in one place in every view."""),
    code("""f0 = s.frame0(); print(json.dumps(f0, indent=1, default=str))
from rosdeploy.entry import back_project
plt.figure(figsize=(6, 6))
for cam, col in zip(f0["cameras"], ("tab:blue", "tab:orange", "tab:green")):
    P = back_project(s.frame0_arrays, cam, stride=6)
    P = P[(P[:, 2] > 0.70) & (P[:, 2] < 1.1)]            # around the RoboTwin tabletop (z 0.74)
    plt.scatter(P[:, 0], P[:, 1], s=0.3, c=col, label=cam)
plt.gca().set_aspect("equal"); plt.xlabel("RoboTwin x (m, robot's right)"); plt.ylabel("RoboTwin y (m, forward)")
plt.legend(markerscale=10); plt.title("frame 0, top view, RoboTwin world"); plt.show()"""),
    md("""## Stage 3: entry prediction (skill S1: pick up the mug)
The entry-pose diffusion model runs on the live frame 0 (`entry.mode`: ssh to the GPU server, local, or file for
debugging). With `arm: auto`, the arm is picked from the side of the object centroid (RoboTwin world x > 0 means the
right arm). Candidates are ranked by medoid score."""),
    code("""ent = s.predict_entry(skill_idx=0)
print({k: ent[k] for k in ("skill", "arm", "source", "centroid_world", "n_object_points", "wall_s")})
for c in ent["candidates"]:
    print(c["rank"], "hand_tcp rail", np.round(c["hand_tcp_rail_xyz"], 3), "| RoboTwin TCP W", np.round(c["rt_tcp_W_xyz"], 3))"""),
    md("## Stage 4: free motion with MoveIt\nThis cell plans the candidates in rank order and keeps the first plan that succeeds. Rejected candidates stay in the record. Planning uses the MoveIt Python API (`moveit.backend: moveit_py`): IK seeded with the current joints gives the nearest arm configuration, which becomes a joint goal for OMPL. MoveIt only plans; it never executes arm motions."),
    code("""pl = s.plan_entry(); print(json.dumps(pl, indent=1))
if s.plan is not None:
    jt = s.plan["trajectory"].joint_trajectory
    t = [p.time_from_start.sec + 1e-9 * p.time_from_start.nanosec for p in jt.points]
    plt.plot(t, [p.positions for p in jt.points]); plt.legend(jt.joint_names, fontsize=7); plt.xlabel("s"); plt.ylabel("rad")
    plt.title("planned joint trajectory"); plt.show()"""),
    md("""### Stage 4b: plan -> queue (no motion)
The coarse plan is resampled with cubic Hermite interpolation (MoveIt's positions and velocities at each knot) every
`step_dt_s`, and each joint vector becomes a hand_tcp target in `rail_link` by forward kinematics (the URDF from
`/robot_description`). The record gives the largest step between targets (the safety check allows `max_step_m`) and
how far the plan's last point is from the candidate pose."""),
    code("""prep = s.prepare_entry(); print(json.dumps(prep, indent=1))
P = s.prep
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(P["t_coarse"], P["q_coarse"], "o", ms=4); ax[0].set_prop_cycle(None); ax[0].plot(P["t"], P["q"], "-")
ax[0].set_xlabel("s"); ax[0].set_ylabel("rad"); ax[0].set_title("joints: MoveIt knots (o), cubic every step_dt_s (-)")
xyz = P["poses"][:, :3, 3]
for i, lab in enumerate("xyz"): ax[1].plot(P["t"], xyz[:, i], ".-", ms=3, label=lab)
ax[1].legend(); ax[1].set_xlabel("s"); ax[1].set_ylabel("m"); ax[1].set_title("queued hand_tcp targets (rail_link)")
plt.show()"""),
    md("### Stage 4c: execute\nThe queue is popped every `step_dt_s` through the Cartesian controller. The cell then waits for the arm to settle and measures the arrival error against the candidate pose."),
    code("""s.execute_entry()"""),
    md("""## Stage 5: handoff, planner to VLA
This cell does the following, in order:
1. Waits until the arm stops and settles, then flushes the camera and joint queues and empties the action queue.
2. Checks that the arm's Cartesian controller is still active (there is no switch) and sends the measured pose as the
   target.
3. Records the entry TCP, which is the frame of the VLA's entry-frame actions.
4. Resets the policy history.

A warning appears if the open gripper is narrower than the training's 0.08 m (the SRDF `open` state is 0.07 m)."""),
    code("""s.handoff()"""),
    md("### Stage 6a: one VLA query (no motion)\nThe chunk of 16 targets (hand_tcp, rail_link) against the measured TCP, the gripper predictions, and the two images the policy saw."),
    code("""ch = s.vla_query()
T_now = s.io.tcp(s.arm); P = ch["T_rail_handtcp"][:, :3, 3]
fig, ax = plt.subplots(1, 4, figsize=(18, 4))
for i, lab in enumerate("xyz"):
    ax[0].plot((P[:, i] - T_now[i, 3]) * 1000, label=f"d{lab}")
ax[0].axvline(s.cfg["execution"]["n_action_steps"] - 0.5, ls="--", c="k"); ax[0].legend(); ax[0].set_title("target - now (mm), rail")
ax[1].plot(ch["actions"][:, 9], "o-"); ax[1].axhline(s.cfg["vla"]["gripper_threshold"], c="r"); ax[1].set_title("gripper pred (>thr = close)")
ax[2].imshow(ch["obs"]["wrist"]); ax[2].set_title("wrist"); ax[3].imshow(ch["obs"]["head"]); ax[3].set_title("head")
for a in ax[2:]: a.axis("off")
plt.show(); print("latency", round(ch["latency_s"], 3), "s; state", np.round(ch["state"], 3))"""),
    md("### Stage 6b: execute that chunk\nThe first `n_action_steps` waypoints go into the action queue as they are (no interpolation), each with its open/close command, and are popped one every `step_dt_s` with a step and workspace check on each target. The gripper command goes to MoveIt only when it flips."),
    code("""s.vla_execute()"""),
    md("### Stage 6c: continuous execution\nThis cell runs `execution.vla_calls` (20) query-then-execute cycles. There is no termination check yet (TASK.md). A safety stop (step or workspace limit) holds the measured pose, ends the loop and is stored in the record (`res[\"safety_stop\"]`)."),
    code("""res = s.vla_run(progress=lambda i, r: print(i, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
print("safety stop:", res["safety_stop"])"""),
    md("## Stage 7: back to the planner\nThis empties the queue and holds the measured pose (no controller switch), then lifts the TCP straight up (`lift_after_m`): a MoveIt plan, interpolated and popped from the queue like stage 4."),
    code("""s.end_vla()"""),
    code("""s.lift()"""),
    md("""## Next skill (S2: insert the mug into the box)
The RoboTwin deployment predicts every skill's entry from the same frame 0, so stage 2 is not repeated. Run stages
3 to 7 again with `skill_idx=1`. `arm: same` keeps the arm of S1."""),
    code("""ent2 = s.predict_entry(skill_idx=1)
print({k: ent2[k] for k in ("skill", "arm", "centroid_world", "wall_s")})"""),
    code("""s.plan_entry()"""),
    code("""s.prepare_entry(); s.execute_entry(); s.handoff()"""),
    code("""res2 = s.vla_run(progress=lambda i, r: print(i, r["track_err_m"], r["gripper_cmd"], r["safety_stop"]))"""),
    code("""s.end_vla(); s.lift()"""),
    md("## Finish"),
    code("""s.ready()        # both arms to the SRDF 'ready' joints: one plan per arm, popped together from the queue
print("records:", sorted(os.listdir(s.out)))"""),
    code("""# EMERGENCY / reset: empty the action queue and hold both arms at their measured pose
print(s.stop())"""),
    code("""s.close()"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "ros2-humble-deploy",  # env/install_ros_kernel.sh
                                                               "display_name": "ROS 2 Humble (ros_deploy)",
                                                               "language": "python"}})
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deploy_place_mug_cardbox.ipynb")
nbf.write(nb, out)
print("wrote", out)

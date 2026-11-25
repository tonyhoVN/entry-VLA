#!/usr/bin/env python3
"""Write ros_deploy/notebooks/deploy_bare_vla.ipynb: the whole task run by SmolVLA alone from one instruction (no
skills, no entry model, no MoveIt entry motion), open loop. Uses ros_deploy/rosdeploy unchanged (DeploySession); only
the skill list is replaced in memory by one entry holding the instruction (typed in the notebook, or a task YAML).

  python3 ros_deploy/scripts/make_bare_vla_notebook.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md("""
# Bare VLA deployment on ROS 2: one instruction, one run (no entry model)

One instruction, one continuous SmolVLA run for the whole task, **from wherever the arm is**: no task decomposition
into skills, no entry-pose prediction, no MoveIt motion to an entry pose. Open loop: a fixed number of policy
queries (`vla_calls`), with no success check, replanning or observation by an agent. This is the bare-VLA baseline of the entry-pose pipeline
(`deploy_place_mug_cardbox.ipynb`): same robot interface, controllers, policy client, safety limits and records.

**Policy frame.** A checkpoint trained in the `entry` frame expects its state and actions relative to the pose where
its skill started. Here that pose is the arm's measured pose when the run starts (after the arm has settled), so the
policy starts from a pose it may not have seen in training. That is the point of the baseline.

**Before running** (as for the entry-pose notebook):

| | what | command |
|---|---|---|
| A | robot or Isaac Sim | Isaac: `source ~/isaac_ros.sh; cd ~/Projects/cup_cardbox_isaac_sim; ~/isaacsim/python.sh scripts/run_simulation.py --task mug --seed 0` |
| B | ros2_control + MoveIt | Isaac: `ros2 launch prismatic_fr3_duo_moveit_config simulation.launch.py`; real robot: `moveit_workstation.launch.py` |
| C | SmolVLA server + tunnel | on the server: `scripts/smolvla/smolvla_policy_server.py --checkpoint ...`; here: `ssh -N -L 6030:localhost:6030 hierlab@<server>` |
| D | (optional) video | `python3 ros_deploy/scripts/record_video.py --topic <head color topic> --out runs/ros_deploy/bare_vla/egocentric` |

The kernel needs the shell of `ros_deploy/env/ros_env.sh` (ROS 2 Humble, `ROS_DOMAIN_ID`, `RMW_IMPLEMENTATION`).
""")

md("""
## Task input
One instruction for the whole task, typed here or read from a task YAML
(example: `ros_deploy/config/bare_vla_task_mug_cardbox.yaml`). The current checkpoints were trained on the skill
library's per-skill commands ("pick up the medium beige mug", ...); a whole-task instruction is new text to them.
""")
code("""
# ---- task: one instruction -> one continuous VLA run (a task YAML overrides these values) ----
TASK_YAML = None               # e.g. "ros_deploy/config/bare_vla_task_mug_cardbox.yaml"
INSTRUCTION = "Pick up the mug and put it in the box"
ARM = "right"                  # left | right
VLA_CALLS = 60                 # policy queries for the whole task (n_action_steps waypoints each, step_dt_s apart)
START = "current"              # current | ready (MoveIt to the SRDF ready pose first)
OPEN_GRIPPER_FIRST = True      # open the hand before the first query

# ---- deployment config: robot, cameras, controllers, policy server, safety (its `skills:` are not used) ----
CONFIG = "ros_deploy/config/bare_vla_place_mug_cardbox.yaml"
""")

md("""
## Setup
Checks the task and opens a session. Nothing talks to ROS yet. The config's own `skills:` (entry-pose plan) are
replaced in memory by one entry holding the instruction; the file is not changed.
""")
code("""
import os, sys, json, time
import numpy as np
import yaml
import matplotlib.pyplot as plt
REPO = os.path.expanduser("~/Projects/entryVLA")
os.chdir(REPO)
sys.path[:0] = [os.path.join(REPO, "ros_deploy"), os.path.join(REPO, "src")]
from rosdeploy.session import DeploySession


def load_task():
    \"\"\"Task -> {task, instruction, arm, vla_calls, start, open_gripper_first} (YAML values override the cell's).\"\"\"
    t = {"instruction": INSTRUCTION, "arm": ARM, "vla_calls": VLA_CALLS, "start": START,
         "open_gripper_first": OPEN_GRIPPER_FIRST}
    if TASK_YAML:
        t.update(yaml.safe_load(open(TASK_YAML)) or {})
    t.setdefault("task", t["instruction"])
    if not str(t["instruction"]).strip():
        raise ValueError("empty instruction")
    if t["arm"] not in ("left", "right"):
        raise ValueError(f"arm must be left or right, got {t['arm']!r}")
    t["vla_calls"] = int(t["vla_calls"])
    if not 1 <= t["vla_calls"]:
        raise ValueError("vla_calls must be at least 1")
    if t["start"] not in ("current", "ready"):
        raise ValueError("start must be current or ready")
    return t


TASK = load_task()
if "s" in globals() and isinstance(globals()["s"], DeploySession):
    s.close()   # re-running this cell: free the previous session (ROS node, queue worker, the policy server's slot)
s = DeploySession(CONFIG, out_dir=os.path.join("runs", "ros_deploy", "bare_vla", time.strftime("%Y%m%d_%H%M%S")))
# the whole task is one run: the config's skill list is replaced in memory by a single entry holding the instruction
# (session code unchanged; the fields it reads are id and instruction)
s.cfg["skills"] = [{"id": "task", "skill": "bare_vla", "arm": TASK["arm"], "instruction": TASK["instruction"],
                    "entry_object": None, "lift_after_m": 0.0, "prediction_file": None}]
s.record("bare_vla_task", {"task_yaml": TASK_YAML, "config": CONFIG, **TASK})
print("session folder:", s.out)
print(f"  {TASK['arm']} arm, {TASK['vla_calls']} queries, start {TASK['start']}, open first: "
      f"{TASK['open_gripper_first']} | {TASK['instruction']}")
""")

md("""
## Stage 0: connect
ROS node, controllers (both arms' Cartesian controllers on; each arm first gets its measured TCP as the target, so
nothing moves), queue worker, and the SmolVLA client (checks the served checkpoint, its frame, gripper mode and prompt
style against the config).
""")
code("""
con = s.connect()
print(json.dumps(con, indent=1, default=str))
""")

md("""
## Stage 1: observation
Cameras the policy uses (head + both wrists), the TCP of both arms and the gripper openings.
""")
code("""
obs = s.observe()
print(json.dumps({k: v for k, v in obs.items() if k != "cameras"}, indent=1, default=str))
v = s.cfg["vla"]
names = [v["head_camera"], v["wrist_cameras"]["left"], v["wrist_cameras"]["right"]]
fig, ax = plt.subplots(1, len(names), figsize=(4.5 * len(names), 3.6))
for a, k in zip(ax, names):
    a.imshow(s.io.camera(k).rgb); a.set_title(k); a.axis("off")
plt.tight_layout(); plt.show()
""")

md("""
## Stage 2 (optional): start pose
With `start: ready` both arms go to the SRDF ready pose (MoveIt plans, executed through the same queue). With
`start: current` nothing moves.
""")
code("""
if TASK.get("start", "current") == "ready":
    r = s.ready()
    print(json.dumps({a: r[a] for a in ("left", "right")}, indent=1, default=str), "safety stop:", r["safety_stop"])
else:
    print("start: current (no motion)")
""")

md("""
## Stage 2b (optional): preview in RViz, step by step
Every policy reply is drawn in RViz as soon as it arrives, here and in Stage 3: a `MarkerArray` on
`/entry_vla/vla_tcp_targets` (frame `rail_link`; config `viz:`). RViz: **Add -> By topic -> MarkerArray**, Fixed Frame
`rail_link`.
- **all 16 predicted waypoints**: hand_tcp axes (x red, y green, z = approach blue);
- **gripper** sphere per waypoint, green = open .. red = closed; the `n_action_steps` waypoints that will be executed are
  the larger spheres;
- **yellow line**: the interpolated targets that go to the Cartesian controller (only these are commanded);
- **white sphere**: the measured TCP when the chunk was made; a label over the last executed waypoint.

First cell: one policy query from the current pose, drawn, **nothing moves**. Second cell: execute that chunk (its first
`n_action_steps` waypoints), then query and draw the next one; re-run it to step through the task. Stage 3 resets the
start frame and the policy history again.
""")
code("""
# one policy query from the current pose -> RViz markers; NOTHING MOVES
arm = TASK["arm"]
s.skill_idx, s.arm = 0, arm
if TASK["open_gripper_first"]:
    s.gripper(arm, "open", wait=True)
s.settle(arm)
s.T_W_entry = s.fm.rt_tcp_W(s.cart.hold(arm))   # start frame = measured pose (as in Stage 3)
s.vla.reset(arm, int(s.cfg["seed"]))
s.vla_steps = []
ch = s.vla_query()                               # all 16 waypoints are published when the reply arrives
print(json.dumps(s.preview_vla(ch), indent=1))   # + the targets vla_execute would send (yellow), and a summary
""")
code("""
# execute the previewed chunk, then query + draw the next one (re-run this cell to step; s.stop() holds the arm)
row = s.vla_execute(ch)
print(json.dumps(row, indent=1, default=str))
ch = s.vla_query()
print(json.dumps(s.preview_vla(ch), indent=1))
""")

md("""
## Stage 3: run the whole task (bare VLA, open loop)
1. (optional) open the hand;
2. settle the arm and take its measured pose as the policy's start frame (`T_W_entry`), reset the policy history;
3. `vla_calls` policy queries with the one instruction, executed continuously by the Cartesian controller
   (`s.vla_run`, the same loop as the entry-pose pipeline: prefetch, time alignment, safety limits on every target);
4. hold the measured pose (`s.end_vla`).

A safety stop ends the run (the arm holds its measured pose).
""")
code("""
def progress(i, row):
    print(f"  query {i:3d}: latency {row['latency_s']:.3f} s, track {row['track_err_m'] * 1e3:5.1f} mm, "
          f"gripper {row['gripper_cmd']}, opening {row['opening_m'] * 1e3:5.1f} mm", flush=True)


arm = TASK["arm"]
s.skill_idx, s.arm = 0, arm
res = {"arm": arm, "instruction": TASK["instruction"]}
# 1. hand open before the first query
if TASK["open_gripper_first"]:
    res["open_gripper"] = s.gripper(arm, "open", wait=True)
    s.io.sleep(0.5)
# 2. stop / settle / flush, start frame = measured pose, fresh policy history
res["settle"] = s.settle(arm)
s.T_W_entry = s.fm.rt_tcp_W(s.cart.hold(arm))
s.vla.reset(arm, int(s.cfg["seed"]))
s.vla_steps = []
res["start_rt_tcp_W_xyz"] = s.T_W_entry[:3, 3].round(4).tolist()
# 3. one open-loop VLA run for the whole task
t0 = s.io.now()
r = s.vla_run(n_calls=TASK["vla_calls"], progress=progress)
s.end_vla()
res.update({"n_calls": r["n_calls"], "safety_stop": r["safety_stop"], "starved_s": r["starved_s_total"],
            "ros_duration_s": s.io.now() - t0,
            "latency_median_s": float(np.median([x["latency_s"] for x in r["steps"]])) if r["steps"] else None,
            "opening_after_m": s.io.opening(arm), "gripper_errors": s.gripper_errors})
s.record("bare_vla_result", res)
print(json.dumps({k: v for k, v in res.items() if k != "gripper_errors"}, indent=1, default=str))
""")

md("""
## Records
Everything is in the session folder: `bare_vla_task.json`, `connect.json`, `observe.json`, `vla_task.json` (every
query: latency, tracking, gripper), `vla_task_<NNN>.npz` (each chunk with its images), `end_vla_task.json`,
`bare_vla_result.json`. Success is not judged here (open loop); in Isaac it can be scored from the
object pose log as in `run_batch.py`.
""")
code("""
print(s.out); print(sorted(os.listdir(s.out)))
""")

md("""
## Stop / reset / close
`s.stop()` drops all queued targets and holds both arms (safe at any time). `s.ready()` moves both arms to the ready
pose. `s.close()` frees the policy server (it serves one client at a time) and stops the ROS node.
""")
code("""
# s.stop()
# s.ready()
s.close()
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "ROS 2 Humble (ros_deploy)", "language": "python",
                                                  "name": "ros2-humble-deploy"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "..", "notebooks", "deploy_bare_vla.ipynb")      # generator in scripts/, notebook in notebooks/
with open(out, "w") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
    f.write("\n")
print("wrote", out)

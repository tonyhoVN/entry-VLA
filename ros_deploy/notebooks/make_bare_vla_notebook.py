#!/usr/bin/env python3
"""Write ros_deploy/notebooks/deploy_bare_vla.ipynb: the task run by SmolVLA alone (no entry model, no MoveIt entry
motion), open loop. Uses ros_deploy/rosdeploy unchanged (DeploySession); only the skill list is replaced in memory
by the notebook's task (an instruction typed in the notebook, or a task YAML).

  python3 ros_deploy/notebooks/make_bare_vla_notebook.py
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
# Bare VLA deployment on ROS 2 (no entry model)

Every skill is run by SmolVLA alone, **from wherever the arm is when the skill starts**: no entry-pose prediction and
no MoveIt motion to an entry pose. Open loop: each skill runs a fixed number of policy queries (`vla_calls`), with no
success check, replanning or observation by an agent. This is the bare-VLA baseline of the entry-pose pipeline
(`deploy_place_mug_cardbox.ipynb`): same robot interface, controllers, policy client, safety limits and records.

**Policy frame.** A checkpoint trained in the `entry` frame expects its state and actions relative to the pose where
its skill started. Here that pose is the arm's measured pose at the start of each skill (re-measured after the arm
has settled), so the policy starts from a pose it may not have seen in training. That is the point of the baseline.

**Before running** (as for the entry-pose notebook):

| | what | command |
|---|---|---|
| A | robot or Isaac Sim | Isaac: `source ~/isaac_ros.sh; cd ~/Projects/cup_cardbox_isaac_sim; ~/isaacsim/python.sh scripts/run_simulation.py --task mug --seed 0` |
| B | ros2_control + MoveIt | Isaac: `ros2 launch prismatic_fr3_duo_moveit_config simulation.launch.py`; real robot: `moveit_workstation.launch.py` |
| C | SmolVLA server + tunnel | on the server: `scripts/smolvla/smolvla_policy_server.py --checkpoint ...`; here: `ssh -N -L 6030:localhost:6030 hierlab@<server>` |
| D | (optional) video | `python3 ros_deploy/record_video.py --topic <head color topic> --out runs/ros_deploy/bare_vla/egocentric` |

The kernel needs the shell of `ros_deploy/env/ros_env.sh` (ROS 2 Humble, `ROS_DOMAIN_ID`, `RMW_IMPLEMENTATION`).
""")

md("""
## Task input
Either type one instruction (one skill) or point `TASK_YAML` at a task file
(example: `ros_deploy/config/bare_vla_task_mug_cardbox.yaml`). The instruction should be the policy's training
command (the skill library's wording); other phrasings are untested.
""")
code("""
# ---- task: a task YAML (several skills) or one typed instruction ----
TASK_YAML = "ros_deploy/config/bare_vla_task_mug_cardbox.yaml"   # set to None to use INSTRUCTION below
INSTRUCTION = "pick up the medium beige mug"
ARM = "right"                  # left | right
VLA_CALLS = 20                 # policy queries for the typed instruction
START = "current"              # current | ready (MoveIt to the SRDF ready pose first)

# ---- deployment config: robot, cameras, controllers, policy server, safety (its `skills:` are not used) ----
CONFIG = "ros_deploy/config/isaac_place_mug_cardbox.yaml"
""")

md("""
## Setup
Builds the skill list from the task, checks it, and opens a session. Nothing talks to ROS yet. The config's own
`skills:` (entry-pose plan) are replaced in memory by the task's skills; the file is not changed.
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
    \"\"\"Task -> {task, start, skills: [{id, arm, instruction, vla_calls, open_gripper_before, lift_after_m}]}.\"\"\"
    if TASK_YAML:
        t = yaml.safe_load(open(TASK_YAML))
    else:
        t = {"task": INSTRUCTION, "start": START,
             "skills": [{"id": "S1", "arm": ARM, "instruction": INSTRUCTION, "vla_calls": VLA_CALLS,
                         "open_gripper_before": True, "lift_after_m": 0.0}]}
    if t.get("start", "current") not in ("current", "ready"):
        raise ValueError("start must be current or ready")
    prev = None
    for i, k in enumerate(t["skills"]):
        k.setdefault("id", f"S{i + 1}")
        if k.get("arm") == "same":
            k["arm"] = prev                                   # the arm of the previous skill
        if k.get("arm") not in ("left", "right"):
            raise ValueError(f"skill {k['id']}: arm must be left, right or same (after a skill), got {k.get('arm')!r}")
        if not str(k.get("instruction", "")).strip():
            raise ValueError(f"skill {k['id']}: empty instruction")
        k["vla_calls"] = int(k.get("vla_calls", 20))
        if not 1 <= k["vla_calls"] <= 200:
            raise ValueError(f"skill {k['id']}: vla_calls in [1, 200]")
        k.setdefault("open_gripper_before", i == 0)
        k["lift_after_m"] = float(k.get("lift_after_m", 0.0))
        if not 0.0 <= k["lift_after_m"] <= 0.3:
            raise ValueError(f"skill {k['id']}: lift_after_m in [0, 0.3]")
        prev = k["arm"]
    return t


TASK = load_task()
if "s" in globals() and isinstance(globals()["s"], DeploySession):
    s.close()   # re-running this cell: free the previous session (ROS node, queue worker, the policy server's slot)
s = DeploySession(CONFIG, out_dir=os.path.join("runs", "ros_deploy", "bare_vla", time.strftime("%Y%m%d_%H%M%S")))
# the task's skills replace the entry-pose plan in memory (session code unchanged; fields it reads: id, instruction,
# lift_after_m; entry_object / prediction_file are unused without the entry model)
s.cfg["skills"] = [{"id": k["id"], "skill": "bare_vla", "arm": k["arm"], "instruction": k["instruction"],
                    "entry_object": None, "lift_after_m": k["lift_after_m"], "prediction_file": None}
                   for k in TASK["skills"]]
s.record("bare_vla_task", {"task_yaml": TASK_YAML, "config": CONFIG, **TASK})
print("session folder:", s.out)
for k in TASK["skills"]:
    print(f"  {k['id']}: {k['arm']} arm, {k['vla_calls']} queries, open first: {k['open_gripper_before']}, "
          f"lift {k['lift_after_m']} m | {k['instruction']}")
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
## Stage 3: run the skills (bare VLA, open loop)
Per skill, in order:
1. (optional) open the hand;
2. settle the arm and take its measured pose as the policy's start frame (`T_W_entry`), reset the policy history
   (the evaluation protocol's stop / settle / flush / reset, as after an entry motion);
3. `vla_calls` policy queries, executed continuously by the Cartesian controller (`s.vla_run`, the same loop as the
   entry-pose pipeline: prefetch, time alignment, safety limits on every target);
4. hold the measured pose (`s.end_vla`), then the optional straight-up lift.

A safety stop ends the task (the arms hold their measured pose); later skills are not run.
""")
code("""
def progress(i, row):
    print(f"  query {i:3d}: latency {row['latency_s']:.3f} s, track {row['track_err_m'] * 1e3:5.1f} mm, "
          f"gripper {row['gripper_cmd']}, opening {row['opening_m'] * 1e3:5.1f} mm", flush=True)


results = []
for idx, k in enumerate(TASK["skills"]):
    s.skill_idx, s.arm = idx, k["arm"]
    print(f"=== {k['id']} ({k['arm']} arm): {k['instruction']}")
    row = {"id": k["id"], "arm": k["arm"]}
    # 1. hand open before the skill (e.g. before a grasp)
    if k["open_gripper_before"]:
        row["open_gripper"] = s.gripper(k["arm"], "open", wait=True)
        s.io.sleep(0.5)
    # 2. stop / settle / flush, start frame = measured pose, fresh policy history
    row["settle"] = s.settle(k["arm"])
    s.T_W_entry = s.fm.rt_tcp_W(s.cart.hold(k["arm"]))
    s.vla.reset(k["arm"], int(s.cfg["seed"]))
    s.vla_steps = []
    row["start_rt_tcp_W_xyz"] = s.T_W_entry[:3, 3].round(4).tolist()
    # 3. open-loop VLA phase
    r = s.vla_run(n_calls=k["vla_calls"], progress=progress)
    s.end_vla()
    row.update({"n_calls": r["n_calls"], "safety_stop": r["safety_stop"], "starved_s": r["starved_s_total"],
                "latency_median_s": float(np.median([x["latency_s"] for x in r["steps"]])) if r["steps"] else None,
                "opening_after_m": s.io.opening(k["arm"])})
    if r["safety_stop"]:
        print("  safety stop:", r["safety_stop"]); results.append(row); break
    # 4. optional straight-up lift
    if k["lift_after_m"] > 0:
        lf = s.lift(k["lift_after_m"])
        row["lift"] = {"planned": lf["planned"], "safety_stop": lf.get("safety_stop")}
    results.append(row)
s.record("bare_vla_result", {"skills": results, "gripper_errors": s.gripper_errors})
print(json.dumps(results, indent=1, default=str))
""")

md("""
## Records
Everything is in the session folder: `bare_vla_task.json`, `connect.json`, `observe.json`, `vla_<id>.json` (every
query: latency, tracking, gripper), `vla_<id>_<NNN>.npz` (each chunk with its images), `end_vla_<id>.json`,
`lift_<id>.json`, `bare_vla_result.json`. Success is not judged here (open loop); in Isaac it can be scored from the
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
out = os.path.join(HERE, "deploy_bare_vla.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
    f.write("\n")
print("wrote", out)

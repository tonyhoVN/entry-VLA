#!/usr/bin/env python3
"""Bare-VLA baseline in RoboTwin 2.0 (fr3-duo-soft): one SmolVLA, trained on WHOLE demos in the world frame
(export --full-episode --frame world), drives one arm from the ready pose to the end of the task. No task graph,
no entry pose, no planner, no termination monitor. Compared with the decomposed pipeline (run_robotwin_deploy.py)
on the same scenes, seeds, trials, simulator backend, controller and SmolVLA client.

Per trial:
  1. reset the scene (demo episode seed or fresh seed) and drive both arms to the ready joints (as the decomposed
     runs and the d1104 demos).
  2. arm = the side of the mug (world x > 0 -> right), read from the simulator mug pose: LABELLED ORACLE arm
     allocation (the decomposed runs perceive the side from the frame-0 point cloud with the same x rule).
  3. receding-horizon control: query the policy, execute the first n_action_steps (16-step chunks, 8 executed, as the
     decomposed runs), repeat until --max-steps control steps; the other arm holds its ready pose, gripper open.
  4. task success = RoboTwin's check_success() at the END of the budget (as the decomposed runs, which read it after
     the last skill and the park). "success_any_step" (the predicate true at any step) is a secondary diagnostic.
The simulator predicate never feeds the policy and never stops a trial early.

Needs, on the server: a SmolVLA server (scripts/smolvla/smolvla_policy_server.py) serving the bare checkpoint on
robotwin.policy.port, or a pi0.5 server (scripts/pi05/pi05_policy_server.py --cameras wrist,head, world frame, i.e.
without --entry-relative) with robotwin.policy.kind=pi05 (scripts/pi05/deploy_bare_pi05.sh). Run in the robotwin env from the entry-VLA root:
  CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robotwin/bin/python scripts/deploy/run_robotwin_bare.py \\
      --config configs/deploy_place_mug_cardbox.yaml --out runs/deploy/mug_cardbox/bare/id --episodes 11,13,17 \\
      --trials 3 robotwin.policy.checkpoint=<ckpt> robotwin.policy.frame=world robotwin.policy.gripper_state=binary
  ... --seeds 100-104 --trials 2 [robotwin.task=place_mug_cardbox_tilt45]
  ... --dry-run      # config and scene list only; no simulator, no server
Outputs in --out: <scene>_t<k>.json (per trial), <scene>_t<k>.mp4 (head | left wrist | right wrist), summary.json.
"""

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)
from entry_vla.utils.config import load_config  # noqa: E402
from run_robotwin_deploy import VideoSink, make_policy, read_seed_file, rel, scene_list  # noqa: E402

# one generic task instruction (no arm, no object attributes; set by the user 2026-11-19, rounds 9/11 used d1104
# episode 4's "Put the drinking mug with smooth body in the smooth rectangular box."); every trial uses it, as the
# decomposed runs use one fixed instruction per skill for every scene
DEFAULT_INSTRUCTION = "Put the mug in the rectangular box."
MUG_ACTOR = "cup"              # place_mug_cardbox subclasses place_cup_cardbox: the mug actor is env.cup
LABELS = ["RoboTwin 2.0 sim, fr3-duo-soft, RGB only", "bare VLA: one {kind} policy on whole demos, world frame",
          "no entry pose, no planner, no monitor", "arm: LABELLED ORACLE side of the simulator mug pose (x > 0 -> right)",
          "task success: simulator predicate at the end of the step budget, labelling only"]


def labels(rt):
    """Run labels with the policy family (SmolVLA | pi0.5) filled in."""
    kind = {"smolvla": "SmolVLA", "pi05": "pi0.5"}[rt["policy"]["kind"]]
    return [x.format(kind=kind) for x in LABELS]


def wilson(k, n, z=1.96):
    """95 % Wilson interval of k successes in n trials."""
    if n == 0:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]


def oracle_arm(obs):
    """LABELLED ORACLE arm: the side of the mug's world x (RoboTwin's place_cup_cardbox rule)."""
    x = obs.oracle["diagnostics"]["actor_xyz"][MUG_ACTOR][0]
    return ("right" if x > 0 else "left"), float(x)


def run_trial(backend, policy, obs, instruction, max_steps, n_exec):
    """Receding-horizon bare-VLA control of one arm; returns the trial record (no early stop)."""
    from entry_vla.sim.contracts import ARMS, BimanualTcpCommand
    arm, mug_x = oracle_arm(obs)
    hold = {a: obs.arms[a].T_WE.copy() for a in ARMS}           # the idle arm keeps its ready pose, gripper open
    grip = {a: 1.0 for a in ARMS}
    queue, queries, lat, first_success = [], 0, [], None
    while backend.steps < max_steps:
        if not queue:
            # one policy query from the current observation; keep its first n_exec waypoints
            q0 = time.perf_counter()
            T, g = policy.act(obs, arm, instruction, obs.arms[arm].T_WE.copy())   # world frame: the pose is unused
            lat.append(time.perf_counter() - q0)
            queue = [(T[k], float(g[k])) for k in range(min(n_exec, len(T)))]
            queries += 1
        T_cmd, g_cmd = queue.pop(0)
        grip[arm] = g_cmd
        obs = backend.step(BimanualTcpCommand({**hold, arm: T_cmd}, dict(grip)), obs).obs
        if first_success is None and obs.oracle["success"]:
            first_success = backend.steps                       # diagnostic only: never stops the trial
    d = obs.oracle["diagnostics"]
    return {"arm": arm, "arm_rule": "oracle: mug world x > 0 -> right", "mug_x0": mug_x, "steps": backend.steps,
            "queries": queries, "query_latency_s": {"mean": float(np.mean(lat)), "max": float(np.max(lat))} if lat else None,
            "task_success_predicate": {"value": bool(obs.oracle["success"]), "when": "end of the step budget"},
            "success_any_step": first_success is not None, "first_success_step": first_success,
            "final_mug_xyz": d["actor_xyz"].get(MUG_ACTOR), "final_gripper_width": d["gripper_width"]}


def bare(env, args, a, cfg, scenes):
    from entry_vla.sim.robotwin.deploy_backend import RoboTwinDeployBackend
    rt, mon = cfg["robotwin"], cfg["monitor"]
    args.update(need_plan=False, render_freq=0, save_data=False)       # no transit planner: no cuRobo load
    demo_seeds = read_seed_file(rel(rt["seed_file"]) if rt.get("seed_file") else os.path.join(args["save_path"], "seed.txt")) \
        if any(s["episode"] is not None for s in scenes) else []
    backend = RoboTwinDeployBackend(env, args, dict(rt["backend"]))
    policy = make_policy(cfg, mon)
    if policy.frame != "world":
        raise SystemExit(f"bare deploy expects a world-frame checkpoint, the policy reports {policy.frame!r}")
    cams = [mon["views"]["ego"][0], mon["views"]["wrist"]["left"], mon["views"]["wrist"]["right"]]
    fps = 1.0 / (rt["backend"]["steps_per_action"] * 0.004)
    base_seed = int(rt["policy"].get("seed", 0))
    rows = []
    for sc in scenes:
        seed = sc["seed"] if sc["seed"] is not None else demo_seeds[sc["episode"]]
        for t in range(a.trials):
            key, t0, writer = f"{sc['scene']}_t{t}", time.time(), None
            policy.log.clear()
            policy.trial_seed = base_seed + t                  # same policy seeds as the decomposed trials
            try:
                if rt["video"]:
                    backend.frame_sink = writer = VideoSink(os.path.join(a.out, f"{key}.mp4"), fps, cams,
                                                            tile=rt.get("video_tile") or (320, 240), crf=rt.get("video_crf"))
                obs = backend.reset(seed=seed, episode=sc["episode"] if sc["episode"] is not None else 0)
                policy.reset(oracle_arm(obs)[0])               # fresh policy history at the start of each trial
                out = run_trial(backend, policy, obs, a.instruction, backend.steps + a.max_steps, a.n_action_steps)
            except Exception:
                out = {"error": traceback.format_exc(), "task_success_predicate": {"value": False}}
                print(out["error"], flush=True)
            finally:
                if writer is not None:
                    writer.release()
                    backend.frame_sink = None
            out.update({"scene": sc["scene"], "episode": sc["episode"], "trial": t, "seed": seed,
                        "seed_source": sc["seed_source"], "task": rt["task"], "instruction": a.instruction,
                        "max_steps": a.max_steps, "n_action_steps": a.n_action_steps,
                        "ready_at_start": dict(backend.ready_info), "policy": policy.describe(),
                        "policy_queries": list(policy.log), "labels": labels(rt), "wall_time_s": round(time.time() - t0, 1)})
            with open(os.path.join(a.out, f"{key}.json"), "w") as fh:
                json.dump(out, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
            row = {k: out.get(k) for k in ("scene", "trial", "seed", "arm", "success_any_step", "first_success_step",
                                           "wall_time_s")}
            row["task_success"] = out["task_success_predicate"]["value"]
            rows.append(row)
            print(json.dumps(row), flush=True)
            try:
                backend.close()
            except Exception:
                print(traceback.format_exc(), flush=True)
    k = sum(r["task_success"] for r in rows)
    summary = {"task": rt["task"], "trials": len(rows), "successes": k, "rate": k / max(1, len(rows)),
               "wilson95": wilson(k, len(rows)), "success_any_step": sum(bool(r["success_any_step"]) for r in rows),
               "episodes": rows, "labels": labels(rt), "config": cfg, "max_steps": a.max_steps, "instruction": a.instruction}
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"{rt['task']}: bare VLA {k}/{len(rows)} {summary['wilson95']}", flush=True)
    close = getattr(policy, "close", None)
    if callable(close):
        close()
    print("ALL_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "deploy_place_mug_cardbox.yaml"),
                    help="deploy config: robotwin backend, policy client, camera names (graph/entry/monitor unused)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", default=None, help="held-out demo episodes, e.g. 11,13,17")
    ap.add_argument("--seeds", default=None, help="fresh RoboTwin seeds instead of demo episodes, e.g. 100-104")
    ap.add_argument("--trials", type=int, default=1, help="trials per scene (policy seed = base + trial)")
    ap.add_argument("--max-steps", type=int, default=600,
                    help="control steps after the ready move (0.06 s each; the d1104 demos take 145-210)")
    ap.add_argument("--n-action-steps", type=int, default=None, help="waypoints executed per query (default: execution.n_action_steps)")
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--dry-run", action="store_true", help="config and scene list only")
    ap.add_argument("overrides", nargs="*", help="dotted key=value config overrides")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    rt = cfg["robotwin"]
    a.n_action_steps = a.n_action_steps or int(cfg["execution"]["n_action_steps"])
    # bounded options (CLAUDE.md): short trials, small trial counts
    if not (1 <= a.trials <= 10 and 1 <= a.max_steps <= 1500 and 1 <= a.n_action_steps <= 64):
        raise SystemExit("--trials in [1, 10], --max-steps in [1, 1500], --n-action-steps in [1, 64]")
    if rt["policy"].get("kind") not in ("smolvla", "pi05") or rt["policy"].get("frame") != "world":
        raise SystemExit("set robotwin.policy.kind=smolvla|pi05 and robotwin.policy.frame=world (bare checkpoint)")
    scenes, eps, seeds = scene_list(cfg, a)
    print(json.dumps({"task": rt["task"], "scenes": [s["scene"] for s in scenes], "trials": a.trials,
                      "max_steps": a.max_steps, "n_action_steps": a.n_action_steps, "instruction": a.instruction,
                      "checkpoint": rt["policy"]["checkpoint"], "port": rt["policy"]["port"], "labels": labels(rt)}))
    if a.dry_run:
        print("dry run: config and scenes valid; no simulator, no server")
        return
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    # RoboTwin's collect_data.py builds the env and its args; our bare() replaces its run()
    root = rel(rt["root"])
    os.chdir(root)
    sys.path[:0] = [root, os.path.join(root, "scripts")]
    spec = importlib.util.spec_from_file_location("robotwin_collect_data", os.path.join(root, "scripts", "collect_data.py"))
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    cd.run = lambda env, args: bare(env, args, a, cfg, scenes)
    cd.main(task_name=rt["task"], task_config=rt["task_config"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run place_mug_cardbox episodes in Isaac Sim one scene seed after another, with an egocentric video and a
ground-truth success check per episode.

Per seed (strictly sequential; everything of one seed has exited before the next starts):
  1. Isaac Sim headless: run_simulation.py --task <task> --seed N --layout-out layout.json --object-log
     object_pose.jsonl (in a shell with the Isaac environment and without the ROS 2 Humble paths); wait for /clock.
  2. ros2_control + MoveIt (simulation.launch.py); wait until both Cartesian controllers are listed (spawner
     fallback if they are missing, see README step 3).
  3. record_video.py on the egocentric topic -> egocentric.mp4.
  4. run_episode.py (S1 then S2) -> session/ (stage records, VLA chunks, episode.json), wall-clock limit.
  5. Stop recorder, MoveIt and Isaac; success from the last logged mug pose (rosdeploy.success, RoboTwin's rule).
Results: <batch>/results.jsonl (one row per seed), summary.json and summary.md (success rate with a Wilson 95 %
interval, failure categories, times). Policy and entry-model seeds are the deploy config's (fixed); only the scene
changes with the seed.

Run from the entryVLA root in a shell with ros_deploy/env/ros_env.sh sourced, with the SmolVLA server reachable
(ssh tunnel on the vla port), and no other simulator or MoveIt running:
  python3 ros_deploy/scripts/run_batch.py --config ros_deploy/config/batch_isaac_mug.yaml
  python3 ros_deploy/scripts/run_batch.py --seeds 0 1 --out runs/ros_deploy/batch_try
  python3 ros_deploy/scripts/run_batch.py --resume --out runs/ros_deploy/batch_20261108_120000   # skip finished seeds
  python3 ros_deploy/scripts/run_batch.py --dry-run      # config, layouts and inputs only; nothing is started
"""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent                # ros_deploy/scripts (run_episode.py, record_video.py)
PKG = HERE.parent                                     # ros_deploy: rosdeploy/, config/
REPO = PKG.parent
sys.path[:0] = [str(PKG), str(REPO / "src")]

import yaml  # noqa: E402

from rosdeploy.session import load_config  # noqa: E402
from rosdeploy.success import evaluate, mug_bottom_model, read_pose_log  # noqa: E402


class SetupFailure(Exception):
    """The simulator or the controllers did not come up (the episode never started)."""


def log(msg):
    print(f"[run_batch {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def isaac_env() -> dict:
    """The current environment minus the ROS 2 Humble / workspace paths (Isaac Sim brings its own ROS libraries)."""
    env = {k: v for k, v in os.environ.items()
           if not (k.startswith(("AMENT_", "COLCON_", "CMAKE_PREFIX", "ROS_")) or k == "PYTHONPATH")
           or k in ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY")}
    for k in ("PATH", "LD_LIBRARY_PATH"):
        if k in env:
            env[k] = ":".join(p for p in env[k].split(":") if "/opt/ros" not in p and "dual_arm_ws" not in p
                              and "ros_humble_extra" not in p)
    return env


def start(cmd, log_path, env=None, cwd=None) -> subprocess.Popen:
    """A child in its own process group (so the whole group can be stopped), output to a log file."""
    f = open(log_path, "ab")
    env = dict(os.environ if env is None else env, PYTHONUNBUFFERED="1")   # prints reach the log at once
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd, start_new_session=True)


def stop(p, name, sig=signal.SIGINT, wait_s=30.0):
    """SIGINT to the process group, then SIGTERM, then SIGKILL; returns once the group leader has exited."""
    if p is None or p.poll() is not None:
        return
    for s, w in ((sig, wait_s), (signal.SIGTERM, 10.0), (signal.SIGKILL, 10.0)):
        try:
            os.killpg(p.pid, s)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=w)
            break
        except subprocess.TimeoutExpired:
            log(f"{name} still running after {s.name}")
    # the group may hold children that outlived the leader (Kit helper processes): kill what is left
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def ros_ok(cmd, timeout=15.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return ""


def wait_clock(p, timeout_s) -> bool:
    """Isaac is ready when /clock messages arrive (the timeline plays)."""
    t_end = time.time() + timeout_s
    while time.time() < t_end:
        if p.poll() is not None:
            return False
        if "sec" in ros_ok(["ros2", "topic", "echo", "--once", "/clock"], 10.0):
            return True
        time.sleep(5)
    return False


def wait_controllers(p, timeout_s, spawner) -> dict:
    """Both Cartesian controllers listed and both arm trajectory controllers active; the spawner of the inactive
    controllers is re-run once if they are still missing half-way (it timed out in one launch, README step 3)."""
    t0, spawned = time.time(), False
    out = ""
    while time.time() - t0 < timeout_s:
        if p.poll() is not None:
            return {"ok": False, "reason": "launch exited", "list": out}
        out = re.sub(r"\x1b\[[0-9;]*m", "", ros_ok(["ros2", "control", "list_controllers"], 15.0))   # drop colours
        have = {m.group(1): m.group(2) for m in re.finditer(r"^(\S+)\s+\S+\s+(\w+)", out, re.M)}
        if all(f"{a}_cartesian_controller" in have for a in ("left", "right")) and \
                all(have.get(f"{a}_arm_controller") == "active" for a in ("left", "right")):
            return {"ok": True, "spawner_fallback": spawned, "list": out}
        if not spawned and time.time() - t0 > timeout_s / 2 and any(f"{a}_arm_controller" in have for a in ("left", "right")):
            log("cartesian controllers missing: running the spawner fallback")
            ros_ok(spawner, 60.0)
            spawned = True
        time.sleep(5)
    return {"ok": False, "reason": "timeout", "list": out}


def port_open(port) -> bool:
    """A local listener on the port (the ssh tunnel), checked with `ss` without connecting: a bare connect that
    closes before the authkey handshake ended the policy server before its accept loop caught it (2026-11-08)."""
    out = subprocess.run(["ss", "-Hltn", f"sport = :{int(port)}"], capture_output=True, text=True).stdout
    return bool(out.strip())


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(c - h, 0.0), 3), round(min(c + h, 1.0), 3)]


def run_seed(seed, bc, dc, ep_dir: Path) -> dict:
    ep_dir = ep_dir.resolve()                                # absolute: Isaac runs from its own project folder
    ep_dir.mkdir(parents=True, exist_ok=True)
    iso = bc["isaac"]
    root = Path(os.path.expanduser(iso["root"]))
    row = {"seed": seed, "dir": str(ep_dir)}
    t0 = time.time()
    isaac = moveit = rec = None
    try:
        # 1. Isaac Sim, headless, with the layout record and the ground-truth mug pose log
        sim_cmd = " ".join([os.path.expanduser(iso["python"]), "scripts/run_simulation.py", "--task", bc["task"],
                            "--seed", str(seed), "--headless", "--layout-out", str(ep_dir / "layout.json"),
                            "--object-log", str(ep_dir / "object_pose.jsonl"),
                            "--object-log-period", str(iso["object_log_period_s"]), *map(str, iso["extra_args"])])
        isaac = start(["bash", "-c", f"source {os.path.expanduser(iso['env_script'])} && exec {sim_cmd}"],
                      ep_dir / "isaac.log", env=isaac_env(), cwd=root)
        log(f"seed {seed}: Isaac started (pid {isaac.pid})")
        if not wait_clock(isaac, float(iso["ready_timeout_s"])):
            raise SetupFailure("isaac_start")
        row["isaac_ready_s"] = round(time.time() - t0, 1)
        # 2. ros2_control + MoveIt
        moveit = start(bc["moveit"]["launch"], ep_dir / "moveit.log")
        cs = wait_controllers(moveit, float(bc["moveit"]["ready_timeout_s"]), bc["moveit"]["spawner_fallback"])
        (ep_dir / "controllers.txt").write_text(cs.get("list", ""))
        row["spawner_fallback"] = cs.get("spawner_fallback")
        if not cs["ok"]:
            raise SetupFailure(f"controllers_{cs['reason']}")
        log(f"seed {seed}: controllers ready ({time.time() - t0:.0f} s)")
        # 3. egocentric video for the whole episode
        rec = start([sys.executable, str(HERE / "record_video.py"), "--topic", bc["video"]["topic"],
                     "--out", str(ep_dir / "egocentric")], ep_dir / "record_video.log")
        # 4. the episode, in its own process (moveit_py and the ROS node live and die with it)
        ep = start([sys.executable, str(HERE / "run_episode.py"), "--config", bc["deploy_config"],
                    "--out", str(ep_dir / "session"), "--seed", str(seed),
                    "--final-settle-s", str(bc["final_settle_s"])], ep_dir / "episode.log", cwd=REPO)
        try:
            ep.wait(timeout=float(bc["episode_timeout_s"]))
        except subprocess.TimeoutExpired:
            log(f"seed {seed}: episode timeout, stopping it")
            stop(ep, "episode", wait_s=10)
            row["failure"] = "timeout"
        epj = ep_dir / "session" / "episode.json"
        if epj.is_file():
            e = json.loads(epj.read_text())
            row.update({k: e.get(k) for k in ("arm_S1", "arm_S2", "plan_tried_S1", "plan_tried_S2", "run_S1", "run_S2",
                                              "lift_S1", "lift_S2", "opening_after_S1_m", "error", "final_openings_m",
                                              "ros_t_start", "ros_t_end", "ros_duration_s",
                                              "wall_t_end_iso", "wall_duration_s", "real_time_factor")})
            row["failure"] = row.get("failure") or e.get("failure")
            row["stages_done"] = [s["stage"] for s in e.get("stages", [])]
        else:
            row["failure"] = row.get("failure") or "no_episode_record"
    except SetupFailure as ex:                               # simulator / controllers did not come up
        row["failure"] = str(ex)
    except Exception as ex:                                  # noqa: BLE001 (runner bug: recorded, next seed)
        row["failure"] = f"runner_error: {ex!r}"
    finally:
        # 5. stop in reverse order; the recorder muxes its video on SIGINT
        stop(rec, "recorder", wait_s=90)
        stop(moveit, "moveit", wait_s=20)
        stop(isaac, "isaac", wait_s=40)
        row["wall_s"] = round(time.time() - t0, 1)
    return score(ep_dir, bc, row)


def score(ep_dir: Path, bc, row) -> dict:
    """Success from the episode's files: the last logged mug pose (the arms held still for final_settle_s before Isaac
    was stopped), the layout record and the final gripper openings. Writes success.json; returns the updated row."""
    root = Path(os.path.expanduser(bc["isaac"]["root"]))
    try:
        layout = json.loads((ep_dir / "layout.json").read_text())
        mid = layout["layout"]["object"]["asset"].split("base")[-1]
        md = root / "assets/robotwin/objects" / layout["layout"]["object"]["asset"].split("/")[0] / f"model_data{mid}.json"
        res = evaluate(layout, read_pose_log(ep_dir / "object_pose.jsonl"), mug_bottom_model(md),
                       row.get("final_openings_m") or {"left": None, "right": None},
                       float(bc["success"]["gripper_open_min_m"]))
        res.update({"layout_arm": layout["layout"]["arm"], "mug": layout["layout"]["object"]["asset"],
                    "box_scale": layout["layout"]["box_scale"]})
    except Exception as ex:                                  # noqa: BLE001 (recorded)
        res = {"success": False, "reason": f"evaluation failed: {ex!r}"}
    (ep_dir / "success.json").write_text(json.dumps(res, indent=1))
    row["result"] = res
    row["success"] = bool(res.get("success"))
    row["video"] = str(ep_dir / "egocentric.mp4") if (ep_dir / "egocentric.mp4").is_file() else None
    return row


def summarize(out: Path, rows):
    n = len(rows)
    k = sum(r["success"] for r in rows)
    fails = {}
    for r in rows:
        if not r["success"]:
            cat = r.get("failure") or "completed_not_success"
            fails[cat] = fails.get(cat, 0) + 1
    lifted = sum(bool(r.get("result", {}).get("lifted")) for r in rows)
    tipped = sum(bool(r.get("result", {}).get("tipped")) for r in rows)
    s = {"episodes": n, "successes": k, "success_rate": round(k / n, 3) if n else None, "wilson95": wilson(k, n),
         "mug_lifted_upright_5cm": lifted, "mug_tipped_over": tipped, "failures": fails,
         "mean_wall_s": round(sum(r["wall_s"] for r in rows) / n, 1) if n else None, "seeds": [r["seed"] for r in rows]}
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    lines = [f"# place_mug_cardbox, Isaac Sim, {n} scene seeds", "",
             f"Success {k}/{n} ({s['success_rate']}), Wilson 95 % [{s['wilson95'][0]}, {s['wilson95'][1]}]; "
             f"mug lifted upright > 5 cm in {lifted}/{n}; mug ends on its side in {tipped}/{n}.", "",
             "| seed | mug | arm (layout / used) | result | failure | inside xy | on floor | upright | grippers open | upright rise (m) | wall (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        x = r.get("result", {})
        lines.append(f"| {r['seed']} | {x.get('mug', '')} | {x.get('layout_arm', '')} / {r.get('arm_S1', '')} | "
                     f"{'success' if r['success'] else 'fail'} | {r.get('failure') or ''} | {x.get('inside_xy', '')} | "
                     f"{x.get('on_floor', '')} | {x.get('upright', '')} | {x.get('grippers_open', '')} | "
                     f"{x.get('max_bottom_rise_m', '')} | {r.get('wall_s', '')} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PKG / "config" / "batch_isaac_mug.yaml"))
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="override the config's seeds (<= 200)")
    ap.add_argument("--out", default=None, help="batch folder (default <out_root>/batch_<timestamp>)")
    ap.add_argument("--resume", action="store_true", help="skip seeds that already have a success.json in --out")
    ap.add_argument("--dry-run", action="store_true", help="config, layouts and inputs only; nothing is started")
    ap.add_argument("--rescore", action="store_true", help="re-score the seeds in --out/results.jsonl from their "
                    "files (layout, pose log, openings) and rewrite results + summary; nothing is started")
    a = ap.parse_args()
    bc = yaml.safe_load(open(a.config))
    seeds = a.seeds if a.seeds is not None else bc["seeds"]
    if not (1 <= len(seeds) <= 200 and len(set(seeds)) == len(seeds) and all(0 <= s < 100000 for s in seeds)):
        raise SystemExit("seeds: 1-200 distinct values in [0, 100000)")
    dc = load_config(bc["deploy_config"])
    root = Path(os.path.expanduser(bc["isaac"]["root"]))
    if a.dry_run:
        # layouts of every seed through run_simulation.py --dry-run (no Isaac): mug model, arm, missing inputs
        rows = []
        for sd in seeds:
            r = subprocess.run([sys.executable, "scripts/run_simulation.py", "--task", bc["task"], "--seed", str(sd),
                                "--dry-run"], cwd=root, capture_output=True, text=True, env=isaac_env())
            d = json.loads(r.stdout)
            rows.append({"seed": sd, "mug": d["layout"]["object"]["asset"], "arm": d["layout"]["arm"],
                         "box_scale": round(d["layout"]["box_scale"], 3), "missing": d["missing"]})
        print(json.dumps({"deploy_config": bc["deploy_config"], "vla_calls": dc["execution"]["vla_calls"],
                          "vla_port_open": port_open(dc["vla"]["port"]), "seeds": rows}, indent=1))
        return 0
    if a.rescore:
        out = Path(a.out)
        rows = [score(Path(r["dir"]).resolve(), bc, r) for r in
                (json.loads(l) for l in (out / "results.jsonl").read_text().splitlines())]
        (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        log(f"rescored: {json.dumps(summarize(out, rows))}")
        return 0
    if not port_open(dc["vla"]["port"]):
        raise SystemExit(f"nothing listens on localhost:{dc['vla']['port']} (ssh tunnel to the SmolVLA server?)")
    out = Path(a.out or os.path.join(bc["out_root"], time.strftime("batch_%Y%m%d_%H%M%S")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "batch_config.yaml").write_text(yaml.safe_dump({**bc, "seeds": seeds}))
    res_path = out / "results.jsonl"
    rows = [json.loads(l) for l in res_path.read_text().splitlines()] if (a.resume and res_path.is_file()) else []
    done = {r["seed"] for r in rows}
    for sd in seeds:
        if sd in done:
            log(f"seed {sd}: done before, skipped")
            continue
        log(f"=== seed {sd} ({len(rows) + 1}/{len(seeds)})")
        row = run_seed(sd, bc, dc, out / f"seed_{sd:03d}")
        rows.append(row)
        with open(res_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        log(f"seed {sd}: {'SUCCESS' if row['success'] else 'fail'} failure={row.get('failure')} "
            f"rise={row.get('result', {}).get('max_bottom_rise_m')}")
        # deployment end and duration in both clocks; seed_wall also counts Isaac / MoveIt start-up and shutdown
        log(f"seed {sd}: end ros_t={row.get('ros_t_end')} s wall={row.get('wall_t_end_iso')} | deploy "
            f"ros={row.get('ros_duration_s')} s wall={row.get('wall_duration_s')} s rtf={row.get('real_time_factor')} | "
            f"seed_wall={row['wall_s']} s")
        time.sleep(float(bc["cooldown_s"]))
    s = summarize(out, [r for r in rows if r["seed"] in set(seeds)])
    log(f"done: {json.dumps(s)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

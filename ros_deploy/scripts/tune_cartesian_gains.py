#!/usr/bin/env python3
"""Tune the task-space kp / kd of left_ and right_cartesian_controller on one scene seed, one trial at a time.

For every trial in the trials file: write its kp / kd into the two Cartesian controller blocks of
prismatic_fr3_duo_moveit_config/config/ros2_controllers.yaml (only those four lines change; the install folder links
to the source file, so MoveIt picks it up on its next launch), run run_batch.py for the seed (Isaac -> MoveIt ->
run_episode -> success check, strictly sequential), then read how well the arm followed the VLA targets:
  * track_err_m / _deg at every policy query: measured TCP vs the target being sent at that moment (S1 and S2),
  * starved_s: time the queue ran empty, safety stops, the grasp (opening after S1) and the ground-truth outcome.
Rows go to <out>/tune.jsonl, a table to <out>/tune.md. The original yaml is restored at the end unless --keep-last.

  source ros_deploy/env/ros_env.sh
  python3 ros_deploy/scripts/tune_cartesian_gains.py --trials ros_deploy/config/tune_gains_stage1.yaml --out runs/ros_deploy/tune_gains
  python3 ros_deploy/scripts/tune_cartesian_gains.py --trials ... --dry-run     # parse and show the yaml edits only
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]   # ros_deploy/scripts -> repo root
CTRL_YAML = Path("~/Projects/dual_arm_ws/src/prismatic_fr3_duo_moveit_config/config/ros2_controllers.yaml").expanduser()
BLOCKS = ("left_cartesian_controller", "right_cartesian_controller")


def set_gains(text: str, kp, kd) -> str:
    """Replace the `kp:` and `kd:` lines under `task:` of both Cartesian controller blocks (nothing else)."""
    out, n = [], 0
    block = None
    for line in text.splitlines(keepends=True):
        m = re.match(r"^(\w+):\s*$", line)                 # top-level key starts a block
        if m:
            block = m.group(1)
        if block in BLOCKS and re.match(r"^\s+kp:\s*\[", line):
            line = re.sub(r"\[.*\]", "[" + ", ".join(f"{v:.1f}" for v in kp) + "]", line); n += 1
        elif block in BLOCKS and re.match(r"^\s+kd:\s*\[", line):
            line = re.sub(r"\[.*\]", "[" + ", ".join(f"{v:.1f}" for v in kd) + "]", line); n += 1
        out.append(line)
    if n != 4:
        raise RuntimeError(f"expected 4 kp/kd lines in {BLOCKS}, replaced {n}")
    return "".join(out)


def metrics(ep_dir: Path) -> dict:
    """Tracking of the VLA targets and the outcome of one seed folder."""
    r = {}
    errs_m, errs_deg, starved = [], [], 0.0
    for sid in ("S1", "S2"):
        f = ep_dir / "session" / f"run_{sid}.json"
        if not f.is_file():
            continue
        d = json.loads(f.read_text())
        steps = d.get("steps") or []
        e_m = [s["track_err_m"] for s in steps[1:] if s.get("track_err_m") is not None]   # query 0: arm at rest
        e_d = [s["track_err_deg"] for s in steps[1:] if s.get("track_err_deg") is not None]
        errs_m += e_m; errs_deg += e_d
        starved += float(d.get("starved_s_total") or 0.0)
        r[f"n_queries_{sid}"] = len(steps)
        r[f"track_mean_mm_{sid}"] = round(1e3 * float(np.mean(e_m)), 2) if e_m else None
        r[f"safety_{sid}"] = d.get("safety_stop")
    if errs_m:
        r["track_mean_mm"] = round(1e3 * float(np.mean(errs_m)), 2)
        r["track_p95_mm"] = round(1e3 * float(np.percentile(errs_m, 95)), 2)
        r["track_mean_deg"] = round(float(np.mean(errs_deg)), 2)
        r["track_p95_deg"] = round(float(np.percentile(errs_deg, 95)), 2)
    r["starved_s"] = round(starved, 2)
    rows = (ep_dir.parent / "results.jsonl").read_text().splitlines()
    row = json.loads(rows[-1]) if rows else {}
    res = row.get("result", {})
    r.update({"success": row.get("success"), "failure": row.get("failure"),
              "opening_after_S1_m": row.get("opening_after_S1_m"), "rise_m": res.get("max_bottom_rise_m"),
              "lifted": res.get("lifted"), "tipped": res.get("tipped"), "inside_xy": res.get("inside_xy"),
              "rtf": row.get("real_time_factor"), "wall_s": row.get("wall_s")})
    return r


def write_md(out: Path, rows):
    cols = ["name", "kp", "kd", "success", "failure", "lifted", "rise_m", "opening_after_S1_m", "track_mean_mm",
            "track_p95_mm", "track_mean_deg", "track_p95_deg", "starved_s"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c)) for c in cols) + " |")
    (out / "tune.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", required=True, help="yaml: seed, batch_config, trials: [{name, kp: [6], kd: [6]}]")
    ap.add_argument("--out", required=True, help="tuning folder (trials append to tune.jsonl)")
    ap.add_argument("--keep-last", action="store_true", help="leave the last trial's gains in the yaml")
    ap.add_argument("--dry-run", action="store_true", help="validate the trials and the yaml edit only")
    a = ap.parse_args()
    spec = yaml.safe_load(Path(a.trials).read_text())
    trials = spec["trials"]
    if not 1 <= len(trials) <= 20:
        raise SystemExit("1..20 trials per call")
    for t in trials:
        if len(t["kp"]) != 6 or len(t["kd"]) != 6 or min(t["kp"] + t["kd"]) <= 0 or max(t["kp"]) > 10000:
            raise SystemExit(f"trial {t['name']}: kp / kd need 6 positive values (kp <= 1e4)")
    original = CTRL_YAML.read_text()
    if a.dry_run:
        for t in trials:
            new = set_gains(original, t["kp"], t["kd"])
            print(t["name"], "->", [l.strip() for l in new.splitlines() if re.match(r"^\s+k[pd]:\s*\[", l)][:2])
        return 0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "ros2_controllers.original.yaml").write_text(original) if not (out / "ros2_controllers.original.yaml").exists() else None
    rows = [json.loads(l) for l in (out / "tune.jsonl").read_text().splitlines()] if (out / "tune.jsonl").is_file() else []
    seed = int(spec.get("seed", 0))
    try:
        for t in trials:
            # 1. only kp / kd of the two Cartesian controllers change
            CTRL_YAML.write_text(set_gains(original, t["kp"], t["kd"]))
            ep_batch = out / t["name"]
            print(f"[tune {time.strftime('%H:%M:%S')}] {t['name']}: kp {t['kp']} kd {t['kd']}", flush=True)
            # 2. one full episode of the seed (run_batch starts and stops Isaac / MoveIt itself)
            subprocess.run([sys.executable, str(REPO / "ros_deploy/scripts/run_batch.py"), "--config",
                            spec.get("batch_config", "ros_deploy/config/batch_isaac_mug.yaml"),
                            "--seeds", str(seed), "--out", str(ep_batch)], cwd=REPO)
            # 3. tracking + outcome
            r = {"name": t["name"], "kp": t["kp"], "kd": t["kd"], "seed": seed,
                 **metrics(ep_batch / f"seed_{seed:03d}")}
            rows.append(r)
            with open(out / "tune.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
            write_md(out, rows)
            print(f"[tune] {t['name']}: " + json.dumps({k: r.get(k) for k in (
                "success", "failure", "lifted", "rise_m", "opening_after_S1_m", "track_mean_mm", "track_p95_mm",
                "track_mean_deg", "starved_s")}), flush=True)
    finally:
        if not a.keep_last:
            CTRL_YAML.write_text(original)                 # leave the controller file as found
    return 0


if __name__ == "__main__":
    sys.exit(main())

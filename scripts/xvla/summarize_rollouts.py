#!/usr/bin/env python3
"""Summarise paired rollout batches (policy x entry source) into paper tables: Markdown, HTML and JSON.

Each batch is a directory of <task>/seed<S>_<entry>_entry/rollout.json (scripts/xvla/run_policy_rollouts.sh)
or <task>/seed<S>_predicted_entry/rollout.json (earlier batches). Reported per batch:
  success per task and overall (Wilson 95% CI); paired agreement between policies under the same entry;
  phase 1: planner success, predicted-entry error vs the demo entry, planning time;
  phase 2 on successful episodes: policy queries, executed waypoints, sim steps, wall time to success;
  inference latency per query (median, first query of each episode excluded: JIT / warm-up), query rate
  and action rate (chunk length / latency).

  python3 scripts/xvla/summarize_rollouts.py --batch "X-VLA|exact=runs/rollouts_xvla_oracle" \\
      --batch "X-VLA|predicted=runs/multitask_rollouts" --batch "pi0.5|exact=runs/rollouts_pi05_oracle" \\
      --batch "pi0.5|predicted=runs/pi05_rollouts" --out runs/policy_comparison
"""

import argparse
import glob
import json
import math
import os
import re

import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def load(root):
    rows = {}
    for f in glob.glob(os.path.join(root, "*", "seed*_entry", "rollout.json")):
        task, sd = f.split(os.sep)[-3], f.split(os.sep)[-2]
        seed = int(re.match(r"seed(\d+)_", sd).group(1))
        r = json.load(open(f))
        p1, p2 = r.get("phase1", {}), r.get("phase2", {})
        rows[(task, seed)] = {
            "success": bool(r.get("success")), "plan_ok": bool(p1.get("ok")),
            "entry_err": p1.get("target_vs_oracle_entry_m"), "plan_time": p1.get("time_s"),
            "queries": p2.get("queries"), "sim_steps": p2.get("sim_steps"), "waypoints": p2.get("waypoints_executed"),
            "p2_time": p2.get("time_s"), "lat": p2.get("latency_s"), "lat_mean": p2.get("latency_s_mean"),
            "chunk": p2.get("exec_steps_per_chunk")}
    return rows


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def fmt(x, nd=1, unit=""):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}{unit}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", action="append", required=True, help='"<policy>|<entry>=<dir>"')
    ap.add_argument("--chunk-len", type=int, default=30, help="actions per predicted chunk (for the action rate)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    batches = {}
    for b in a.batch:
        key, d = b.split("=", 1)
        pol, ent = key.split("|")
        batches[(pol, ent)] = load(d)
    keys = sorted(set.intersection(*[set(v) for v in batches.values()]))     # paired: seeds present everywhere
    tasks = sorted({k[0] for k in keys})
    cols = list(batches)
    os.makedirs(a.out, exist_ok=True)
    res = {"n_paired": len(keys), "batches": [f"{p}|{e}" for p, e in cols], "per_task": {}, "overall": {}, "paired": {}}

    # ---- success table
    md = [f"Paired episodes: {len(keys)} ({len(tasks)} tasks, same seeds / scenes for every column)\n",
          "| Task | " + " | ".join(f"{p} ({e} entry)" for p, e in cols) + " |", "|---|" + "---|" * len(cols)]
    for t in tasks:
        ks = [k for k in keys if k[0] == t]
        cells = []
        for c in cols:
            s = sum(batches[c][k]["success"] for k in ks)
            cells.append(f"{s}/{len(ks)}")
            res["per_task"].setdefault(t, {})[f"{c[0]}|{c[1]}"] = [s, len(ks)]
        md.append(f"| {t} | " + " | ".join(cells) + " |")
    cells = []
    for c in cols:
        s = sum(batches[c][k]["success"] for k in keys)
        lo, hi = wilson(s, len(keys))
        cells.append(f"**{s}/{len(keys)} ({100 * s / len(keys):.0f}%)** [{100 * lo:.0f}–{100 * hi:.0f}]")
        res["overall"][f"{c[0]}|{c[1]}"] = {"success": s, "n": len(keys), "rate": s / len(keys), "wilson95": [lo, hi]}
    md.append("| **Overall** (95% Wilson CI) | " + " | ".join(cells) + " |")

    # ---- paired agreement between policies under the same entry source
    md += ["", "| Entry | Both succeed | Only " + " | Only ".join(sorted({c[0] for c in cols})) + " | Neither |",
           "|---|---|" + "---|" * len({c[0] for c in cols}) + "---|"]
    for ent in sorted({c[1] for c in cols}):
        pols = sorted(p for p, e in cols if e == ent)
        if len(pols) != 2:
            continue
        A, B = batches[(pols[0], ent)], batches[(pols[1], ent)]
        both = sum(A[k]["success"] and B[k]["success"] for k in keys)
        oa = sum(A[k]["success"] and not B[k]["success"] for k in keys)
        ob = sum(B[k]["success"] and not A[k]["success"] for k in keys)
        nei = len(keys) - both - oa - ob
        md.append(f"| {ent} | {both} | {oa} | {ob} | {nei} |")
        res["paired"][ent] = {"both": both, f"only_{pols[0]}": oa, f"only_{pols[1]}": ob, "neither": nei}

    # ---- efficiency / timing table
    md += ["", "| Metric | " + " | ".join(f"{p} ({e})" for p, e in cols) + " |", "|---|" + "---|" * len(cols)]
    metrics = {}
    for c in cols:
        R = [batches[c][k] for k in keys]
        S = [r for r in R if r["success"]]
        lat = [x for r in R if r["lat"] for x in r["lat"][1:]]               # drop each episode's first query
        lat_med = med(lat) if lat else med([r["lat_mean"] for r in R])
        m = {"planner_success": sum(r["plan_ok"] for r in R) / len(R),
             "entry_err_cm_median": None if c[1] == "exact" else (lambda v: v * 100 if v is not None else None)(
                 med([r["entry_err"] for r in R if r["plan_ok"]])),
             "plan_time_s_mean": mean([r["plan_time"] for r in R]),
             "queries_to_success_mean": mean([r["queries"] for r in S]),
             "waypoints_to_success_mean": mean([r["waypoints"] for r in S]),
             "sim_steps_to_success_mean": mean([r["sim_steps"] for r in S]),
             "phase2_time_to_success_s_mean": mean([r["p2_time"] for r in S]),
             "latency_ms_median": None if lat_med is None else 1000 * lat_med,
             "latency_ms_p90": float(np.percentile(lat, 90)) * 1000 if lat else None,
             "query_rate_hz": None if not lat_med else 1 / lat_med,
             "action_rate_hz": None if not lat_med else a.chunk_len / lat_med,
             "latency_source": "per-query (first excluded)" if lat else "episode means"}
        metrics[c] = m
        res["overall"][f"{c[0]}|{c[1]}"].update(m)
    rows = [("Planner reached entry", "planner_success", lambda v: f"{100 * v:.0f}%"),
            ("Predicted entry error vs demo (median, cm)", "entry_err_cm_median", lambda v: fmt(v, 1)),
            ("Planning time (s, mean)", "plan_time_s_mean", lambda v: fmt(v, 1)),
            ("Policy queries to success (mean)", "queries_to_success_mean", lambda v: fmt(v, 1)),
            ("Executed waypoints to success (mean)", "waypoints_to_success_mean", lambda v: fmt(v, 0)),
            ("Sim steps to success (mean)", "sim_steps_to_success_mean", lambda v: fmt(v, 0)),
            ("Phase-2 wall time to success (s, mean)", "phase2_time_to_success_s_mean", lambda v: fmt(v, 1)),
            ("Inference latency (ms, median)", "latency_ms_median", lambda v: fmt(v, 0)),
            ("Inference latency (ms, p90)", "latency_ms_p90", lambda v: fmt(v, 0)),
            ("Query rate (Hz)", "query_rate_hz", lambda v: fmt(v, 1)),
            (f"Action rate (Hz, {a.chunk_len}-step chunk)", "action_rate_hz", lambda v: fmt(v, 0))]
    for name, k, f in rows:
        md.append(f"| {name} | " + " | ".join(f(metrics[c][k]) if metrics[c][k] is not None else "–" for c in cols) + " |")

    text = "\n".join(md) + "\n"
    open(os.path.join(a.out, "comparison.md"), "w").write(text)
    json.dump(res, open(os.path.join(a.out, "comparison.json"), "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()

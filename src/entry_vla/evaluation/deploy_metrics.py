"""Trial-level metrics of deployment runs (scripts/deploy/run_robotwin_deploy.py records).

Every trial that was started counts in the denominator: errors, entry failures, planner failures (including skills
whose ranked candidates were all rejected), arrival failures and timeouts are failures, never dropped.
Success = the simulator task predicate at the end of the trial (labelling only; no component reads it).

Per condition (entry selector): successes / trials with a Wilson 95 % interval, the per-seed outcomes, time per trial
including failures (simulated and wall), latency (VLA queries, entry selection), and failure categories.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Iterable, Optional

import numpy as np


def wilson(k: int, n: int, z: float = 1.959964) -> Dict[str, Any]:
    """Wilson score interval for k successes in n trials (95 % by default)."""
    if n <= 0:
        return {"k": k, "n": n, "rate": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": int(k), "n": int(n), "rate": p, "lo": max(0.0, c - h), "hi": min(1.0, c + h)}


def failure_category(rec: Dict[str, Any]) -> Optional[str]:
    """None for a success; else one category from the trial's termination and its skills."""
    if (rec.get("task_success_predicate") or {}).get("value"):
        return None
    if rec.get("terminated_by") == "error" or "error" in rec and not rec.get("skills"):
        return "error"
    why = str(rec.get("terminated_by") or "")
    if why.startswith("skill_failed:"):
        reason = why.split(":", 2)[2] if why.count(":") >= 2 else why
        if reason.startswith("planning:"):
            return "planning:all_candidates_rejected" if "candidates_rejected" in reason else "planning"
        if reason.startswith("entry:"):
            return "entry_selection"
        if reason.startswith("transit:"):
            return "transit_not_arrived"
        if reason.startswith("monitor:failure"):
            return "termination_rule_failure"
        if reason.startswith("vla:timeout"):
            return "vla_timeout"
        return reason.split(":")[0] or "skill_failed"
    if why in ("episode:timeout", "env_truncated", "env_terminated"):
        return why
    if why == "plan:blocked":
        return "plan_blocked"
    return "task_predicate_false"          # every skill ended, but the simulator says the task is not done


def _skill_list(rec):
    return rec.get("skills") or []


def summarize(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    recs = list(records)
    n = len(recs)
    ok = [bool((r.get("task_success_predicate") or {}).get("value")) for r in recs]
    vla_lat, entry_wall, entry_server, sel_rank, rejected = [], [], [], [], 0
    for r in recs:
        for q in r.get("policy_queries") or []:
            if q.get("server_latency_s") is not None:
                vla_lat.append(float(q["server_latency_s"]))
        for s in _skill_list(r):
            m = s.get("motion") or {}
            e = m.get("entry") or {}
            if "wall_s" in e:
                entry_wall.append(float(e["wall_s"]))
            for sel in ((e.get("info") or {}).get(k) or {} for k in ("predicted", "nearest_demo")):
                for v in sel.values():
                    if v.get("predictor_server_s") is not None:
                        entry_server.append(float(v["predictor_server_s"]))
            for a, rk in (e.get("selected_rank") or {}).items():
                sel_rank.append(int(rk))
            for a, tried in (m.get("candidates_tried") or {}).items():
                rejected += sum(1 for t in tried if not t["ok"])
    sim = [float(r.get("sim_time_s") or 0.0) for r in recs]
    wall = [float(r.get("wall_time_s") or 0.0) for r in recs]
    stat = lambda x: ({"mean": float(np.mean(x)), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)),  # noqa: E731
                       "n": len(x)} if len(x) else None)
    return {"trials": n, "success": wilson(sum(ok), n),
            "per_seed": [{"scene": r.get("scene"), "seed": r.get("seed"), "trial": r.get("trial", 0),
                          "success": s, "failure": failure_category(r)} for r, s in zip(recs, ok)],
            "failure_categories": dict(Counter(c for c in map(failure_category, recs) if c)),
            "time_per_trial_incl_failures": {"sim_s": stat(sim), "wall_s": stat(wall)},
            # local = robot computer (sim, SmolVLA server, entry predictor child); server = calls to a remote model
            # server (the q38 detector's Qwen3.8 HTTP calls, included in the entry wall time as well)
            "latency": {"local": {"vla_query_s": stat(vla_lat), "entry_selection_wall_s": stat(entry_wall)},
                        "server": {"entry_detector_http_s": stat(entry_server)}},
            "entry_candidates": {"selected_rank": dict(Counter(sel_rank)), "rejected_by_planner": rejected},
            "note": "success = simulator task predicate (labelling only); every started trial is in the denominator"}


def markdown(name: str, s: Dict[str, Any]) -> str:
    w = s["success"]
    rate = "n/a" if w["rate"] is None else f"{w['k']}/{w['n']} = {w['rate']:.2f} (Wilson 95 % [{w['lo']:.2f}, {w['hi']:.2f}])"
    t = s["time_per_trial_incl_failures"]
    lines = [f"### {name}", f"- success: {rate}",
             f"- failures: {s['failure_categories'] or 'none'}",
             f"- time per trial incl. failures: sim {_fmt(t['sim_s'])}, wall {_fmt(t['wall_s'])}",
             f"- latency, local: VLA query {_fmt(s['latency']['local']['vla_query_s'])}, entry selection "
             f"{_fmt(s['latency']['local']['entry_selection_wall_s'])}",
             f"- latency, server: entry detector HTTP {_fmt(s['latency']['server']['entry_detector_http_s'])}",
             f"- entry candidates: selected rank {s['entry_candidates']['selected_rank']}, rejected by the planner "
             f"{s['entry_candidates']['rejected_by_planner']}",
             "- per seed: " + ", ".join(f"{p['scene']}#{p['trial']}={'ok' if p['success'] else p['failure']}"
                                       for p in s["per_seed"])]
    return "\n".join(lines)


def _fmt(st: Optional[Dict[str, Any]]) -> str:
    return "n/a" if not st else f"mean {st['mean']:.2f} s, median {st['median']:.2f} s, p95 {st['p95']:.2f} s (n={st['n']})"

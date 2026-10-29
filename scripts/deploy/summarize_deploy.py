#!/usr/bin/env python3
"""Summarise deployment episodes (run_robotwin_deploy.py output): task success and the outcome of every skill.

Per skill: the runtime outcome (monitor success, monitor failure, VLA timeout, planning / arrival failure, not started),
the VLA time, the transit arrival error, and a SIM CHECK from privileged simulator state (oracle, diagnostics only;
never used by the runtime): grasp = the object touches that arm's links and rose > 2 cm since the handoff;
place-kind = that arm's gripper is open (closedness < 0.2) and the object went down > 2 cm since the handoff (open
fingers may still touch it: the VLA phase ends at the release, the retreat belongs to the planner); the last
place-kind skill also needs the task predicate. Gripper closedness: diagnostics 'gripper_width' when recorded, else
the policy client's measured closedness at its last query of the skill.
The object is the task actor whose name (underscores read as spaces, longest first) occurs in the node's object text
(e.g. "mug", "left_shoe").

  python scripts/deploy/summarize_deploy.py runs/deploy/hanging_mug_robotwin      # -> summary.md beside the records
"""

import argparse
import glob
import json
import os


def closedness_at_end(rec, arm, queries):
    w = ((rec.get("oracle_diagnostics_at_end") or {}).get("gripper_width") or {}).get(arm)
    if w is not None:
        return 1.0 - w / 0.08
    q = [x for x in queries if x["arm"] == arm and x["step"] <= rec.get("end_step", -1)]
    return q[-1]["closedness_now"] if q else None


def sim_check(rec, node_kind, arm, last_place, queries=()):
    h, e = rec.get("oracle_diagnostics_at_handoff"), rec.get("oracle_diagnostics_at_end")
    if not h or not e:
        return None
    actor = next((k for k in sorted(e["actor_xyz"], key=len, reverse=True)
                  if k.replace("_", " ") in rec["object"].lower()), None)
    if actor is None:
        return None
    if node_kind == "grasp":
        return actor in e["touching"][arm] and e["actor_xyz"][actor][2] - h["actor_xyz"][actor][2] > 0.02
    if node_kind == "place":
        c = closedness_at_end(rec, arm, queries)
        ok = c is not None and c < 0.2 and e["actor_xyz"][actor][2] - h["actor_xyz"][actor][2] < -0.02
        return ok and e["task_success"] if last_place else ok
    return None


def outcome(rec):
    t = rec.get("terminated_by") or ""
    return {"monitor:success": "success", "monitor:failure": "monitor: failure", "vla:timeout": "VLA timeout",
            "transit:not_arrived": "not arrived", "vla:open_loop_steps": "open loop (unjudged)"}.get(t, t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="markdown path (default: <run_dir>/summary.md)")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.run_dir, "episode_*.json")), key=lambda p: int(p.split("_")[-1][:-5]))
    eps = [json.load(open(p)) for p in files]
    if not eps:
        raise SystemExit(f"no episode_*.json in {a.run_dir}")
    graph = json.load(open(eps[0]["graph"]))
    nodes = graph["nodes"]
    places = [n["id"] for n in nodes if n["kind"] == "place"]
    head = ["episode", "seed", "task success"] + [f"{n['id']} {n['skill']} ({'+'.join(n['arms'])})" for n in nodes]
    rows, n_task, per_skill = [], 0, {n["id"]: [0, 0, 0] for n in nodes}   # monitor success, sim ok, started
    for ep in eps:
        recs = {r["id"]: r for r in ep.get("skills", [])}
        ok = bool(ep.get("task_success_predicate", {}).get("value"))
        n_task += ok
        cells = []
        for n in nodes:
            r = recs.get(n["id"])
            if r is None:
                cells.append("not started" if "error" not in ep else "error")
                continue
            per_skill[n["id"]][2] += 1
            per_skill[n["id"]][0] += r.get("success") is True
            sc = sim_check(r, n["kind"], n["arms"][0], places and n["id"] == places[-1], ep.get("policy_queries", []))
            per_skill[n["id"]][1] += sc is True
            vla = (r.get("vla") or {}).get("sim_time_s")
            arr = r.get("arrival") or {}
            err = max((v["pos_err_m"] for v in arr.values()), default=None)
            cells.append(f"{outcome(r)}" + (f", VLA {vla:.1f}s" if vla is not None else "")
                         + (f", arrival {100 * err:.1f}cm" if err is not None else "")
                         + ("" if sc is None else f", sim: {'ok' if sc else 'NOT ok'}"))
        rows.append([str(ep["episode"]), str(ep["seed"]), "yes" if ok else "no"] + cells)
    md = [f"# Deployment: {eps[0].get('task')} ({len(eps)} episodes)", "",
          f"Instruction: \"{graph['instruction']}\"", "",
          f"**Task success (simulator predicate): {n_task}/{len(eps)}**", "",
          "Labels: " + "; ".join(eps[0].get("labels", [])), "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", "Per skill (over episodes where it started): monitor-accepted / sim check ok / started", ""]
    md += [f"- {n['id']} {n['skill']} ({'+'.join(n['arms'])}): {per_skill[n['id']][0]} / {per_skill[n['id']][1]} / "
           f"{per_skill[n['id']][2]}" for n in nodes]
    md += ["", "Outcome = what the runtime decided (monitor success / failure, VLA time budget, planner). sim = privileged "
           "simulator check (grasp: object touches the arm and rose > 2 cm; place: gripper open and object lowered > 2 cm; "
           "last place also needs the task predicate); diagnostics only, never seen by the runtime."]
    out = a.out or os.path.join(a.run_dir, "summary.md")
    open(out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

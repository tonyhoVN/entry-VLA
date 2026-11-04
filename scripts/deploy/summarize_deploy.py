#!/usr/bin/env python3
"""Summarise deployment episodes (run_robotwin_deploy.py output): task success and the outcome of every skill.

Per episode, a table of the two phases of every skill: motion (entry source and demo frame, the gripper command kept
from the previous VLA phase, planner status, arrival error, steps) and manipulation (VLA instruction, steps, gripper
command at the end, outcome); then the waits for the other arm and the returns home.
Per skill: the runtime outcome (monitor success, monitor failure, VLA timeout, planning / arrival failure, not started),
the VLA time, the transit arrival error, and a SIM CHECK from privileged simulator state (oracle, diagnostics only;
never used by the runtime): grasp = the object touches that arm's links and rose > 2 cm since the handoff;
place-kind = that arm's gripper is open (closedness < 0.2) and the object went down > 2 cm since the handoff (open
fingers may still touch it: the VLA phase ends at the release, the retreat belongs to the planner); the last
place-kind skill also needs the task predicate. Gripper closedness: diagnostics 'gripper_width' when recorded, else
the policy client's measured closedness at its last query of the skill.
The object is the task actor whose name (underscores read as spaces, longest first) occurs in the node's object text
(e.g. "mug", "left_shoe").

  python scripts/deploy/summarize_deploy.py runs/deploy/hanging_mug/robotwin      # -> summary.md beside the records
"""

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from entry_vla.evaluation.deploy_metrics import markdown as metrics_markdown, summarize as trial_metrics  # noqa: E402


def record_files(run_dir):
    """episode_<k>.json, episode_<k>_t<j>.json and seed_<s>_t<j>.json trial records, in scene / trial order."""
    files = [p for p in glob.glob(os.path.join(run_dir, "*.json"))
             if re.fullmatch(r"(episode|seed)_\d+(_t\d+)?\.json", os.path.basename(p))]
    return sorted(files, key=lambda p: (os.path.basename(p).split("_")[0],
                                        [int(x) for x in re.findall(r"\d+", os.path.basename(p))]))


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


def phases(rec):
    """(motion, manipulation) blocks; records written before the split keep these fields at the top level."""
    if "motion" in rec:
        return rec["motion"], rec.get("manipulation") or {}
    return ({k: rec.get(k) for k in ("entry", "plan", "arrival")},
            {"vla": rec.get("vla"), "vla_instruction": rec.get("vla_instruction")})


def phase_rows(ep, nodes):
    """One row per skill: motion (entry source and demo frame, gripper kept, planner, arrival error, steps) and
    manipulation (VLA instruction, steps, gripper at the end, outcome)."""
    rows = []
    for r in ep.get("skills", []):
        mo, ma = phases(r)
        entry = mo.get("entry") or {}
        frames = {a: v.get("frame") for a, v in ((entry.get("info") or {}).get("library_skill") or {}).items()}
        plan = "; ".join(f"{a}: {v.get('reason')}" for a, v in (mo.get("plan") or {}).items()) or "-"
        arr = "; ".join(f"{a}: {100 * v['pos_err_m']:.1f} cm / {v['rot_err_rad']:.2f} rad"
                        for a, v in (mo.get("arrival") or {}).items()) or "-"
        instr = ma.get("vla_instruction")
        instr = "; ".join(f"{a}: {t}" for a, t in instr.items()) if isinstance(instr, dict) else (instr or "-")
        vla = ma.get("vla") or {}
        rows.append([r["id"], r["skill"], "+".join(r["arms"]),
                     f"{entry.get('source', entry.get('error', '-'))}"
                     + (" (" + ", ".join(f"{a} f{f}" for a, f in frames.items()) + ")" if frames else ""),
                     str(mo.get("gripper", "-")), plan, arr,
                     f"{mo.get('start_step', r.get('start_step'))}-{mo.get('end_step', '')}",
                     instr, f"{ma.get('start_step', '')}-{ma.get('end_step', '')}"
                     + (f", {vla['queries']} queries" if vla else ""),
                     str(ma.get("gripper_at_end", "-")), outcome(r)])
    return rows


def outcome(rec):
    t = rec.get("terminated_by") or ""
    return {"monitor:success": "success", "monitor:failure": "monitor: failure", "vla:timeout": "VLA timeout",
            "transit:not_arrived": "not arrived", "vla:open_loop_steps": "open loop (unjudged)"}.get(t, t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="markdown path (default: <run_dir>/summary.md)")
    ap.add_argument("--graph", default=None, help="task_graph.json (default: the path in the episode record)")
    a = ap.parse_args()
    files = record_files(a.run_dir)
    eps = [json.load(open(p)) for p in files]
    if not eps:
        raise SystemExit(f"no episode_*.json in {a.run_dir}")
    gp = a.graph or eps[0]["graph"]
    if not os.path.exists(gp) and "/runs/" in gp:            # a record written on the server, read in a local checkout
        gp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs", gp.split("/runs/", 1)[1])
    graph = json.load(open(gp))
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
            mo, ma = phases(r)
            vla = (ma.get("vla") or {}).get("sim_time_s")
            arr = mo.get("arrival") or {}
            err = max((v["pos_err_m"] for v in arr.values()), default=None)
            cells.append(f"{outcome(r)}" + (f", VLA {vla:.1f}s" if vla is not None else "")
                         + (f", arrival {100 * err:.1f}cm" if err is not None else "")
                         + ("" if sc is None else f", sim: {'ok' if sc else 'NOT ok'}"))
        rows.append([str(ep.get("scene", ep["episode"])) + (f" t{ep['trial']}" if ep.get("trial") else ""),
                     str(ep["seed"]), "yes" if ok else "no"] + cells)
    md = [f"# Deployment: {eps[0].get('task')} ({len(eps)} episodes)", "",
          f"Instruction: \"{graph['instruction']}\"", "",
          f"**Task success (simulator predicate): {n_task}/{len(eps)}**", "",
          "Labels: " + "; ".join(eps[0].get("labels", [])), "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", "Per skill (over episodes where it started): monitor-accepted / sim check ok / started", ""]
    md += [f"- {n['id']} {n['skill']} ({'+'.join(n['arms'])}): {per_skill[n['id']][0]} / {per_skill[n['id']][1]} / "
           f"{per_skill[n['id']][2]}" for n in nodes]
    md += ["", "## Trial metrics (all started trials in the denominator)", "",
           metrics_markdown(str(eps[0].get("entry_condition", "run")), trial_metrics(eps))]
    md += ["", "Outcome = what the runtime decided (monitor success / failure, VLA time budget, planner). sim = privileged "
           "simulator check (grasp: object touches the arm and rose > 2 cm; place: gripper open and object lowered > 2 cm; "
           "last place also needs the task predicate); diagnostics only, never seen by the runtime."]
    head2 = ["skill", "name", "arm", "MOTION entry (demo frame)", "gripper kept", "planner", "arrival error", "steps",
             "MANIPULATION VLA instruction", "steps", "gripper at end", "outcome"]
    for ep in eps:
        md += ["", f"## Episode {ep['episode']} (seed {ep['seed']}): motion and manipulation per skill", "",
               "| " + " | ".join(head2) + " |", "|" + "---|" * len(head2)]
        md += ["| " + " | ".join(x.replace("|", "/") for x in row) + " |" for row in phase_rows(ep, nodes)]
        if ep.get("retract_waits"):
            md += ["", "Waits: " + "; ".join(f"{w['node']} waited for {'+'.join(w['for_arms'])} arm, steps "
                                              f"{w['from_step']}-{w.get('to_step', '?')}" for w in ep["retract_waits"])]
        if ep.get("parks"):
            md += ["Returns home: " + "; ".join(f"{p['arm']} steps {p['start_step']}-{p.get('end_step', '?')}"
                                                for p in ep["parks"])]
    out = a.out or os.path.join(a.run_dir, "summary.md")
    open(out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

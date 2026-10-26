#!/usr/bin/env python3
"""Label counts of skill_library.json files, one row per task (all episodes) plus a total row:
episodes, skills, accepted, needs_review, no_physical_event, two-arm skills (bimanual groups), handovers,
out-of-order skills, and episodes whose Stage 2 failed (Stage 1 file without a library).

  python scripts/phase_split/skill_library_summary.py --tag qwen38_skill_v1 [--tasks lift_pot handover_block]
"""

import argparse
import glob
import json
import os
from collections import Counter

ROOT = "data/entry_process"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="qwen38_skill_v1")
    ap.add_argument("--tasks", nargs="*", help="default: every task with a library")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--json", help="also write the counts here")
    a = ap.parse_args()
    tasks = a.tasks or sorted({p.split(os.sep)[-4] for p in
                               glob.glob(os.path.join(a.root, "skill_library", "*", "*", a.tag, "skill_library.json"))})
    cols = ("episodes", "skills", "accepted", "needs_review", "no_physical_event", "bimanual", "handovers",
            "out_of_order", "stage2_failed")
    rows, total = {}, Counter()
    for t in tasks:
        c = Counter({k: 0 for k in cols})
        libs = sorted(glob.glob(os.path.join(a.root, "skill_library", t, "*", a.tag, "skill_library.json")))
        for p in libs:
            lib = json.load(open(p))
            c["episodes"] += 1
            for s in lib["skills"]:
                c["skills"] += 1
                c[s.get("label") or s.get("status")] += 1
                c["out_of_order"] += bool(s.get("out_of_plan_order"))
            groups = lib.get("bimanual_skills") or []
            c["bimanual"] += len(groups)
            c["handovers"] += sum(g.get("skill") == "handover" for g in groups)
        done = {p.split(os.sep)[-3] for p in libs}
        coarse = glob.glob(os.path.join(a.root, "skill_coarse", t, "*", a.tag + ".json"))
        c["stage2_failed"] = sum(p.split(os.sep)[-2] not in done for p in coarse)
        rows[t] = c
        total.update(c)
    w = max([len(t) for t in tasks] + [5])
    print(f"{'task':<{w}} " + " ".join(f"{k:>{max(len(k), 4)}}" for k in cols))
    for t, c in list(rows.items()) + [("TOTAL", total)]:
        print(f"{t:<{w}} " + " ".join(f"{c[k]:>{max(len(k), 4)}}" for k in cols))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({t: dict(c) for t, c in rows.items()} | {"TOTAL": dict(total)}, f, indent=1)


if __name__ == "__main__":
    main()

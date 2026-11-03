#!/usr/bin/env python3
"""Compare the observation-only Stage 2 (wrist depth ROI + gripper state, scripts/phase_split/wrist_contact_signals.py)
with the simulator-contact Stage 2 (ground truth) on RoboTwin episodes. Both libraries come from the same Stage 1
output and the same code (skill_refine.py without --verify); only the contact signals differ.

Per arm (signals): contact-frame IoU, and interactions (contact runs >= --min-run frames): recall / precision of GT
interactions matched by overlap, and the onset error (frames) of matched ones.
Per skill (libraries, matched by skill id): grounded in both / only GT / only estimate, and for skills grounded in
both: entry frame error, entry TCP position error (m), VLA-phase start / end error, same arm.
Reported per task and in total, for --eval-eps only (dev episodes are for tuning and are listed separately).

  python scripts/phase_split/compare_contact_estimate.py --tag qwen38_skill_v1 --eval-eps 2-19 \\
      --out logs/phase_split/wrist_contact_compare
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path[:0] = [os.path.join(HERE, "..", "..", "src"), HERE]
import event_phase_split as eps  # noqa: E402
from entry_vla.perception import event_segment as es  # noqa: E402
from entry_vla.utils.config import load_config  # noqa: E402

ARMS = ("left", "right")


def eps_range(s):
    a, _, b = s.partition("-")
    return set(range(int(a), int(b or a) + 1))


def runs(m, min_run):
    d = np.diff(np.r_[0, np.asarray(m, int), 0])
    return [(s, e - 1) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if e - s >= min_run]


def contact_masks(states, signals, cfg, P):
    ga, gp, _, _ = eps.signals_from_states(states, cfg)
    wa, wp, _, _ = eps.signals_from_cache(signals, cfg)
    return {arm: (es.label_arm_multi(ga[arm], gp[arm], P).masks["contact"],
                  es.label_arm_multi(wa[arm], wp[arm], P).masks["contact"]) for arm in ARMS}


def arm_metrics(gc, wc, min_run, tol):
    iou_n, iou_d = int((gc & wc).sum()), int((gc | wc).sum())
    G, W = runs(gc, min_run), runs(wc, min_run)
    hit = lambda a, B: [b for b in B if b[0] <= a[1] + tol and a[0] <= b[1] + tol]  # noqa: E731
    onset = [min((b[0] - g[0] for b in hit(g, W)), key=abs) for g in G if hit(g, W)]
    return {"iou_n": iou_n, "iou_d": iou_d, "gt_runs": len(G), "est_runs": len(W),
            "gt_found": sum(bool(hit(g, W)) for g in G), "est_true": sum(bool(hit(w, G)) for w in W), "onset": onset}


def skill_metrics(lg, lw, dt):
    out = []
    W = {s["id"]: s for s in lw["skills"]}
    for s in lg["skills"]:
        w = W.get(s["id"])
        r = {"id": s["id"], "skill": s["skill"], "gt": bool(s.get("phases")), "est": bool(w and w.get("phases"))}
        if r["gt"] and r["est"]:
            vg = [p for p in s["phases"] if p["executor"] == "vla"]
            vw = [p for p in w["phases"] if p["executor"] == "vla"]
            r.update(same_arm=s["arm"] == w["arm"])
            if s.get("entry") and w.get("entry"):
                r["entry_df"] = w["entry"]["frame"] - s["entry"]["frame"]
                r["entry_dp"] = float(np.linalg.norm(np.subtract(w["entry"]["tcp"]["pos"], s["entry"]["tcp"]["pos"])))
            if vg and vw:
                r["vla_start_df"] = vw[0]["start_frame"] - vg[0]["start_frame"]
                r["vla_end_df"] = vw[-1]["end_frame"] - vg[-1]["end_frame"]
        out.append(r)
    return out


def summarize(arm_rows, skill_rows, dt):
    n = lambda k: sum(r[k] for r in arm_rows)  # noqa: E731
    on = np.abs([o for r in arm_rows for o in r["onset"]])
    both = [r for r in skill_rows if r["gt"] and r["est"]]
    ef = np.abs([r["entry_df"] for r in both if "entry_df" in r])
    ep = np.array([r["entry_dp"] for r in both if "entry_dp" in r])
    vs = np.abs([r["vla_start_df"] for r in both if "vla_start_df" in r])
    ve = np.abs([r["vla_end_df"] for r in both if "vla_end_df" in r])
    med = lambda x, k=1.0: float(np.median(x) * k) if len(x) else float("nan")  # noqa: E731
    return {"arms": len(arm_rows), "contact_iou": n("iou_n") / max(1, n("iou_d")),
            "interaction_recall": n("gt_found") / max(1, n("gt_runs")),
            "interaction_precision": n("est_true") / max(1, n("est_runs")),
            "onset_med_frames": med(on), "onset_within_5": float(np.mean(on <= 5)) if len(on) else float("nan"),
            "skills": len(skill_rows), "grounded_gt": sum(r["gt"] for r in skill_rows),
            "grounded_both": len(both), "only_gt": sum(r["gt"] and not r["est"] for r in skill_rows),
            "only_est": sum(r["est"] and not r["gt"] for r in skill_rows),
            "same_arm": float(np.mean([r["same_arm"] for r in both])) if both else float("nan"),
            "entry_med_frames": med(ef), "entry_med_s": med(ef, dt), "entry_within_5": float(np.mean(ef <= 5)) if len(ef) else float("nan"),
            "entry_pos_med_cm": med(ep, 100), "entry_pos_p90_cm": float(np.percentile(ep, 90) * 100) if len(ep) else float("nan"),
            "entry_pos_within_2cm": float(np.mean(ep <= 0.02)) if len(ep) else float("nan"),
            "vla_start_med_frames": med(vs), "vla_end_med_frames": med(ve)}


COLS = [("arms", "{:d}"), ("contact_iou", "{:.2f}"), ("interaction_recall", "{:.2f}"), ("interaction_precision", "{:.2f}"),
        ("onset_med_frames", "{:.0f}"), ("skills", "{:d}"), ("grounded_gt", "{:d}"), ("grounded_both", "{:d}"),
        ("only_gt", "{:d}"), ("only_est", "{:d}"), ("same_arm", "{:.2f}"), ("entry_med_frames", "{:.0f}"),
        ("entry_within_5", "{:.2f}"), ("entry_pos_med_cm", "{:.1f}"), ("entry_pos_p90_cm", "{:.1f}"),
        ("entry_pos_within_2cm", "{:.2f}"), ("vla_start_med_frames", "{:.0f}"), ("vla_end_med_frames", "{:.0f}")]


def table(rows):
    head = ["task"] + [c for c, _ in COLS]
    lines = ["\t".join(head)]
    for name, s in rows:
        lines.append("\t".join([name] + [f.format(s[c]) if s[c] == s[c] else "nan" for c, f in COLS]))
    return "\n".join(lines)


def select_libs(est_lib, tag, tasks=None):
    """Estimate-library files <est_lib>/<task>/episode_*/<tag>/skill_library.json, optionally only for `tasks`."""
    libs = sorted(glob.glob(os.path.join(est_lib, "*", "episode_*", tag, "skill_library.json")))
    if tasks:
        libs = [p for p in libs if p.split(os.sep)[-4] in set(tasks)]
    return libs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="qwen38_skill_v1")
    ap.add_argument("--gt-lib", default="data/entry_process/skill_library_s2gt")
    ap.add_argument("--est-lib", default="data/entry_process/skill_library_wrist")
    ap.add_argument("--states", default="data/entry_process/robotwin_states")
    ap.add_argument("--signals", default="data/entry_process/wrist_signals")
    ap.add_argument("--eval-eps", default="2-19", help="episode indices reported as eval (others: dev)")
    ap.add_argument("--min-run", type=int, default=3, help="contact runs shorter than this are not interactions")
    ap.add_argument("--tol", type=int, default=5, help="frames of slack when matching interactions by overlap")
    ap.add_argument("--config", default=eps.DEFAULT_CONFIG)
    ap.add_argument("--tasks", nargs="*", default=None, help="only these task folders (default: all)")
    ap.add_argument("--out", required=True, help="output prefix (.txt table, .json per-episode rows)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, [])
    P = es.EventParams(**{**cfg["params"], "cap": es.EventParams().cap})
    evalset = eps_range(a.eval_eps)
    libs = select_libs(a.est_lib, a.tag, a.tasks)
    if a.dry_run:
        print(json.dumps({"episodes": len(libs), "eval_eps": sorted(evalset)}))
        return
    per = {"eval": {}, "dev": {}}
    rows = []
    for lw_path in libs:
        task, ep = lw_path.split(os.sep)[-4:-2]
        lg_path = os.path.join(a.gt_lib, task, ep, a.tag, "skill_library.json")
        if not os.path.exists(lg_path):
            continue
        lg, lw = json.load(open(lg_path)), json.load(open(lw_path))
        masks = contact_masks(os.path.join(a.states, task, ep), os.path.join(a.signals, task, ep), cfg, P)
        S = np.load(os.path.join(a.states, task, ep, "states.npz"))
        dt = float(np.median(np.diff(S["sim_time_s"])))
        am = [arm_metrics(g, w, a.min_run, a.tol) for g, w in masks.values()]
        sm = skill_metrics(lg, lw, dt)
        split = "eval" if int(ep.split("_")[-1]) in evalset else "dev"
        d = per[split].setdefault(task, {"arms": [], "skills": [], "dt": dt})
        d["arms"] += am
        d["skills"] += sm
        rows.append({"task": task, "episode": ep, "split": split, "arms": am, "skills": sm})
    report = []
    for split in ("eval", "dev"):
        tasks = sorted(per[split])
        if not tasks:
            continue
        res = [(t, summarize(per[split][t]["arms"], per[split][t]["skills"], per[split][t]["dt"])) for t in tasks]
        allr = summarize([x for t in tasks for x in per[split][t]["arms"]], [x for t in tasks for x in per[split][t]["skills"]],
                         per[split][tasks[0]]["dt"])
        n_ep = sum(1 for r in rows if r["split"] == split)
        report.append(f"== {split}: {n_ep} episodes, {len(tasks)} tasks ==\n" + table(res + [("TOTAL", allr)]))
    txt = "\n\n".join(report)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out + ".txt", "w").write(txt + "\n")
    json.dump(rows, open(a.out + ".json", "w"), indent=1, default=int)
    print(txt)


if __name__ == "__main__":
    main()

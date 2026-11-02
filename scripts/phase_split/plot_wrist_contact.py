#!/usr/bin/env python3
"""Per-episode figure of the observation-only contact estimate (scripts/phase_split/wrist_contact_signals.py), one
column per arm, three rows sharing the frame axis:
  1. contact: estimated, binary (0 = no contact, 1 = contact), the mask Stage 2 derives from the signal cache
     (event_segment.label_arm_multi, the one compare_contact_estimate.py scores); with --states the simulator
     contact mask is drawn dashed as a reference
  2. gripper state: measured finger opening (normalised, 1 = fully open) and the commanded gripper value
     (1 = open, 0 = closed) when the replay recorded it
  3. skill timeline: the Stage 2 phases of that arm (skill_library.json arm_timelines) from --gt-lib (simulator
     contacts) and --est-lib (estimate), coloured by executor, VLA phases hatched, labelled "<skill id> <phase>";
     below them the Stage 1 claims of that arm (grey)

  python scripts/phase_split/plot_wrist_contact.py --signals data/entry_process/fr3duo_soft/wrist_signals/lift_pot/episode_0000002 \\
      --states data/entry_process/fr3duo_soft/robotwin_states/lift_pot/episode_0000002 \\
      --gt-lib data/entry_process/fr3duo_soft/skill_library_s2gt/lift_pot/episode_0000002/qwen38_skill_v1 \\
      --est-lib data/entry_process/fr3duo_soft/skill_library_wrist/lift_pot/episode_0000002/qwen38_skill_v1 \\
      --out data/entry_process/fr3duo_soft/wrist_signals/lift_pot/episode_0000002/contact_gripper.png
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path[:0] = [os.path.join(HERE, "..", "..", "src"), HERE]

ARMS = ("left", "right")
LINE = {"est": "#2a6fdb", "gt": "#e0780f"}          # estimate vs simulator / measured vs commanded
EXECUTOR = {"motion_planner": "#9cc3e6", "vla": "#f08a4b", "none": "#dcdcd8"}


def contact_mask(src, cfg, P, from_states=False):
    import event_phase_split as eps
    from entry_vla.perception import event_segment as es
    arms, prox, _, _ = (eps.signals_from_states if from_states else eps.signals_from_cache)(src, cfg)
    return {arm: es.label_arm_multi(arms[arm], prox[arm], P).masks["contact"].astype(int) for arm in ARMS}


def load_lib(d):
    p = os.path.join(d, "skill_library.json") if d else None
    return json.load(open(p)) if p and os.path.exists(p) else None


def stage1_claims(lib, arm):
    out = []
    for s in (lib or {}).get("skills", []):
        c = (s.get("claims") or {}).get(arm)
        if c:
            out.append((s.get("parent") or s["id"], s["skill"], c["start_frame"], c["end_frame"]))
    return sorted(set(out), key=lambda x: x[2])


def timeline(ax, libs, arm, n):
    """libs: [(row label, library or None)]; one bar row per library, then the Stage 1 claims."""
    from matplotlib.patches import Rectangle
    rows = len(libs) + 1
    for k, (name, lib) in enumerate(libs):
        y = rows - 1 - k
        if lib is None:
            ax.text(n / 2, y, f"{name}: not available", ha="center", va="center", fontsize=7, color="#777")
            continue
        for p in lib.get("arm_timelines", {}).get(arm, []):
            s, e = p["start_frame"], p["end_frame"] + 1
            ax.add_patch(Rectangle((s, y - 0.38), e - s, 0.76, fc=EXECUTOR.get(p["executor"], "#ccc"), ec="white",
                                   lw=1, hatch="///" if p["executor"] == "vla" else None))
            if e - s > n * 0.045 and p["executor"] != "none":
                ax.text((s + e) / 2, y, f"{p['skill']} {p['phase']}", ha="center", va="center", fontsize=6)
    for i, (sid, skill, s, e) in enumerate(stage1_claims(libs[0][1] or libs[-1][1], arm)):
        y = 0.15 - 0.25 * (i % 2)
        ax.plot([s, e], [y, y], color="#888", lw=3, solid_capstyle="butt")
        ax.text(s, y + 0.12, f"{sid} {skill}", fontsize=6, va="bottom")
    ax.set_yticks(list(range(rows - 1, 0, -1)) + [0], [n for n, _ in libs] + ["Stage 1 claims"], fontsize=7)
    ax.set_ylim(-0.6, rows - 0.4)


def plot(est, gt, opening, cmd, libs, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(3, 2, sharex=True, figsize=(14, 8), gridspec_kw={"hspace": 0.32, "wspace": 0.18,
                                                                               "height_ratios": [1, 1, 1.15]})
    n = len(next(iter(opening.values())))
    f = np.arange(n)
    for j, arm in enumerate(ARMS):
        a1, a2, a3 = axes[:, j]
        a1.step(f, est[arm], where="post", color=LINE["est"], lw=2, label="estimated (wrist depth + gripper)")
        if gt is not None:
            a1.step(f, gt[arm], where="post", color=LINE["gt"], lw=1.2, ls="--", label="simulator contact (reference)")
        a1.set_yticks([0, 1], ["no contact", "contact"])
        a1.set_ylim(-0.15, 1.2)
        a1.set_title(f"{arm} arm: gripper-object contact", fontsize=10, loc="left")
        a2.plot(f, opening[arm], color=LINE["est"], lw=2, label="measured opening")
        if cmd.get(arm) is not None:
            a2.step(f, cmd[arm], where="post", color=LINE["gt"], lw=1.2, ls=":", label="commanded (1 open, 0 closed)")
        a2.set_ylim(-0.05, 1.1)
        a2.set_ylabel("gripper (1 = open)", fontsize=8)
        a2.set_title(f"{arm} arm: gripper state", fontsize=10, loc="left")
        timeline(a3, libs, arm, n)
        a3.set_title(f"{arm} arm: skill timeline (Stage 2 phases)", fontsize=10, loc="left")
        a3.set_xlabel("frame")
        for a in (a1, a2, a3):
            a.spines[["top", "right"]].set_visible(False)
        for a in (a1, a2):
            a.grid(alpha=0.25, lw=0.6)
            a.legend(loc="center right", fontsize=7, frameon=False)
    axes[2, 1].legend(handles=[Patch(fc=EXECUTOR["motion_planner"], label="motion planner"),
                               Patch(fc=EXECUTOR["vla"], hatch="///", label="VLA"),
                               Patch(fc=EXECUTOR["none"], label="none (waiting)")],
                      loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, frameon=False)
    axes[2, 0].set_xlim(0, n)
    fig.suptitle(title, fontsize=11, x=0.06, ha="left")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signals", required=True, help="wrist_contact_signals.py output folder (signals.npz/json)")
    ap.add_argument("--states", help="replay folder with simulator contacts, drawn as a dashed reference")
    ap.add_argument("--gt-lib", help="Stage 2 library folder on simulator contacts (skill_library.json)")
    ap.add_argument("--est-lib", help="Stage 2 library folder on the estimate (skill_library.json)")
    ap.add_argument("--out", required=True, help="output .png")
    ap.add_argument("--title", default=None)
    ap.add_argument("--config", default=None, help="event_segment config (default: configs/event_segment.yaml)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print(json.dumps({"signals": a.signals, "states": a.states, "gt_lib": a.gt_lib, "est_lib": a.est_lib,
                          "out": a.out}))
        return
    import event_phase_split as eps
    from entry_vla.perception import event_segment as es
    from entry_vla.utils.config import load_config
    cfg = load_config(a.config or eps.DEFAULT_CONFIG, [])
    P = es.EventParams(**{**cfg["params"], "cap": es.EventParams().cap})
    S = np.load(os.path.join(a.signals, "signals.npz"))
    est = contact_mask(a.signals, cfg, P)
    gt = contact_mask(a.states, cfg, P, from_states=True) if a.states else None
    opening = {arm: S[f"aperture/{arm}"] for arm in ARMS}
    cmd = {arm: S[f"gripper_cmd/{arm}"] if f"gripper_cmd/{arm}" in S.files else None for arm in ARMS}
    libs = [("simulator contacts", load_lib(a.gt_lib)), ("estimated contacts", load_lib(a.est_lib))]
    parts = os.path.abspath(a.signals).split(os.sep)
    plot(est, gt, opening, cmd, libs, a.title or f"{parts[-2]}  {parts[-1]}", a.out)
    print(a.out)


if __name__ == "__main__":
    main()

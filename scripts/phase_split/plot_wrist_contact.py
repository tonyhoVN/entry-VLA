#!/usr/bin/env python3
"""Per-episode figure of the observation-only contact estimate (scripts/phase_split/wrist_contact_signals.py): four
panels sharing the frame axis (sim time in seconds on top), both arms in each panel (left blue, right green):
  1. camera signal: fingertip gap (m) from the wrist-depth ROI, the depth evidence before any thresholding; breaks in
     the line = too few ROI points (unobserved). Grey lines: d_near / d_far, where the gap maps to contact
     probability 1 / 0
  2. gripper state: measured finger opening (m), commanded open/closed (dotted, drawn at full / zero opening) and the
     grasp cue (x: commanded closed + fingers stalled wider than an empty closure)
  3. contact: the estimate Stage 2 derives from 1 + 2 (event_segment.label_arm_multi, the mask
     compare_contact_estimate.py scores), one lane per arm, with the simulator contact dashed (--states); red
     shading = the two disagree
  4. skill timeline: Stage 2 phases (skill_library.json arm_timelines) per arm from --gt-lib (simulator contacts)
     and --est-lib (estimate), coloured by executor, labelled "<skill id> <skill>: <object>"; triangle = entry
     frame (planner -> VLA hand-off)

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
ARM_COLOR = {"left": "#2a6fdb", "right": "#1b9e77"}
EXECUTOR = {"motion_planner": "#9cc3e6", "vla": "#f08a4b", "none": "#dcdcd8"}
DISAGREE = "#e5484d"


def contact_mask(src, cfg, P, from_states=False):
    import event_phase_split as eps
    from entry_vla.perception import event_segment as es
    arms, prox, _, _ = (eps.signals_from_states if from_states else eps.signals_from_cache)(src, cfg)
    return {arm: es.label_arm_multi(arms[arm], prox[arm], P).masks["contact"].astype(int) for arm in ARMS}


def load_lib(d):
    p = os.path.join(d, "skill_library.json") if d else None
    return json.load(open(p)) if p and os.path.exists(p) else None


def skill_spans(lib, arm):
    """[(skill id, label, start, end)]: consecutive arm_timelines phases of one skill merged into one span."""
    names = {s["id"]: s for s in (lib or {}).get("skills", [])}
    out = []
    for p in (lib or {}).get("arm_timelines", {}).get(arm, []):
        sid = p.get("skill")
        if sid is None:
            continue
        if out and out[-1][0] == sid and p["start_frame"] <= out[-1][3] + 1:
            out[-1] = (*out[-1][:3], p["end_frame"])
            continue
        s = names.get(sid, {})
        obj = s.get("object") or ""
        if len(obj) > 24:
            obj = obj[:24].rsplit(" ", 1)[0] + "…"
        label = f"{sid} {s.get('skill', '')}" + (f": {obj}" if obj else "")
        out.append((sid, label, p["start_frame"], p["end_frame"]))
    return out


def entries(lib, arm):
    """Entry frames of the skills this arm executes."""
    out = []
    for s in (lib or {}).get("skills", []):
        e = s.get("entry")
        if e and (s.get("arm") == arm or s.get("arm") not in ARMS):
            out.append(e["frame"])
    return out


def timeline(ax, libs, n):
    """libs: [(row label, library or None)]; one bar row per (arm, library)."""
    from matplotlib.patches import Rectangle
    rows = [(arm, name, lib) for arm in ARMS for name, lib in libs]
    ticks = []
    for k, (arm, name, lib) in enumerate(rows):
        y = len(rows) - 1 - k
        ticks.append((y, f"{arm} · {name}"))
        if lib is None:
            ax.text(n / 2, y, "not available", ha="center", va="center", fontsize=7, color="#777")
            continue
        for p in lib.get("arm_timelines", {}).get(arm, []):
            s, e = p["start_frame"], p["end_frame"] + 1
            ax.add_patch(Rectangle((s, y - 0.36), e - s, 0.72, fc=EXECUTOR.get(p["executor"], "#ccc"), ec="white",
                                   lw=1))
        for _, label, s, e in skill_spans(lib, arm):
            ax.plot([s, e + 1], [y + 0.40, y + 0.40], color=ARM_COLOR[arm], lw=1.2, solid_capstyle="butt")
            ax.text(s + 1, y, label, ha="left", va="center", fontsize=6, clip_on=True)
        for f in entries(lib, arm):
            ax.plot(f, y - 0.36, marker="^", ms=7, color="#222", mec="white", mew=0.6, clip_on=False, zorder=5)
    ax.set_yticks([y for y, _ in ticks], [t for _, t in ticks], fontsize=7)
    for (y, _), (arm, _, _) in zip(ticks, rows):
        ax.get_yticklabels()[len(rows) - 1 - y].set_color(ARM_COLOR[arm])
    ax.set_ylim(-0.6, len(rows) - 0.4)


def plot(sig, est, gt, libs, thr, title, path, t=None):
    """sig[arm]: gap (m, NaN = unobserved), opening (m), max_opening (m), cmd (1 = open, or None), grasp (bool);
    est / gt: {arm: 0/1 contact} (gt may be None); thr: {"d_near", "d_far"}; t: sim time (s) per frame or None."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(13, 10.5),
                             gridspec_kw={"hspace": 0.38, "height_ratios": [1, 1, 0.9, 1.5]})
    a1, a2, a3, a4 = axes
    n = len(next(iter(sig.values()))["opening"])
    f = np.arange(n)
    for arm in ARMS:
        s, c = sig[arm], ARM_COLOR[arm]
        a1.plot(f, s["gap"], color=c, lw=1.6, label=f"{arm} gap")
        a2.plot(f, s["opening"], color=c, lw=1.8, label=f"{arm} measured")
        if s["cmd"] is not None:
            a2.step(f, np.asarray(s["cmd"], float) * s["max_opening"], where="post", color=c, lw=1.1, ls=":",
                    label=f"{arm} commanded")
        g = np.asarray(s["grasp"], bool)
        a2.plot(f[g], s["opening"][g], ls="none", marker="x", ms=4, mew=1, color=c, label=f"{arm} grasp cue")
    for k, name in (("d_near", "d_near (p = 1)"), ("d_far", "d_far (p = 0)")):
        a1.axhline(thr[k], color="#666", lw=0.9, ls="--" if k == "d_near" else "-.")
        a1.text(n, thr[k], f" {name} {thr[k] * 1000:.0f} mm", va="center", fontsize=6.5, color="#555", clip_on=False)
    a1.set_yscale("symlog", linthresh=0.01, linscale=1.5)
    a1.set_ylim(0, 0.4)
    a1.set_ylabel("gap (m)", fontsize=8)
    a1.set_title("1. camera signal: fingertip gap (breaks = unobserved)", fontsize=10, loc="left")
    a2.set_ylim(-0.005, max(sig[a]["max_opening"] for a in ARMS) * 1.12)
    a2.set_ylabel("opening (m)", fontsize=8)
    a2.set_title("2. gripper state", fontsize=10, loc="left")
    lane = {"left": 1.3, "right": 0.0}
    for arm in ARMS:
        y0, c = lane[arm], ARM_COLOR[arm]
        if gt is not None:
            bad = est[arm] != gt[arm]
            a3.fill_between(f, y0 - 0.1, y0 + 1.1, where=bad, step="post", color=DISAGREE, alpha=0.18, lw=0)
            a3.step(f, y0 + gt[arm], where="post", color=c, lw=1.1, ls="--")
        a3.step(f, y0 + est[arm], where="post", color=c, lw=2)
    a3.set_yticks([0, 1, 1.3, 2.3], ["right: no", "right: contact", "left: no", "left: contact"], fontsize=7)
    a3.set_ylim(-0.2, 2.45)
    a3.set_title("3. contact: estimate (1 + 2) vs simulator", fontsize=10, loc="left")
    timeline(a4, libs, n)
    a4.set_title("4. skill timeline (Stage 2 libraries)", fontsize=10, loc="left")
    a4.set_xlabel("frame")
    a4.set_xlim(0, n)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    for a in (a1, a2, a3):
        a.grid(alpha=0.25, lw=0.6)
    legend = dict(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=6.5, frameon=False, handlelength=1.8,
                  columnspacing=1.0, borderaxespad=0.1)
    a1.legend(ncol=2, **{**legend, "loc": "center right", "bbox_to_anchor": (1.0, 0.6)})
    a2.legend(ncol=3, **legend)
    a3.legend(handles=[Line2D([], [], color="#444", lw=2, label="estimated"),
                       Line2D([], [], color="#444", lw=1.1, ls="--", label="simulator"),
                       Patch(fc=DISAGREE, alpha=0.3, label="disagree")]
              + [Line2D([], [], color=ARM_COLOR[a], lw=2, label=f"{a} arm") for a in ARMS], ncol=5, **legend)
    a4.legend(handles=[Patch(fc=EXECUTOR["motion_planner"], label="motion planner"),
                       Patch(fc=EXECUTOR["vla"], label="VLA"), Patch(fc=EXECUTOR["none"], label="none (waiting)"),
                       Line2D([], [], ls="none", marker="^", color="#222", label="entry frame")], ncol=4, **legend)
    if t is not None and len(t) == n and np.all(np.diff(t) >= 0) and t[-1] > t[0]:
        tu, iu = np.unique(t, return_index=True)   # replays can repeat a sim time
        top = a1.secondary_xaxis("top", functions=(lambda x: np.interp(x, f, t), lambda s: np.interp(s, tu, f[iu])))
        top.set_xlabel("sim time (s)", fontsize=8)
        top.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=11, x=0.06, y=0.985, ha="left")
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
    max_open = 2 * cfg["robotwin"]["finger_max_opening_m"]
    sig = {arm: {"gap": S[f"distance/{arm}/unknown/{arm}"], "opening": S[f"aperture/{arm}"] * max_open,
                 "max_opening": max_open,
                 "cmd": S[f"gripper_cmd/{arm}"] if f"gripper_cmd/{arm}" in S.files else None,
                 "grasp": S[f"contact/{arm}/unknown/{arm}"] == 1} for arm in ARMS}
    est = contact_mask(a.signals, cfg, P)
    gt = contact_mask(a.states, cfg, P, from_states=True) if a.states else None
    libs = [("simulator", load_lib(a.gt_lib)), ("estimate", load_lib(a.est_lib))]
    parts = os.path.abspath(a.signals).split(os.sep)
    plot(sig, est, gt, libs, {"d_near": P.d_near, "d_far": P.d_far}, a.title or f"{parts[-2]}  {parts[-1]}", a.out,
         t=S["t"] if "t" in S.files else None)
    print(a.out)


if __name__ == "__main__":
    main()

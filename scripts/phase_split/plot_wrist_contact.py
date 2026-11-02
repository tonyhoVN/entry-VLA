#!/usr/bin/env python3
"""Per-episode figure of the observation-only contact estimate (scripts/phase_split/wrist_contact_signals.py):
two subplots sharing the time axis.
  1. estimated contact per arm, binary (0 = no contact, 1 = contact): the contact mask Stage 2 derives from the
     signal cache (event_segment.label_arm_multi, the same mask compare_contact_estimate.py scores); with --states
     the simulator contact mask is drawn thin and dashed as a reference
  2. gripper state per arm: measured finger opening (normalised, 1 = fully open) and the commanded gripper value
     (1 = open, 0 = closed) when the replay recorded it

  python scripts/phase_split/plot_wrist_contact.py --signals data/entry_process/fr3duo_soft/wrist_signals/lift_pot/episode_0000002 \\
      --states data/entry_process/fr3duo_soft/robotwin_states/lift_pot/episode_0000002 --out .../contact_gripper.png
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path[:0] = [os.path.join(HERE, "..", "..", "src"), HERE]

ARMS = ("left", "right")
COLORS = {"left": "#2a6fdb", "right": "#e0780f"}   # same arm colours as the skill timelines


def contact_mask(src, cfg, P, from_states=False):
    import event_phase_split as eps
    from entry_vla.perception import event_segment as es
    arms, prox, _, _ = (eps.signals_from_states if from_states else eps.signals_from_cache)(src, cfg)
    return {arm: es.label_arm_multi(arms[arm], prox[arm], P).masks["contact"].astype(int) for arm in ARMS}


def plot(t, est, gt, opening, cmd, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(10, 5.2), gridspec_kw={"hspace": 0.12})
    for k, arm in enumerate(ARMS):
        off = 0.04 * (k - 0.5)                       # keep the two step lines from hiding each other
        a1.step(t, est[arm] + off, where="post", color=COLORS[arm], lw=2, label=f"{arm}: estimated contact (wrist depth + gripper)")
        if gt is not None:
            a1.step(t, gt[arm] + off, where="post", color=COLORS[arm], lw=1, ls="--", alpha=0.7,
                    label=f"{arm}: simulator contact (reference)")
        a2.plot(t, opening[arm], color=COLORS[arm], lw=2, label=f"{arm}: measured opening")
        if cmd.get(arm) is not None:
            a2.step(t, cmd[arm], where="post", color=COLORS[arm], lw=1, ls=":", label=f"{arm}: commanded (1 open, 0 closed)")
    a1.set_yticks([0, 1], ["no contact", "contact"])
    a1.set_ylim(-0.2, 1.25)
    a2.set_ylim(-0.05, 1.1)
    a2.set_ylabel("gripper (1 = open)")
    a2.set_xlabel("time (s)")
    for a in (a1, a2):
        a.grid(alpha=0.25, lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    a1.set_title(title, fontsize=10, loc="left")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signals", required=True, help="wrist_contact_signals.py output folder (signals.npz/json)")
    ap.add_argument("--states", help="replay folder with simulator contacts, drawn as a dashed reference")
    ap.add_argument("--out", required=True, help="output .png")
    ap.add_argument("--title", default=None)
    ap.add_argument("--config", default=None, help="event_segment config (default: configs/event_segment.yaml)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print(json.dumps({"signals": a.signals, "states": a.states, "out": a.out}))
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
    parts = os.path.abspath(a.signals).split(os.sep)
    plot(S["t"], est, gt, opening, cmd, a.title or f"{parts[-2]} {parts[-1]}", a.out)
    print(a.out)


if __name__ == "__main__":
    main()

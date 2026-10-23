#!/usr/bin/env python3
"""Stage 2 event-based fine decomposition of a RoboTwin demo, refining a Stage 1 coarse result.
Method: docs/event_base_segment.md; library: src/entry_vla/perception/event_segment.py.

Signal sources (pick one):
  --states DIR  replay states from scripts/robotwin/replay_object_states.py (oracle simulator state):
                distance gripper geometry <-> object surface, PhysX contacts, measured finger opening, object pose,
                object-support / object-target contacts, sim time.
  --hdf5 FILE   the demo HDF5 alone: TCP poses + commanded gripper only. No distance, contact or object state, so
                interaction segments come out low-confidence / unknown (by design).
Frames: replay frame i == mp4 frame i == HDF5 frame i (RoboTwin's HDF5 drops the last frame), so Stage 1 frame
indices (nearest real mp4 PTS) are data frames. Outputs in --out: event_segments.json, signals.csv, signals.png,
and with --clips one labelled clip (VP9 .webm) per fine segment (fine_clips/) and per refined coarse action (refined_clips/).

  python scripts/phase_split/event_phase_split.py \\
      --coarse data/entry_process/robotwin_coarse/hanging_mug/episode_0000000/qwen38_27b_frames_instr2.json \\
      --states data/entry_process/robotwin_states/hanging_mug/episode_0000000 \\
      --video data/raw/robotwin/demo_robodojo_fr3duo/hanging_mug/fr3_duo/video/episode_0000000.mp4 \\
      --out data/entry_process/robotwin_fine/hanging_mug/episode_0000000/qwen38_27b_frames_instr2 --clips
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.geometry.rotations import quat_to_matrix  # noqa: E402
from entry_vla.perception import event_segment as es  # noqa: E402
from entry_vla.utils.config import load_config  # noqa: E402

DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "event_segment.yaml")
ARMS = ("left", "right")


def to_T(pose7):
    """(T, 7) [x y z qw qx qy qz] -> (T, 4, 4)"""
    pose7 = np.asarray(pose7, float)
    T = np.tile(np.eye(4), (len(pose7), 1, 1))
    T[:, :3, :3] = quat_to_matrix(pose7[:, 3:], "wxyz")
    T[:, :3, 3] = pose7[:, :3]
    return T


def pick_actor(names, wanted):
    hits = [n for n in names if wanted and wanted.lower() in n.lower()]
    if len(hits) != 1:
        raise SystemExit(f"object {wanted!r} matches {hits} among actors {names}; pass --object")
    return hits[0]


def contact_flags(contacts, a_names, b_names, imp_eps, sep_eps):
    """(T,) 1.0 where any pair (a in a_names, b in b_names) touches."""
    out = np.zeros(len(contacts))
    for t, fr in enumerate(contacts):
        for n0, n1, _, imp, sep in fr:
            if ((n0 in a_names and n1 in b_names) or (n1 in a_names and n0 in b_names)) and (imp > imp_eps or sep <= sep_eps):
                out[t] = 1.0
                break
    return out


def signals_from_states(d, cfg, object_name):
    S = np.load(os.path.join(d, "states.npz"))
    J = json.load(open(os.path.join(d, "states.json")))
    rc = cfg["robotwin"]
    actors = J["actors"]
    obj = pick_actor(actors, object_name)
    support = [a for a in actors if a in rc["support_actors"]]
    targets = [a for a in actors if a not in support + rc["ignore_actors"] + [obj]]
    t = S["sim_time_s"]
    oT = to_T(S[f"actor_pose/{obj}"])
    contacts = J["contacts"]
    imp, sep = rc["contact_impulse_eps"], rc["contact_separation_eps"]
    arms = {}
    for arm in ARMS:
        links = rc["gripper_links"][arm]
        tcp = to_T(S[f"tcp_pose/{arm}"])
        dist = es.gripper_object_distance({n: S[f"geometry/{n}"] for n in links},
                                          {n: to_T(S[f"link_pose/{n}"]) for n in links},
                                          S[f"geometry/{obj}"], oT)
        ap = S[f"finger_qpos/{arm}"].sum(1) / (2 * rc["finger_max_opening_m"])
        arms[arm] = es.ArmSignals(arm, t, tcp[:, :3, 3], np.clip(ap, 0, 1), "measured", rc["closed_empty_aperture"],
                                  dist, contact_flags(contacts, set(links), {obj}, imp, sep), "sim_contact",
                                  tcp[:, :3, :3])
    ob = es.ObjectSignals(obj, oT[:, :3, 3], oT[:, :3, :3],
                          contact_flags(contacts, {obj}, set(support), imp, sep) if support else None,
                          contact_flags(contacts, {obj}, set(targets), imp, sep) if targets else None)
    meta = {"source": "replay_states", "states": os.path.abspath(d), "object": obj, "support": support,
            "targets": targets, "time": "sim time (s)", "replay_success": J.get("success"), "seed": J.get("seed")}
    return arms, ob, meta


def signals_from_hdf5(path, object_name):
    import h5py
    with h5py.File(path, "r") as f:
        arms = {}
        for arm in ARMS:
            pose = f[f"state/{arm}_ee_poses"][:]
            T = to_T(pose)
            n = len(pose)
            arms[arm] = es.ArmSignals(arm, np.arange(n, dtype=float), T[:, :3, 3],
                                      np.clip(f[f"state/{arm}_ee_joint_states"][:, 0], 0, 1), "commanded", None,
                                      None, None, "estimated_contact", T[:, :3, :3])
    meta = {"source": "hdf5_only", "hdf5": os.path.abspath(path), "object": object_name,
            "time": "frame index (sim time not recorded in the HDF5)"}
    return arms, es.ObjectSignals(object_name or "object"), meta


def plot(path, arms, results, refined, video_t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"idle": "#d9d9d6", "approach": "#9ec5e8", "grasp": "#eb6834", "lift": "#f2a65a", "transport": "#e3c567",
              "place": "#7cb87c", "release": "#b57edc", "retreat": "#5b8fb9", "push": "#c0504d", "touch": "#c9a0a0",
              "unknown": "#8c8c8c"}
    fig, axes = plt.subplots(4, 2, figsize=(13, 8), sharex=True, facecolor="#fcfcfb")
    for j, arm in enumerate(ARMS):
        a, r = arms[arm], results[arm]
        x = np.arange(len(a.t))
        ax = axes[0, j]
        if a.distance is not None:
            ax.plot(x, np.minimum(a.distance, 0.15), color="#2a78d6", lw=1.5)
        ax.set_ylabel("gripper-object\ndistance (m, cap .15)")
        ax.set_title(f"{arm} arm", loc="left", fontsize=10)
        ax = axes[1, j]
        ax.plot(x, r.masks["contact_prob"], color="#eb6834", lw=1.2, label="gripper-object contact")
        for k, c in (("object_supported", "#52514e"), ("object_on_target", "#7cb87c")):
            if k in r.masks:
                ax.plot(x, r.masks[k] * 0.9, color=c, lw=1, ls="--", label=k.replace("object_", "obj "))
        ax.legend(fontsize=7, loc="upper right", frameon=False)
        ax.set_ylabel("contact")
        ax = axes[2, j]
        ax.plot(x, a.aperture, color="#5b8fb9", lw=1.5)
        ax.set_ylabel(f"aperture\n({a.gripper_source})")
        ax = axes[3, j]
        for g in r.segments:
            ax.axvspan(g["start_frame"] - 0.5, g["end_frame"] + 0.5, ymin=0.55, ymax=1.0,
                       color=colors.get(g["label"], "#8c8c8c"), lw=0)
            if g["end_frame"] - g["start_frame"] >= 6:
                ax.text((g["start_frame"] + g["end_frame"]) / 2, 0.8, g["label"], ha="center", va="center", fontsize=7)
        for k, rr in enumerate(x for x in refined if x.get("arm") == arm or x.get("coarse_arm") == arm):
            y = 0.35 - 0.08 * (k % 4)
            if rr.get("coarse_start_frame") is not None and rr.get("coarse_arm") == arm:
                ax.plot([rr["coarse_start_frame"], rr["coarse_end_frame"]], [y, y], color="#8c8c8c", lw=3)
            if rr.get("start_frame") is not None and rr.get("arm") == arm and rr["status"] != "unverified":
                ax.plot([rr["start_frame"], rr["end_frame"]], [y - 0.03, y - 0.03], color="#0b0b0b", lw=3)
                ax.text(rr["start_frame"], y + 0.02, f"{rr['id']} {rr['action']}", fontsize=6)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel("fine labels\ncoarse (grey) /\nrefined (black)", fontsize=8)
        ax.set_xlabel("frame (data = mp4 index)")
    for ax in axes.flat:
        ax.set_facecolor("#fcfcfb")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--coarse", default=None, help="Stage 1 result JSON (optional: fine segments only without it)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--states", help="replay states dir (replay_object_states.py)")
    src.add_argument("--hdf5", help="RoboTwin demo HDF5 (gripper + TCP only)")
    ap.add_argument("--object", default=None, help="actor name or substring; default: most common Stage 1 object")
    ap.add_argument("--video", default=None, help="mp4 for video times and clips; default: Stage 1 metadata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", action="store_true")
    ap.add_argument("--ffmpeg", default="auto", help="auto = PATH, then the running env's bin/; none = OpenCV")
    ap.add_argument("--clip-codec", choices=["vp9", "h264"], default="vp9", help="vp9 = .webm (plays in VS Code)")
    ap.add_argument("--dry-run", action="store_true", help="validate config and inputs exist; no computation")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    params = es.EventParams(**{**cfg["params"], "cap": es.EventParams().cap})
    coarse = json.load(open(a.coarse)) if a.coarse else None
    obj_name = a.object or (Counter(c["manipulated_object"] for c in coarse["coarse_actions"]).most_common(1)[0][0]
                            if coarse else None)
    video = a.video or (coarse["metadata"]["video"]["path"] if coarse else None)
    if a.dry_run:
        for p_ in (a.states, a.hdf5, video):
            if p_ and not os.path.exists(p_):
                raise SystemExit(f"missing: {p_}")
        print(json.dumps({"params": cfg["params"], "object": obj_name, "video": video, "out": a.out}, indent=1))
        return
    arms, obj, meta = signals_from_states(a.states, cfg, obj_name) if a.states else signals_from_hdf5(a.hdf5, obj_name)
    T = len(next(iter(arms.values())).t)
    results = {arm: es.label_arm(arms[arm], obj if obj.pos is not None else None, params) for arm in ARMS}
    vt = None
    if video and os.path.exists(video):
        from entry_vla.perception.video_segment import probe_video
        vt = probe_video(video).timestamps
        if len(vt) not in (T, T + 1):
            raise SystemExit(f"video has {len(vt)} frames, data {T}: frame maps differ, refusing to align")
    refined = es.refine_coarse(coarse["coarse_actions"], results, params=params) if coarse else \
        {"actions": [], "unexplained": [], "cooperative": es.cooperative_overlaps(results)}
    for r in refined["actions"]:
        if vt is not None and r.get("start_frame") is not None:
            r["video_start_s"], r["video_end_s"] = round(float(vt[r["start_frame"]]), 3), round(float(vt[r["end_frame"]]), 3)
    out_arms = {}
    for arm, r in results.items():
        d = es.arm_result_dict(r)
        if vt is not None:
            for g in d["segments"]:
                g["video_start_s"], g["video_end_s"] = round(float(vt[g["start_frame"]]), 3), round(float(vt[g["end_frame"]]), 3)
        out_arms[arm] = d
    held = np.any([results[arm].masks["holding"] for arm in ARMS], axis=0)
    res = {"format": "entry_vla.event_segment/1", "signals": meta, "num_frames": T, "params": cfg["params"],
           "coarse": os.path.abspath(a.coarse) if a.coarse else None,
           "coarse_instruction": coarse["task_instruction"] if coarse else None,
           "arms": out_arms, "object_states": es.object_states(obj, params, held) if obj.pos is not None else [],
           "refined_coarse": refined["actions"], "unexplained_interactions": refined["unexplained"],
           "cooperative_overlaps": refined["cooperative"],
           "frame_map": "data frame == mp4 frame (RoboTwin: pkl frames -> mp4 all, HDF5 all but last)"}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "event_segments.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.out, "signals.csv"), "w", newline="") as f:
        w = csv.writer(f)
        cols = ["frame", "time_s"] + [f"{arm}_{k}" for arm in ARMS for k in
                                      ("label", "distance_m", "contact_prob", "aperture", "holding")]
        w.writerow(cols)
        for t in range(T):
            row = [t, round(float(arms["left"].t[t]), 4)]
            for arm in ARMS:
                s_ = arms[arm]
                row += [results[arm].labels[t], "" if s_.distance is None else round(float(s_.distance[t]), 5),
                        "" if np.isnan(results[arm].masks["contact_prob"][t]) else round(float(results[arm].masks["contact_prob"][t]), 3),
                        round(float(s_.aperture[t]), 4), int(results[arm].masks["holding"][t])]
            w.writerow(row)
    plot(os.path.join(a.out, "signals.png"), arms, results, refined["actions"], vt)
    if a.clips and vt is not None:
        from entry_vla.perception.video_segment import write_action_clips
        ff = None if a.ffmpeg in ("none", "") else a.ffmpeg
        fine = [{"id": f"{arm[0].upper()}{i:02d}", "action": g["label"], "active_arm": arm,
                 "manipulated_object": f"conf{g['confidence']:.2f}", "approx_start_time": g["video_start_s"],
                 "approx_end_time": g["video_end_s"]}
                for arm in ARMS for i, g in enumerate(out_arms[arm]["segments"]) if g["label"] != "idle"]
        write_action_clips({"task_instruction": res["coarse_instruction"], "coarse_actions": fine}, video,
                           os.path.join(a.out, "fine_clips"), ffmpeg=ff, codec=a.clip_codec)
        ref = [{"id": r["id"], "action": r["action"], "active_arm": r["arm"],
                "manipulated_object": r["status"], "approx_start_time": r.get("video_start_s"),
                "approx_end_time": r.get("video_end_s")} for r in refined["actions"]]
        write_action_clips({"task_instruction": res["coarse_instruction"], "coarse_actions": ref}, video,
                           os.path.join(a.out, "refined_clips"), ffmpeg=ff, codec=a.clip_codec)
    for arm in ARMS:
        print(arm, " | ".join(f"{g['label']} {g['start_frame']}-{g['end_frame']} ({g['confidence']:.2f})"
                               for g in out_arms[arm]["segments"]))
    for r in refined["actions"]:
        print(r["id"], r["action"], r.get("coarse_arm"), "->", r.get("arm"), r["status"],
              (r.get("coarse_start_frame"), r.get("coarse_end_frame")), "->", (r.get("start_frame"), r.get("end_frame")),
              r.get("end_object_state", ""), "MISMATCH" if r.get("type_mismatch") else "")
    print("unexplained:", [(u["arm"], u["label"], u["start_frame"], u["end_frame"]) for u in refined["unexplained"]])
    print("cooperative:", [(c["start_frame"], c["end_frame"], c["same_object"]) for c in refined["cooperative"]])


if __name__ == "__main__":
    main()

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
and with --clips one labelled clip (H.264 .mp4) per fine segment (fine_clips/) and per refined coarse action (refined_clips/).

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
import re
import sys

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


COLORS = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "yellow": (1, 1, 0), "orange": (1, 0.5, 0),
          "purple": (0.5, 0, 1), "pink": (1, 0.4, 0.7), "cyan": (0, 1, 1), "black": (0, 0, 0)}


SIDE_WORDS = ("left", "right")  # in task attributes (left_shoe) they mean the object's kind, in VLM text a side


def actor_tokens(uid, info):
    """Descriptor words of one actor: task attribute / unique id / entity name parts, and its render colour name
    when the colour is clearly saturated (untextured primitives such as the RGB blocks)."""
    toks = set()
    for src in (uid, info.get("task_attribute") or "", info.get("entity_name") or ""):
        toks |= {w for w in re.split(r"[^a-z]+", src.lower()) if len(w) > 1 and w not in SIDE_WORDS}
    c = info.get("base_color")
    if c and max(c[:3]) - min(c[:3]) > 0.5:
        toks.add(min(COLORS, key=lambda k: sum((x - y) ** 2 for x, y in zip(c[:3], COLORS[k]))))
    return toks


SIZE_WORDS = ({"large", "big", "largest", "biggest", "bigger", "larger"}, {"medium", "middle", "mid"},
              {"small", "smallest", "tiny", "little", "smaller"})


def add_size_tokens(tokens, points, entity, min_ratio=1.1):
    """In place: among >= 2 candidates of the same entity (three 'box' blocks), the largest (bounding-box diagonal of
    its own-frame geometry points) gets SIZE_WORDS[0], the smallest SIZE_WORDS[2], a middle one SIZE_WORDS[1], when
    neighbouring sizes differ by at least ``min_ratio``."""
    groups = {}
    for a, p in points.items():
        if len(p):
            groups.setdefault(entity.get(a, a), []).append((float(np.linalg.norm(np.ptp(np.asarray(p), 0))), a))
    for g in groups.values():
        if len(g) < 2:
            continue
        g.sort(reverse=True)
        if any(g[k][0] < min_ratio * g[k + 1][0] for k in range(len(g) - 1)):
            continue
        for k, (_, a) in enumerate(g):
            tokens[a] |= SIZE_WORDS[0] if k == 0 else SIZE_WORDS[2] if k == len(g) - 1 else SIZE_WORDS[1]


def signals_from_states(d, cfg, object_name=None):
    """Per arm: base ArmSignals and, for every candidate object, (ObjectSignals, distance, contact).
    Candidates = actors that move during the episode (or --object); static non-support actors are targets.
    The config section is states.json "backend" (robotwin / libero); only the arms in states.json "arms" are returned
    (LIBERO: one Panda, recorded as 'right')."""
    S = np.load(os.path.join(d, "states.npz"))
    J = json.load(open(os.path.join(d, "states.json")))
    rc = cfg[J.get("backend", "robotwin")]
    actors = J["actors"]
    info = J.get("actor_info", {a: {"entity_name": a} for a in actors})
    ent = {a: info.get(a, {}).get("entity_name", a) for a in actors}
    support = [a for a in actors if a in rc["support_actors"] or ent[a] in rc["support_actors"]]
    ignore = [a for a in actors if a in rc["ignore_actors"] or ent[a] in rc["ignore_actors"]]
    pos = {a: S[f"actor_pose/{a}"][:, :3] for a in actors}
    rot = {a: quat_to_matrix(S[f"actor_pose/{a}"][:, 3:], "wxyz") for a in actors}

    def turned(a):  # max rotation from the first frame (rad): lids, doors, levers turn more than they translate
        R0 = rot[a][0]
        c = (np.einsum("ij,tij->t", R0, rot[a]) - 1) / 2
        return float(np.arccos(np.clip(c, -1, 1)).max())
    moved = [a for a in actors if a not in support + ignore
             and (np.linalg.norm(pos[a] - pos[a][0], axis=1).max() > rc["moving_actor_m"]
                  or turned(a) > np.radians(rc.get("moving_actor_deg", 10.0)))]
    cands = [pick_actor(actors, object_name)] if object_name else moved
    if not cands:  # nothing moves (e.g. pressing a bell): every non-support object is a candidate (sim contacts)
        cands = [a for a in actors if a not in support + ignore]
        moved = []
    if not cands:
        raise SystemExit(f"no candidate object among {actors}")
    t = S["sim_time_s"]
    contacts = J["contacts"]
    imp, sep = rc["contact_impulse_eps"], rc["contact_separation_eps"]
    objs = {}
    for o in cands:
        oT = to_T(S[f"actor_pose/{o}"])
        targets = [a for a in actors if a not in support + ignore + moved + [o]]
        objs[o] = (oT, es.ObjectSignals(o, oT[:, :3, 3], oT[:, :3, :3],
                                        contact_flags(contacts, {o}, set(support), imp, sep) if support else None,
                                        # target: PhysX pairs within proximity_touch_m count (a hammer stops ~4 mm
                                        # above the block; RoboTwin's success check counts these pairs)
                                        contact_flags(contacts, {o}, set(targets), imp,
                                                      max(sep, rc.get("proximity_touch_m", 0.006)))
                                        if targets else None))
    arms, per_arm, proximity = {}, {}, []
    gl = J.get("gripper_links")  # per-arm dict (LIBERO); RoboTwin stores one flat list, so use the config
    for arm in J.get("arms", ARMS):
        links = (gl if isinstance(gl, dict) else rc["gripper_links"])[arm]
        tcp = to_T(S[f"tcp_pose/{arm}"])
        ap = S[f"finger_qpos/{arm}"].sum(1) / (2 * rc["finger_max_opening_m"])
        arms[arm] = es.ArmSignals(arm, t, tcp[:, :3, 3], np.clip(ap, 0, 1), "measured", rc["closed_empty_aperture"],
                                  None, None, "sim_contact", tcp[:, :3, :3],
                                  S[f"gripper_cmd/{arm}"] if f"gripper_cmd/{arm}" in S.files else None)
        gp = {n: S[f"geometry/{n}"] for n in links}
        lT = {n: to_T(S[f"link_pose/{n}"]) for n in links}
        per_arm[arm] = {}
        for o, (oT, ob) in objs.items():
            dist = es.gripper_object_distance(gp, lT, S[f"geometry/{o}"], oT)
            c = contact_flags(contacts, set(links), {o}, imp, sep)
            near = rc.get("proximity_touch_m", 0.006)
            if not c.any() and np.nanmin(dist) <= near:  # never touched but came this close (RoboTwin "press"
                c = (dist <= near).astype(float)          # success checks proximity only): close approach = contact
                proximity.append(f"{arm}/{o}")
            per_arm[arm][o] = (ob, dist, c)
    tokens = {a: actor_tokens(a, info.get(a, {})) for a in cands}
    add_size_tokens(tokens, {a: S[f"geometry/{a}"] for a in cands if f"geometry/{a}" in S.files}, ent)
    names = {}
    for a_ in cands:  # readable name: colour (when saturated) + task attribute words, e.g. "red block", "left shoe"
        words = [w for w in re.split(r"[^a-z]+", (info.get(a_, {}).get("task_attribute") or a_).lower()) if w]
        col = [c for c in COLORS if c in tokens[a_]]
        names[a_] = " ".join(col[:1] + words)
    meta = {"source": "replay_states", "states": os.path.abspath(d), "objects": cands, "support": support,
            "targets": sorted({a for a in actors if a not in support + ignore + moved}),
            "object_tokens": {k: sorted(v) for k, v in tokens.items()}, "object_names": names, "time": "sim time (s)",
            "replay_success": J.get("success"), "seed": J.get("seed"),
            "proximity_contact": proximity}
    return arms, per_arm, meta, tokens


def signals_from_cache(d, cfg, object_name=None):
    """Generic precomputed Stage 2 signals (signals.npz / signals.json, e.g. scripts/phase_split/extract_rlbench_signals.py):
    t, tcp/<arm> (T,4,4), aperture/<arm>, object_pos/<obj>, distance/<arm>/<obj>, contact/<arm>/<obj> (NaN = no
    evidence). Object positions are partial-view centroids (object_cloud); no rotation or support signals."""
    S = np.load(os.path.join(d, "signals.npz"))
    J = json.load(open(os.path.join(d, "signals.json")))
    objs = [o for o in J["objects"] if not object_name or object_name in o]
    arms, per_arm = {}, {}
    for arm in ARMS:
        tcp = S[f"tcp/{arm}"]
        cmd = S[f"gripper_cmd/{arm}"] if f"gripper_cmd/{arm}" in S.files else None  # optional (wrist_contact_signals)
        arms[arm] = es.ArmSignals(arm, S["t"], tcp[:, :3, 3], S[f"aperture/{arm}"], "measured",
                                  J.get("closed_empty_aperture", 0.0), None, None, "sim_contact", tcp[:, :3, :3], cmd)
        # an object never seen (wrist_contact_signals: no object position) has no ObjectSignals: lift / place then
        # follow the TCP, not NaN positions
        per_arm[arm] = {o: (es.ObjectSignals(o, S[f"object_pos/{o}"], None, None, None, "object_cloud")
                            if np.isfinite(S[f"object_pos/{o}"]).any() else None,
                            S[f"distance/{arm}/{o}"], S[f"contact/{arm}/{o}"]) for o in objs}
    meta = {"source": J.get("source", "signal_cache"), "signals": os.path.abspath(d), "objects": objs,
            "object_names": J.get("object_names", {}), "object_tokens": {}, "time": J.get("time"),
            "frames": J.get("frames"), "note": J.get("note")}
    return arms, per_arm, meta, {}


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
    meta = {"source": "hdf5_only", "hdf5": os.path.abspath(path), "objects": [object_name or "object"],
            "time": "frame index (sim time not recorded in the HDF5)"}
    per_arm = {arm: {object_name or "object": (None, None, None)} for arm in ARMS}
    return arms, per_arm, meta, {}


def plot(path, arms, per_arm, results, refined):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"idle": "#d9d9d6", "approach": "#9ec5e8", "grasp": "#eb6834", "lift": "#f2a65a", "transport": "#e3c567",
              "place": "#7cb87c", "release": "#b57edc", "retreat": "#5b8fb9", "push": "#c0504d", "touch": "#c9a0a0",
              "unknown": "#8c8c8c"}
    series = ["#2a78d6", "#eb6834", "#2e9e6b", "#8a5cc7", "#c9a227"]
    fig, axes = plt.subplots(4, 2, figsize=(13, 8), sharex=True, facecolor="#fcfcfb")
    for j, arm in enumerate(ARMS):
        a, r = arms[arm], results[arm]
        x = np.arange(len(a.t))
        for k, (o, (_, dd, cc)) in enumerate(per_arm[arm].items()):
            col = series[k % len(series)]
            if dd is not None:
                axes[0, j].plot(x, np.minimum(dd, 0.15), color=col, lw=1.4, label=o)
            if cc is not None:
                axes[1, j].plot(x, np.asarray(cc) * (1 - 0.06 * k), color=col, lw=1.2, label=o)
        axes[0, j].set_ylabel("gripper-object\ndistance (m, cap .15)")
        axes[0, j].set_title(f"{arm} arm", loc="left", fontsize=10)
        axes[0, j].legend(fontsize=7, loc="upper right", frameon=False)
        axes[1, j].set_ylabel("gripper-object\ncontact")
        axes[2, j].plot(x, a.aperture, color="#5b8fb9", lw=1.5)
        axes[2, j].set_ylabel(f"aperture\n({a.gripper_source})")
        ax = axes[3, j]
        for g in r.segments:
            ax.axvspan(g["start_frame"] - 0.5, g["end_frame"] + 0.5, ymin=0.55, ymax=1.0,
                       color=colors.get(g["label"], "#8c8c8c"), lw=0)
            if g["end_frame"] - g["start_frame"] >= 8:
                ax.text((g["start_frame"] + g["end_frame"]) / 2, 0.8, g["label"], ha="center", va="center", fontsize=6,
                        rotation=90 if g["end_frame"] - g["start_frame"] < 25 else 0)
        mine = [x_ for x_ in refined if x_.get("arm") == arm or x_.get("coarse_arm") == arm]
        for k, rr in enumerate(mine):
            y = 0.42 - 0.1 * (k % 4)
            if rr.get("coarse_start_frame") is not None and rr.get("coarse_arm") == arm:
                ax.plot([rr["coarse_start_frame"], rr["coarse_end_frame"]], [y, y], color="#8c8c8c", lw=3)
            if rr.get("start_frame") is not None and rr.get("arm") == arm and rr["status"] != "unverified":
                ax.plot([rr["start_frame"], rr["end_frame"]], [y - 0.03, y - 0.03], color="#0b0b0b", lw=3)
                ax.text(rr["start_frame"], y + 0.02, f"{rr['id']} {rr['action']}", fontsize=6)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel("fine labels\ncoarse (grey) /\nrefined (black)", fontsize=8)
        ax.set_xlabel("frame")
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
    src.add_argument("--signals", help="precomputed signal cache dir (signals.npz/json), e.g. extract_rlbench_signals.py")
    ap.add_argument("--object", default=None, help="actor name or substring; default: most common Stage 1 object")
    ap.add_argument("--video", default=None, help="mp4 for video times and clips; default: Stage 1 metadata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", action="store_true")
    ap.add_argument("--ffmpeg", default="auto", help="auto = PATH, then the running env's bin/; none = OpenCV")
    ap.add_argument("--clip-codec", choices=["h264", "vp9"], default="h264",
                    help="h264 = .mp4 (plays in VS Code), vp9 = .webm")
    ap.add_argument("--dry-run", action="store_true", help="validate config and inputs exist; no computation")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    params = es.EventParams(**{**cfg["params"], "cap": es.EventParams().cap})
    coarse = json.load(open(a.coarse)) if a.coarse else None
    obj_name = a.object
    video = a.video or (coarse["metadata"]["video"]["path"] if coarse else None)
    if a.dry_run:
        for p_ in (a.states, a.hdf5, a.signals, video):
            if p_ and not os.path.exists(p_):
                raise SystemExit(f"missing: {p_}")
        print(json.dumps({"params": cfg["params"], "object": obj_name, "video": video, "out": a.out}, indent=1))
        return
    if a.states:
        arms, per_arm, meta, tokens = signals_from_states(a.states, cfg, obj_name)
    elif a.signals:
        arms, per_arm, meta, tokens = signals_from_cache(a.signals, cfg, obj_name)
    else:
        arms, per_arm, meta, tokens = signals_from_hdf5(a.hdf5, obj_name)
    T = len(next(iter(arms.values())).t)
    results = {arm: es.label_arm_multi(arms[arm], per_arm[arm], params) for arm in ARMS}
    vt = None
    if video and os.path.exists(video):
        from entry_vla.perception.video_segment import probe_video
        vt = probe_video(video).timestamps
        if len(vt) not in (T - 1, T, T + 1):  # HDF5-based multi-view video: T - 1 frames
            raise SystemExit(f"video has {len(vt)} frames, data {T}: frame maps differ, refusing to align")
        vt = np.concatenate([vt, vt[-1:] + (vt[-1] - vt[-2])]) if len(vt) < T else vt
    refined = es.refine_coarse(coarse["coarse_actions"], results, params=params, actor_tokens=tokens) if coarse else \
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
    obj_states = {}
    for o in meta["objects"]:
        ob = per_arm["left"][o][0]
        if ob is not None and ob.pos is not None:
            held = np.any([results[arm].object_masks[o]["holding"] for arm in ARMS], axis=0)
            obj_states[o] = es.object_states(ob, params, held)
    res = {"format": "entry_vla.event_segment/1", "signals": meta, "num_frames": T, "params": cfg["params"],
           "coarse": os.path.abspath(a.coarse) if a.coarse else None,
           "coarse_instruction": coarse["task_instruction"] if coarse else None,
           "arms": out_arms, "object_states": obj_states,
           "refined_coarse": refined["actions"], "unexplained_interactions": refined["unexplained"],
           "cooperative_overlaps": refined["cooperative"],
           "frame_map": "data frame == mp4 frame (RoboTwin: pkl frames -> mp4 all, HDF5 all but last)"}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "event_segments.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.out, "signals.csv"), "w", newline="") as f:
        w = csv.writer(f)
        objs = meta["objects"]
        cols = ["frame", "time_s"] + [f"{arm}_{k}" for arm in ARMS for k in ("label", "object", "aperture", "holding")]
        cols += [f"{arm}_{k}_{o}" for arm in ARMS for o in objs for k in ("distance_m", "contact")]
        w.writerow(cols)
        for t in range(T):
            row = [t, round(float(arms["left"].t[t]), 4)]
            for arm in ARMS:
                row += [results[arm].labels[t], results[arm].owner[t] or "", round(float(arms[arm].aperture[t]), 4),
                        int(results[arm].masks["holding"][t])]
            for arm in ARMS:
                for o in objs:
                    _, dd, cc = per_arm[arm][o]
                    row += ["" if dd is None or not np.isfinite(dd[t]) else round(float(dd[t]), 5),
                            "" if cc is None or not np.isfinite(cc[t]) else int(cc[t])]
            w.writerow(row)
    plot(os.path.join(a.out, "signals.png"), arms, per_arm, results, refined["actions"])
    if a.clips and vt is not None:
        from entry_vla.perception.video_segment import write_action_clips
        ff = None if a.ffmpeg in ("none", "") else a.ffmpeg
        fine = [{"id": f"{arm[0].upper()}{i:02d}", "action": g["label"], "active_arm": arm,
                 "manipulated_object": f"{g['object'] or 'none'}_conf{g['confidence']:.2f}", "approx_start_time": g["video_start_s"],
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
        print(arm, " | ".join(f"{g['label']}[{g['object']}] {g['start_frame']}-{g['end_frame']} ({g['confidence']:.2f})"
                               for g in out_arms[arm]["segments"]))
    for r in refined["actions"]:
        print(r["id"], r["action"], r.get("coarse_arm"), "->", r.get("arm"), r["status"],
              (r.get("coarse_start_frame"), r.get("coarse_end_frame")), "->", (r.get("start_frame"), r.get("end_frame")),
              r.get("matched_object", ""), r.get("end_object_state", ""), "MISMATCH" if r.get("type_mismatch") else "",
              "OBJECT_MISMATCH" if r.get("object_mismatch") else "")
    print("unexplained:", [(u["arm"], u["label"], u["object"], u["start_frame"], u["end_frame"])
                           for u in refined["unexplained"]])
    print("cooperative:", [(c["start_frame"], c["end_frame"], c["same_object"]) for c in refined["cooperative"]])


if __name__ == "__main__":
    main()

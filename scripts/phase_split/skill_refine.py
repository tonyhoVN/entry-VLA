#!/usr/bin/env python3
"""Skill-library Stages 2 + 3: ground the Stage 1 skills (skill_segment.py output) on physical events, split each into
motion-planner / VLA / idle phases, optionally verify each grounded skill with the video-language model (--verify),
and write the skill library. Library: src/entry_vla/perception/skill_decompose.py.

Signals as in event_phase_split.py: --states (RoboTwin replay) or --signals (signal cache, e.g. DualRLBench).
Outputs in --out: skill_library.json, timeline.png, contact_sheet.png (per skill: start | VLA entry | VLA end | end,
from that arm's tinted video), skill_clips/<id>_<skill>.mp4 (per-frame phase label), verification.json (--verify).
Redraw only the timeline of an existing library (no model call): skill_refine.py --out <library dir> --replot

  python scripts/phase_split/skill_refine.py --coarse data/entry_process/skill_coarse/hanging_mug/episode_0000000/qwen38.json \\
      --states data/entry_process/robotwin_states/hanging_mug/episode_0000000 \\
      --out data/entry_process/skill_library/hanging_mug/episode_0000000/qwen38 --verify --base-url http://localhost:8000/v1
"""

import argparse
import json
import logging
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path[:0] = [os.path.join(HERE, "..", "..", "src"), HERE]
from entry_vla.perception import event_segment as es  # noqa: E402
from entry_vla.perception import skill_decompose as sd  # noqa: E402
from entry_vla.perception import video_segment as vs  # noqa: E402
from entry_vla.utils.config import load_config  # noqa: E402
import event_phase_split as eps  # noqa: E402

DEFAULT_CONFIG = os.path.join(HERE, "..", "..", "configs", "skill_library.yaml")
EVENT_CONFIG = os.path.join(HERE, "..", "..", "configs", "event_segment.yaml")
STAGE1_CONFIG = os.path.join(HERE, "..", "..", "configs", "video_segment.yaml")
COORD_COLORS = {"dual_same_object": "#8a5cc7", "dual_parallel": "#2e9e6b"}
PHASE_COLORS = {"travel": "#9ec5e8", "carry": "#e3c567", "retreat": "#5b8fb9", "grasp": "#eb6834", "place": "#7cb87c",
                "manipulate": "#c0504d", "wait": "#d9d9d6", "hold": "#b5b5b0", "rest": "#e8e8e5"}


def frame_phase(skills, arm, T):
    lab = [None] * T
    for s in skills:
        if s.get("arm") == arm and s.get("phases"):
            for p in s["phases"]:
                for f in range(p["start_frame"], min(p["end_frame"], T - 1) + 1):
                    lab[f] = (s, p)
    return lab


def write_clips(skills, videos, out_dir, names):
    os.makedirs(out_dir, exist_ok=True)
    ff = vs.shutil_which_ffmpeg()
    infos = {a: vs.probe_video(p) for a, p in videos.items()}
    for s in skills:
        if not s.get("phases") or s["arm"] not in infos:
            continue
        info = infos[s["arm"]]
        idx = list(range(s["start_frame"], min(s["end_frame"], info.num_frames - 1) + 1))
        if not idx:
            continue
        fps = 1.0 / float(np.median(np.diff(info.timestamps)))
        w = None
        frames = vs.read_frames(info, idx)
        for k, img in zip(idx, frames):
            p = next((p for p in s["phases"] if p["start_frame"] <= k <= p["end_frame"]), None)
            ph = f"{p['phase']} [{p['executor'].replace('_', ' ')}]" if p else "-"
            out = vs._label(img, [f"{s['id']} {s['skill']} {s['object']} | {s['arm']} arm ({names[s['arm']]})",
                                  f"phase: {ph}", f"t={info.timestamps[k]:.2f}s  frame {k}"])
            if w is None:
                w = vs._ClipWriter(os.path.join(out_dir, f"{s['id']}_{s['skill']}.mp4"), fps,
                                   (out.shape[1], out.shape[0]), ff, "h264")
            w.write(out)
        w.close()


def contact_sheet(skills, videos, path, names, title):
    import cv2
    infos = {a: vs.probe_video(p) for a, p in videos.items()}
    rows = []
    for s in skills:
        arm = s.get("arm") or s.get("stage1_arm")
        if arm not in infos:
            continue
        if s.get("phases"):
            vla = [p for p in s["phases"] if p["executor"] == "vla"]
            keys = [("start", s["start_frame"]), ("VLA entry", vla[0]["start_frame"] if vla else s["start_frame"]),
                    ("VLA end", vla[-1]["end_frame"] if vla else s["end_frame"]), ("end", s["end_frame"])]
        elif s.get("stage1_start_frame") is not None:
            keys = [("stage1 start", s["stage1_start_frame"]), ("stage1 end", s["stage1_end_frame"])]
        else:
            continue
        n = infos[arm].num_frames
        fr = vs.read_frames(infos[arm], sorted({min(f, n - 1) for _, f in keys}), max_side=480)
        lut = dict(zip(sorted({min(f, n - 1) for _, f in keys}), fr))
        tiles = []
        for name, f in keys:
            img = lut[min(f, n - 1)]
            tiles.append(vs._label(img, [f"{name}: frame {f}  t={infos[arm].timestamps[min(f, n - 1)]:.2f}s"]))
        row = np.concatenate(tiles, 1)
        ph = " | ".join(f"{p['phase']}({p['executor'][:3]}) {p['start_frame']}-{p['end_frame']}"
                        for p in s.get("phases", []))
        role = f" {s['role']}" if s.get("role") else ""
        head = [f"{s['id']} {s['skill']} '{s['object']}' | arm {arm} ({names.get(arm, '')}){role} | {s.get('status')}"
                f" | {s.get('coordination', '-')} | stage3 {s.get('stage3', {}).get('status', '-')}",
                ph or "no physical event: Stage 1 tile only"]
        rows.append(vs._label(row, head))
    if not rows:
        return
    W = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    sheet = vs._label(np.concatenate(rows, 0), [title])
    cv2.imwrite(path, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


LIBRARY_LABELS = {"skill_library_s2gt": "simulator contacts",
                  "skill_library_wrist": "wrist depth ROI + gripper state (no simulator contacts)"}

EMBODIMENT_LABELS = {"fr3duo_soft": "fr3-duo-soft (soft finger pads)"}   # run_skill_library_gt.sh NS


def task_title(out):
    """Figure title from an output folder .../skill_library[_<variant>]/<task>/<episode>/<tag>:
    '<task>  (<episode>)', plus the contact source for the comparison variants (LIBRARY_LABELS)."""
    parts = os.path.normpath(os.path.abspath(out)).split(os.sep)
    idx = [i for i, p in enumerate(parts[:-3]) if p.startswith("skill_library")]
    if idx:
        i = idx[-1]
        label = LIBRARY_LABELS.get(parts[i])
        emb = EMBODIMENT_LABELS.get(parts[i - 1]) if i else None  # data/entry_process/<namespace>/skill_library_*
        return (f"{parts[i + 1].replace('__', ' / ')}  ({parts[i + 2]})" + (f"  |  {label}" if label else "")
                + (f"  |  {emb}" if emb else ""))
    return os.path.basename(os.path.normpath(out))


def timeline(skills, results, T, path, modes=(), title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    present = [arm for arm in sd.ARMS if arm in results]
    fig, axes = plt.subplots(len(present), 1, figsize=(12, 1.8 * len(present)), sharex=True, facecolor="#fcfcfb",
                             squeeze=False)
    for ax, arm in zip(axes[:, 0], present):
        # top strip: measured contact mask (dark = gripper in contact; tactile / simulator / wrist depth, per source)
        contact = np.asarray(results[arm].masks.get("contact", np.zeros(T, bool)), bool)
        ax.axvspan(-.5, T - .5, ymin=.88, ymax=.98, color="#eee", lw=0)
        for a_, b_ in sd._runs(contact):
            ax.axvspan(a_ - .5, b_ + .5, ymin=.88, ymax=.98, color="#444", lw=0)
        for m in modes:  # bimanual coordination strip: purple = both arms on one object, green = both on different ones
            if m["mode"] in COORD_COLORS:
                ax.axvspan(m["start_frame"] - .5, m["end_frame"] + .5, ymin=.715, ymax=.765, color=COORD_COLORS[m["mode"]],
                           lw=0)
        for s in skills:
            if s.get("arm") != arm or not s.get("phases"):
                continue
            for p in s["phases"]:
                ax.axvspan(p["start_frame"] - .5, p["end_frame"] + .5, ymin=.1, ymax=.7, color=PHASE_COLORS[p["phase"]], lw=0)
                if p["end_frame"] - p["start_frame"] > T / 40:
                    ax.text((p["start_frame"] + p["end_frame"]) / 2, .4, p["phase"], ha="center", va="center", fontsize=7)
            ax.axvline(s["start_frame"] - .5, color="#0b0b0b", lw=1.2)
            ax.text(s["start_frame"], .03, f"{s['id']} {s['skill']}", fontsize=7, va="bottom")
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel(f"{arm}\n(top: contact,\nstrip: dual)", fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_facecolor("#fcfcfb")
    axes[-1, 0].set_xlabel("frame")
    if title:
        fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--coarse", help="skill_segment.py output (required unless --replot)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--states")
    src.add_argument("--signals")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", action="store_true", help="Stage 3: video-language check of each grounded skill")
    ap.add_argument("--backend", default=None, choices=sorted(vs.BACKENDS))
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--no-media", action="store_true", help="skip clips / contact sheet / plot")
    ap.add_argument("--title", default=None, help="timeline title; default: task name from --out")
    ap.add_argument("--replot", action="store_true",
                    help="only redraw --out/timeline.png from its skill_library.json (signals from the stored path)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config, a.overrides)
    ecfg = load_config(EVENT_CONFIG, [])
    title = a.title or task_title(a.out)
    params = es.EventParams(**{**ecfg["params"], "cap": es.EventParams().cap})
    if a.replot:  # no model call: fine event strip recomputed from the stored states / signal cache
        lib = json.load(open(os.path.join(a.out, "skill_library.json")))
        sig = lib["signals"]
        arms, per_arm, _, _ = (eps.signals_from_states(sig["states"], ecfg) if "states" in sig
                               else eps.signals_from_cache(sig["signals"], ecfg))
        results = {arm: es.label_arm_multi(arms[arm], per_arm[arm], params) for arm in sd.ARMS if arm in arms}
        timeline(lib["skills"], results, lib["num_frames"], os.path.join(a.out, "timeline.png"),
                 lib.get("coordination_segments", []), title)
        print("wrote", os.path.join(a.out, "timeline.png"))
        return
    if not (a.coarse and (a.states or a.signals)):
        ap.error("--coarse and one of --states / --signals are required unless --replot")
    coarse = json.load(open(a.coarse))
    # re-derive the Stage 1 arm assignment / tiling from the saved per-arm answers (deterministic, no model call)
    sd.assign_kinds(coarse["plan"]["skills"])  # kinds from the current rules (plans saved by older versions)
    coarse["skills"] = sd.merge_arms(coarse["plan"]["skills"], coarse["per_arm"], coarse["num_video_frames"])
    if a.dry_run:
        print(json.dumps({"skills": len(coarse.get("skills", [])), "out": a.out, "refine": cfg["refine"]}, indent=1))
        return
    if a.states:
        arms, per_arm, meta, tokens = eps.signals_from_states(a.states, ecfg)
    else:
        arms, per_arm, meta, tokens = eps.signals_from_cache(a.signals, ecfg)
    present = [arm for arm in sd.ARMS if arm in arms]  # LIBERO: one arm ('right')
    T = len(arms[present[0]].t)
    results = {arm: es.label_arm_multi(arms[arm], per_arm[arm], params) for arm in present}
    actor_of = {s["id"]: es.match_object(s["object"], tokens) for s in coarse["skills"]}
    rc = dict(cfg["refine"])
    dists = {arm: {o: v[1] for o, v in per_arm[arm].items() if v[1] is not None} for arm in present}
    ref = sd.refine_skills(coarse["skills"], results, arms, actor_of, distances=dists, **rc)
    skills = ref["skills"]
    videos = coarse["arm_videos"]
    vt = vs.probe_video(next(iter(videos.values()))).timestamps
    vt = np.concatenate([vt, vt[-1:] + (vt[-1] - vt[-2])]) if len(vt) < T else vt
    for s in skills:
        if s.get("phases"):
            s["video_start_s"], s["video_end_s"] = round(float(vt[s["start_frame"]]), 3), round(float(vt[s["end_frame"]]), 3)
    names = {}
    for arm, p in videos.items():
        sc = os.path.splitext(p)[0] + ".json"
        am = json.load(open(sc)).get("arm_masks") if os.path.exists(sc) else None
        names[arm] = (am or {}).get("color_names", {}).get(arm, "")
    ver = None
    if a.verify:
        from entry_vla.perception import segment_verify as sv
        name = a.backend or cfg["backend"]
        bopts = dict(load_config(STAGE1_CONFIG, []).get("backends", {}).get(name, {}))
        bopts.update({"temperature": 0.0})
        if a.base_url:
            bopts["base_url"] = a.base_url
        items = []
        for s in skills:
            if not s.get("phases"):
                continue
            vla = [p for p in s["phases"] if p["executor"] == "vla"]
            if not vla:
                continue
            other = "left" if s["arm"] == "right" else "right"
            busy = other not in videos or any(  # no video of the other arm (LIBERO): no other-arm control
                x.get("arm") == other and x.get("phases") and x["start_frame"] <= s["end_frame"]
                and s["start_frame"] <= x["end_frame"] for x in skills)
            items.append({"id": s["id"], "source": "refined", "arm": s["arm"], "action": s["skill"],
                          "object": s["object"], "start_frame": s["start_frame"], "end_frame": s["end_frame"],
                          "other_arm_busy": busy})
        ctx = coarse["contexts"]
        ver = sv.verify_items(items, videos, vs.make_backend(name, **bopts), ctx, cfg["verify"]["pad_s"],
                              cfg["verify"]["max_frames"], cfg["verify"]["max_side"])
        byid = {r["id"]: r for r in ver["items"]}
        for s in skills:
            r = byid.get(s["id"])
            if r:
                own = (r["describe_activity"] or {}).get(s["arm"])
                s["stage3"] = {"status": r["status"], "controls_accepted": r["controls_accepted"],
                               "describe": r["describe_activity"],
                               "describe_supports": bool(own and own in sd.EQUIVALENT.get(s["skill"], {s["skill"]}))}
    for s in skills:
        st3 = s.get("stage3", {}).get("status")
        if s.get("phases"):
            st = s.get("stage3", {})
            # supported: the claim was verified, or the model's own free description of this arm names the skill
            # (or an equivalent verb) while no false-claim control was accepted
            ok3 = st3 == "verified" or bool(st.get("describe_supports") and not st.get("controls_accepted"))
            s["stage3_support"] = "claim" if st3 == "verified" else ("describe" if ok3 else "none")
            s["label"] = "accepted" if (ok3 and not s.get("incomplete")
                                        and s.get("confidence", 0) >= cfg["verify"]["accept_min_confidence"]) \
                else ("needs_review" if a.verify else "grounded")
        else:
            s["label"] = "no_physical_event"
    for g in ref["bimanual_skills"]:
        labs = [s["label"] for s in skills if s.get("parent") == g["id"]]
        g["label"] = "accepted" if labs and all(x == "accepted" for x in labs) else (
            "no_physical_event" if all(x == "no_physical_event" for x in labs) else "needs_review")
    lib = {"format": "entry_vla.skill_library/1", "instruction": coarse["instruction"], "coarse": os.path.abspath(a.coarse),
           "signals": meta, "num_frames": T, "plan": coarse["plan"]["skills"], "skills": skills,
           "unexplained_events": ref["unexplained_events"], "physical_events": ref["events"],
           "arm_timelines": ref["arm_timelines"], "bimanual_skills": ref["bimanual_skills"],
           "coordination_segments": ref["coordination_segments"],
           "executors": {"motion_planner": "free-space travel, carrying a held object, retreat",
                         "vla": "contact-rich manipulation from the entry pose (grasp-lift, place-release, push/open/...)",
                         "none": "waiting / holding still"},
           "arm_colors": names, "stage3": ver["summary"] if ver else None,
           "frame_map": "data frame == video frame (RoboTwin: replay / HDF5 frame; RLBench: demo frame)"}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "skill_library.json"), "w") as f:
        json.dump(lib, f, indent=1, default=str)
    if ver:
        with open(os.path.join(a.out, "verification.json"), "w") as f:
            json.dump(ver, f, indent=1, default=str)
    if not a.no_media:
        timeline(skills, results, T, os.path.join(a.out, "timeline.png"), ref["coordination_segments"], title)
        contact_sheet(skills, videos, os.path.join(a.out, "contact_sheet.png"), names, f"\"{coarse['instruction']}\"")
        write_clips(skills, videos, os.path.join(a.out, "skill_clips"), names)
    for s in skills:
        ph = " ".join(f"{p['phase']}[{p['executor'][:3]}]{p['start_frame']}-{p['end_frame']}" for p in s.get("phases", []))
        print(f"{s['id']:8s} {s['skill']:8s} {s['object'][:20]:20s} arm={s.get('arm')} {s['status']:17s} "
              f"{s.get('coordination', '-'):16s} "
              f"stage3={s.get('stage3', {}).get('status', '-'):12s}/{s.get('stage3_support', '-'):8s} {s['label']:13s} "
              f"entry={s.get('entry_rule', '-')} {ph}")
    for g in ref["bimanual_skills"]:
        print("bimanual", g["id"], g["skill"], g["object"], g["source"], g["grounded_arms"], g["roles"], g["label"])
    if ref["unexplained_events"]:
        print("unexplained", ref["unexplained_events"])


if __name__ == "__main__":
    main()

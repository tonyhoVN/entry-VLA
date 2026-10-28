#!/usr/bin/env python3
"""Verification media for a Stage 0 + 1 coarse skill segmentation (skill_segment.py output), no Stage 2 needed:
  - clips/<id>_<skill>.mp4: each planned skill on its Stage 1 arm's video, over the frames Stage 1 assigned to it,
    labelled with the model's time claim and its evidence sentence;
  - episode_<arm>.mp4: the whole arm video with the skill that arm's answer claims at every frame;
  - timeline.png: per-arm claims of every --coarse JSON (e.g. DeepSeek vs Qwen3.8) on one frame axis.
The first --coarse is the one the clips show.

  python scripts/phase_split/coarse_media.py \\
      --coarse data/entry_process/skill_coarse/hanging_mug/episode_0000000/deepseek_skill_v1.json \\
      --coarse data/entry_process/skill_coarse/hanging_mug/episode_0000000/qwen38_skill_v1.json \\
      --out data/entry_process/skill_coarse_media/hanging_mug/episode_0000000/deepseek_skill_v1
"""

import argparse
import json
import os
import sys
import textwrap

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from entry_vla.perception import video_segment as vs  # noqa: E402

COLORS = {"pick_up": "#eb6834", "place": "#7cb87c", "hang": "#8a5cc7", "rotate": "#e3c567", "push": "#5b8fb9",
          "pull": "#5b8fb9", "open": "#c0504d", "close": "#c0504d", "press": "#2e9e6b", "pour": "#9ec5e8",
          "handover": "#b5b5b0", "lift": "#e3c567", "stack": "#7cb87c", "insert": "#8a5cc7"}


def claims(coarse, arm):
    """[(start_frame, end_frame, skill dict, answer)] of the skills this arm's Stage 1 answer marks performed."""
    plan = {s["id"]: s for s in coarse["plan"]["skills"]}
    out = []
    for sid, c in coarse.get("per_arm", {}).get(arm, {}).get("skills", {}).items():
        if c.get("performed") and c.get("start_frame") is not None and sid in plan:
            out.append((int(c["start_frame"]), int(c["end_frame"]), plan[sid], c))
    return sorted(out, key=lambda x: x[0])


def wrap(text, width=52, lines=3):
    w = textwrap.wrap(text or "", width)
    return (w[:lines - 1] + [" ".join(w[lines - 1:])[:width]]) if len(w) > lines else w


def write_clips(coarse, out_dir, model):
    os.makedirs(out_dir, exist_ok=True)
    videos, ff = coarse["arm_videos"], vs.shutil_which_ffmpeg()
    for s in coarse["skills"]:
        arm = s.get("stage1_arm")
        if s.get("stage1_start_frame") is None or arm not in videos:
            continue
        info = vs.probe_video(videos[arm])
        idx = list(range(s["stage1_start_frame"], min(s["stage1_end_frame"], info.num_frames - 1) + 1))
        c = s["claims"].get(arm, {})
        head = wrap(f"{s['id']} {s['skill']} '{s['object']}'" + (f" -> {s['target']}" if s.get("target") else ""), 52, 2)
        head += [f"{arm} arm | {model} Stage 1", f"claim {c.get('start_time')}-{c.get('end_time')} s "
                 f"(frames {idx[0]}-{idx[-1]})"]
        head += wrap(c.get("evidence"))
        fps = 1.0 / float(np.median(np.diff(info.timestamps)))
        w = None
        for k, img in zip(idx, vs.read_frames(info, idx)):
            out = vs._label(img, head + [f"t={info.timestamps[k]:.2f}s  frame {k}"])
            if w is None:
                w = vs._ClipWriter(os.path.join(out_dir, f"{s['id']}_{s['skill']}.mp4"), fps,
                                   (out.shape[1], out.shape[0]), ff, "h264")
            w.write(out)
        if w:
            w.close()


def write_episode(coarse, arm, path, model, chunk=64):
    info = vs.probe_video(coarse["arm_videos"][arm])
    cl = claims(coarse, arm)
    fps = 1.0 / float(np.median(np.diff(info.timestamps)))
    w = None
    for a in range(0, info.num_frames, chunk):
        idx = list(range(a, min(a + chunk, info.num_frames)))
        for k, img in zip(idx, vs.read_frames(info, idx)):
            now = [f"{s['id']} {s['skill']} ({f0}-{f1})" for f0, f1, s, _ in cl if f0 <= k <= f1]
            out = vs._label(img, [f"{arm} arm | {model} Stage 1",
                                  "now: " + ("; ".join(now) if now else "-"),
                                  f"t={info.timestamps[k]:.2f}s  frame {k}"])
            if w is None:
                w = vs._ClipWriter(path, fps, (out.shape[1], out.shape[0]), vs.shutil_which_ffmpeg(), "h264")
            w.write(out)
    w.close()


def timeline(coarses, names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [(n, arm, c) for c, n in zip(coarses, names) for arm in ("left", "right") if arm in c.get("per_arm", {})]
    T = max(c["num_video_frames"] for c in coarses)
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 1.0 * len(rows) + 0.6), sharex=True, squeeze=False,
                             facecolor="#fcfcfb")
    for ax, (n, arm, c) in zip(axes[:, 0], rows):
        tiles = {s["id"]: s for s in c["skills"]}
        for f0, f1, s, _ in claims(c, arm):
            assigned = tiles.get(s["id"], {}).get("stage1_arm") == arm
            ax.axvspan(f0 - .5, f1 + .5, ymin=.15, ymax=.85, color=COLORS.get(s["skill"], "#999"),
                       alpha=1.0 if assigned else 0.35, lw=0)
            ax.text((f0 + f1) / 2, .5, f"{s['id']} {s['skill']}", ha="center", va="center", fontsize=7)
        ax.set_xlim(-.5, T - .5)
        ax.set_yticks([])
        ax.set_ylabel(f"{n}\n{arm}", fontsize=8, rotation=0, ha="right", va="center")
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_facecolor("#fcfcfb")
    axes[-1, 0].set_xlabel("frame (faded: claim not assigned to this arm after merging)")
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coarse", action="append", required=True, help="skill_segment.py JSON; repeat to compare")
    ap.add_argument("--name", action="append", default=[], help="label per --coarse (default: file name)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-video", action="store_true", help="timeline only")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    coarses = [json.load(open(p)) for p in a.coarse]
    names = a.name + [os.path.splitext(os.path.basename(p))[0] for p in a.coarse[len(a.name):]]
    for c, p in zip(coarses, a.coarse):
        if "per_arm" not in c:
            raise SystemExit(f"{p}: no Stage 1 answers (a --plan-only output?)")
    if a.dry_run:
        print(json.dumps({"coarse": a.coarse, "names": names, "out": a.out,
                          "skills": [len(c["skills"]) for c in coarses]}, indent=1))
        return
    os.makedirs(a.out, exist_ok=True)
    title = coarses[0]["instruction"]
    timeline(coarses, names, os.path.join(a.out, "timeline.png"), "\n".join(wrap(title, 150, 2)))
    if not a.no_video:
        write_clips(coarses[0], os.path.join(a.out, "clips"), names[0])
        for arm in coarses[0]["arm_videos"]:
            write_episode(coarses[0], arm, os.path.join(a.out, f"episode_{arm}.mp4"), names[0])
    print("wrote", a.out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Labelled overview videos of RoboTwin bare-VLA deploy trials (scripts/deploy/run_robotwin_bare.py outputs).

Input: one or more deploy folders, each holding summary.json and one <scene>_t<k>.mp4 per trial
(head | left wrist | right wrist mosaic). Writes into --out:
  <name>_overview.mp4   per folder: every trial one after another, each with a banner
                        "<name> | <scene> t<k> | <arm> arm | SUCCESS (step s) / FAIL" (green / red)
  compare_overview.mp4  with 2+ folders: per trial, the folders' videos stacked vertically (same scene, seed, trial),
                        so the checkpoints can be compared frame by frame; trials missing in a folder are skipped
Success is the simulator predicate at the end of the step budget, read from summary.json (labelling only).
Needs ffmpeg on PATH (drawtext, vstack, concat). Only re-encodes existing videos; runs no simulator or policy.

  python3 scripts/visualization/bare_deploy_overview.py --out runs/deploy/.../videos \\
      --dir 10k=runs/deploy/.../realcam50_s10000_gscont_checkpoint_010000/ood_upright \\
      --dir 60k=runs/deploy/.../realcam50_s60000_gscont_checkpoint_060000/ood_upright
  ... --dry-run   # list the trials and labels only
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile


def load_trials(folder):
    """{(scene, trial): row} from summary.json, with the trial video path added."""
    with open(os.path.join(folder, "summary.json")) as fh:
        rows = json.load(fh)["episodes"]
    out = {}
    for r in rows:
        r = dict(r, video=os.path.join(folder, f"{r['scene']}_t{r['trial']}.mp4"))
        out[(r["scene"], int(r["trial"]))] = r
    return out


def banner(name, r):
    """Banner text and colour of one trial (success = predicate at the end of the budget)."""
    ok = bool(r.get("task_success"))
    res = f"SUCCESS (first at step {r['first_success_step']})" if ok else "FAIL"
    return f"{name} | {r['scene']} t{r['trial']} | {r.get('arm', '?')} arm | {res}", ("0x22aa22" if ok else "0xcc2222")


def esc(text):
    """Escape text for ffmpeg drawtext (':' and quotes are filter syntax)."""
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "’")


def labelled_filter(idx, text, colour):
    """Filter chain for input idx: a 40 px coloured bar on top with the white banner text."""
    return (f"[{idx}:v]pad=iw:ih+40:0:40:color={colour},"
            f"drawtext=text='{esc(text)}':fontcolor=white:fontsize=24:x=12:y=8,setsar=1")


def ffmpeg(args, dry):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"] + args
    if dry:
        return
    subprocess.run(cmd, check=True)


def encode_clip(inputs, out_path, dry):
    """One clip: inputs = [(video, text, colour)]; one input -> labelled, several -> labelled and stacked vertically
    (the deploy videos of one protocol share one resolution; vstack refuses different widths)."""
    args = []
    for video, _, _ in inputs:
        args += ["-i", video]
    graph = ";".join(labelled_filter(i, text, col) + f"[v{i}]" for i, (_, text, col) in enumerate(inputs))
    if len(inputs) == 1:
        last = "[v0]"
    else:
        # top to bottom in --dir order; the shortest video ends the clip
        graph += ";" + "".join(f"[v{i}]" for i in range(len(inputs))) + f"vstack=inputs={len(inputs)}:shortest=1[out]"
        last = "[out]"
    args += ["-filter_complex", graph, "-map", last, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
             out_path]
    ffmpeg(args, dry)


def concat(clips, out_path, dry):
    """Concatenate equally encoded clips without re-encoding."""
    if dry:
        return
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.writelines(f"file '{os.path.abspath(c)}'\n" for c in clips)
        lst = fh.name
    try:
        ffmpeg(["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out_path], dry)
    finally:
        os.unlink(lst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", action="append", required=True, metavar="NAME=FOLDER",
                    help="deploy folder with summary.json + trial mp4s, named for the banner (repeatable, max 4)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--dry-run", action="store_true", help="list trials and banners only; no encoding")
    a = ap.parse_args()
    if not 1 <= len(a.dir) <= 4:
        sys.exit("--dir: 1 to 4 folders")
    # 1) read every folder's trial list and check the videos exist
    sets = []
    for spec in a.dir:
        name, _, folder = spec.partition("=")
        if not folder:
            sys.exit(f"--dir {spec!r}: expected NAME=FOLDER")
        trials = load_trials(folder)
        missing = [r["video"] for r in trials.values() if not os.path.exists(r["video"])]
        if missing:
            sys.exit(f"missing videos: {missing}")
        sets.append((name, trials))
        k = sum(bool(r.get("task_success")) for r in trials.values())
        print(f"{name}: {k}/{len(trials)} successes in {folder}")
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "_clips")
    os.makedirs(tmp, exist_ok=True)
    # 2) per folder: label each trial, then concatenate in scene / trial order
    for name, trials in sets:
        clips = []
        for key in sorted(trials):
            text, col = banner(name, trials[key])
            print("  ", text)
            clip = os.path.join(tmp, f"{name}_{key[0]}_t{key[1]}.mp4")
            encode_clip([(trials[key]["video"], text, col)], clip, a.dry_run)
            clips.append(clip)
        concat(clips, os.path.join(a.out, f"{name}_overview.mp4"), a.dry_run)
    # 3) comparison: the trials present in every folder, folders stacked top to bottom
    if len(sets) > 1:
        common = sorted(set.intersection(*(set(t) for _, t in sets)))
        clips = []
        for key in common:
            clip = os.path.join(tmp, f"compare_{key[0]}_t{key[1]}.mp4")
            encode_clip([(t[key]["video"], *banner(n, t[key])) for n, t in sets], clip, a.dry_run)
            clips.append(clip)
        concat(clips, os.path.join(a.out, "compare_overview.mp4"), a.dry_run)
    if not a.dry_run:
        for f in os.listdir(tmp):
            os.unlink(os.path.join(tmp, f))
        os.rmdir(tmp)
    print("dry run: nothing encoded" if a.dry_run else f"wrote {a.out}")


if __name__ == "__main__":
    main()

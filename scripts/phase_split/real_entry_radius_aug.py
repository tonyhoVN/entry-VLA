#!/usr/bin/env python3
"""Entry-radius augmentation of the real teleop skill libraries (SmolVLA training data).

Why: with one fixed contact radius (10 cm) the VLA phase of every demo starts exactly 10 cm from the contact /
release point, so in the entry frame "distance travelled = 10 cm" alone tells the policy when to close / open. On the
robot the place phase stalled 1.7 cm short and never released (runs/ros_deploy/20261123_174752). Varying the radius
breaks that shortcut: the release must come from the images / contact, not from the travelled distance.

What: for every processed bag (sorted by name -> episode_<i>, as real_to_robotwin_layout.py) and every variant
k = 0..N-1, draw one radius r ~ U[--r-min, --r-max] (seeded per (episode, k)) and rerun Stage 2
(scripts/phase_split/skill_refine.py, same Stage 1 plan --coarse-name, entry_mode contact_radius, contact_radius_m = r,
same release cap). Only the entry frames (and the motion-planner phases before them) change; the contact / release
frames and the phase ends are the same physical events. Stage 3 (VLM check) is not rerun, so labels are "grounded".
One radius per variant is used for both skills of that demo.

Writes
  <episodes>/<bag>/skill_library/<tag_prefix><k>/skill_library.json         (Stage 2 output, no media)
  <layout>/libraries/<task>/episode_<i>/<tag_prefix><k>/skill_library.json  (copy read by the exporter)
  <layout>/<tag_prefix>manifest.json   radius, entry frame, entry->contact distance per (episode, variant, skill)

  ~/anaconda3/envs/entryvla/bin/python scripts/phase_split/real_entry_radius_aug.py \\
      --episodes data/entry_process/real_dual_arm/place_mug_cardbox \\
      --layout data/entry_process/real_dual_arm/robotwin_layout --variants 5 --r-min 0.06 --r-max 0.15
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")


def entry_stats(lib_path, episode_npz):
    """Per skill: VLA entry frame, contact frame and the TCP distance between them (W, m)."""
    lib = json.load(open(lib_path))
    E = np.load(episode_npz)
    out = []
    for s in lib["skills"]:
        vla = [p for p in s["phases"] if p["executor"] == "vla"]
        if not vla:
            out.append({"id": s["id"], "vla": False})
            continue
        e, c = vla[0]["start_frame"], s.get("contact_frame")
        pos = E[f"tcp/{s['arm']}"][:, :3, 3]               # FK TCP position per frame (W = rail_link)
        out.append({"id": s["id"], "skill": s["skill"], "arm": s["arm"], "label": s.get("label"),
                    "entry_rule": s.get("entry_rule"), "entry_frame": int(e), "contact_frame": c,
                    "vla_end_frame": int(vla[-1]["end_frame"]),
                    "entry_to_contact_m": None if c is None else round(float(np.linalg.norm(pos[e] - pos[c])), 4)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, help="folder of processed bag folders (rosbag2_*)")
    ap.add_argument("--layout", required=True, help="RoboTwin layout root (real_to_robotwin_layout.py --out)")
    ap.add_argument("--task", default="place_mug_cardbox_real")
    ap.add_argument("--coarse-name", default="qwen38", help="Stage 1 plan skill_coarse/<name>.json")
    ap.add_argument("--tag-prefix", default="qwen38_cr_aug")
    ap.add_argument("--variants", type=int, default=5)
    ap.add_argument("--r-min", type=float, default=0.06)
    ap.add_argument("--r-max", type=float, default=0.15)
    ap.add_argument("--release-still-max-s", type=float, default=1.0, help="same release cap as the 10 cm library")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print the radii; no Stage 2 runs, no files")
    a = ap.parse_args()
    if not (1 <= a.variants <= 20 and 0.02 <= a.r_min <= a.r_max <= 0.30):
        ap.error("need 1 <= --variants <= 20 and 0.02 <= --r-min <= --r-max <= 0.30")
    bags = sorted(d for d in glob.glob(os.path.join(a.episodes, "rosbag2_*")) if os.path.isdir(d))
    index = json.load(open(os.path.join(a.layout, "index.json")))
    # the layout's episode numbering must be the same bag order (episode_i <-> i-th bag by name)
    if {f"episode_{i}": os.path.basename(b) for i, b in enumerate(bags)} != index["episodes"]:
        raise SystemExit("bag order differs from the layout's index.json (rebuild the layout first)")

    # 1) radii: one per (episode, variant), from a generator seeded by (seed, episode, variant) -> reproducible
    plan = [(i, b, k, float(np.random.default_rng([a.seed, i, k]).uniform(a.r_min, a.r_max)))
            for i, b in enumerate(bags) for k in range(a.variants)]
    if a.dry_run:
        print(json.dumps([{"episode": i, "variant": k, "radius_m": round(r, 4)} for i, _, k, r in plan], indent=1))
        return

    rows = []
    for i, b, k, r in plan:
        tag = f"{a.tag_prefix}{k}"
        out = os.path.join(b, "skill_library", tag)
        # 2) Stage 2 with this radius (same Stage 1 plan and signals as the 10 cm library; no media, no Stage 3)
        cmd = [sys.executable, os.path.join(HERE, "skill_refine.py"),
               "--coarse", os.path.join(b, "skill_coarse", f"{a.coarse_name}.json"),
               "--signals", os.path.join(b, "signals"), "--out", out, "--no-media",
               f"refine.release_still_max_s={a.release_still_max_s}", "refine.entry_mode=contact_radius",
               f"refine.contact_radius_m={r:.4f}"]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"Stage 2 failed for {b} variant {k}:\n{res.stderr[-2000:]}")
        lib = os.path.join(out, "skill_library.json")
        # 3) copy into the layout, where the exporter globs libraries/<task>/episode_*/<tag>/
        dst = os.path.join(a.layout, "libraries", a.task, f"episode_{i}", tag)
        os.makedirs(dst, exist_ok=True)
        shutil.copy(lib, dst)
        st = entry_stats(lib, os.path.join(b, "episode.npz"))
        rows.append({"episode": i, "bag": os.path.basename(b), "variant": k, "tag": tag, "radius_m": round(r, 4),
                     "skills": st})
        print(f"episode_{i} {tag} r={r:.3f} " + " ".join(
            f"{s['id']}:entry {s.get('entry_frame')} d={s.get('entry_to_contact_m')}" for s in st), flush=True)

    # 4) manifest: what the augmentation actually produced (a large radius can be clamped by the skill's start)
    d = np.array([s["entry_to_contact_m"] for row in rows for s in row["skills"] if s.get("entry_to_contact_m")])
    man = {"tag_prefix": a.tag_prefix, "variants": a.variants, "r_range_m": [a.r_min, a.r_max], "seed": a.seed,
           "coarse": a.coarse_name, "release_still_max_s": a.release_still_max_s,
           "entry_to_contact_m": {"min": float(d.min()), "median": float(np.median(d)), "max": float(d.max())},
           "rows": rows}
    json.dump(man, open(os.path.join(a.layout, f"{a.tag_prefix}manifest.json"), "w"), indent=1)
    print(json.dumps(man["entry_to_contact_m"]), "->", os.path.join(a.layout, f"{a.tag_prefix}manifest.json"))


if __name__ == "__main__":
    main()

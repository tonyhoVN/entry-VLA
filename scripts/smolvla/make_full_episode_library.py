#!/usr/bin/env python3
"""Minimal per-episode "skill library" files for a bare-VLA (whole-demo) export, without skill segmentation.

scripts/pi05/export_pi05_skill_lerobot.py --full-episode reads only two things from a skill library: the episode's
task instruction ("instruction") and which arm(s) act (the "arm" of its skills); the phases are not used. For a
single-arm RoboTwin task both are already in the collected demo, so the Qwen segmentation is not needed:
  instruction  first "seen" entry of <raw>/instruction/episode_<i>.json (the same choice as skill_segment.py)
  acting arm   scene_info.json episode_<i>.info["{a}"] (the arm RoboTwin's expert used: "left" / "right")
Writes <out>/<task>/episode_<i:07d>/<tag>/skill_library.json with format "full_episode_stub_v1", one skill record
{"arm", "skill": "full_episode", "label": "full_episode", "phases": []} and the provenance of both fields. Not usable
for the skill (segment) export: it has no phases.

  python scripts/smolvla/make_full_episode_library.py \\
      --raw data/raw/robotwin/demo_custom_fr3duo_soft_realcam_n50/place_mug_cardbox/fr3_duo_soft_realcam \\
      --task place_mug_cardbox --out data/entry_process/fr3duo_soft_realcam_n50/skill_library_full
  ... --instruction "Pick up the mug and place inside the cardbox" --tag full_episode_fixed_v1
                   # one fixed instruction for every episode instead of each demo's own caption (2026-11-25)
  ... --dry-run    # list what would be written
"""

import argparse
import glob
import json
import os
import re
import sys

ARMS = ("left", "right")
FORMAT = "full_episode_stub_v1"


def episode_library(raw, i, instruction=None):
    """-> library dict of RoboTwin episode i of the demo folder raw (raises on missing / malformed inputs).
    instruction: a fixed text used for every episode (provenance "fixed"); None = the demo's first seen caption."""
    instr_path = os.path.join(raw, "instruction", f"episode_{i:07d}.json")
    if instruction is not None:
        # fixed instruction: the demo caption is not read, the same text goes to every episode
        if not instruction.strip():
            raise ValueError("--instruction is empty")
        text, src = instruction.strip(), "fixed (--instruction)"
    else:
        seen = json.load(open(instr_path)).get("seen") or []
        if not seen:
            raise ValueError(f"{instr_path}: no 'seen' instruction")
        text, src = seen[0], f"{instr_path} seen[0]"
    info = json.load(open(os.path.join(raw, "scene_info.json"))).get(f"episode_{i}", {}).get("info", {})
    arm = info.get("{a}")
    if arm not in ARMS:
        raise ValueError(f"scene_info.json episode_{i}: acting arm {{a}} = {arm!r}, expected left / right")
    return {"format": FORMAT, "instruction": text,
            "skills": [{"id": 0, "arm": arm, "skill": "full_episode", "label": "full_episode", "phases": []}],
            "source": {"instruction": src, "arm": "scene_info.json info[{a}]",
                       "note": "no segmentation; for export --full-episode only"}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="RoboTwin demo folder with data/, instruction/, scene_info.json")
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True, help="library root (export --libraries)")
    ap.add_argument("--tag", default="full_episode_v1", help="library tag (export --tag)")
    ap.add_argument("--instruction", default=None,
                    help="one fixed instruction for every episode (default: each demo's first seen caption); use a "
                         "separate --tag so the per-demo-caption libraries are kept")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    # 1) episodes = the finished demos (one HDF5 each)
    eps = sorted(int(re.findall(r"(\d+)\.hdf5$", p)[0]) for p in glob.glob(os.path.join(a.raw, "data", "episode_*.hdf5")))
    if not eps:
        raise SystemExit(f"no episode_*.hdf5 in {a.raw}/data")
    # 2) one library per episode from its instruction JSON and scene_info entry
    arms = {"left": 0, "right": 0}
    for i in eps:
        lib = episode_library(a.raw, i, a.instruction)
        arms[lib["skills"][0]["arm"]] += 1
        path = os.path.join(a.out, a.task, f"episode_{i:07d}", a.tag, "skill_library.json")
        if not a.dry_run:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            json.dump(lib, open(path, "w"), indent=1)
    print(f"{'would write' if a.dry_run else 'wrote'} {len(eps)} libraries ({a.tag}) to {a.out}/{a.task}: "
          f"episodes {eps[0]}..{eps[-1]}, acting arm left {arms['left']} / right {arms['right']}, instruction "
          f"{repr(a.instruction) if a.instruction else 'per-demo caption'}")


if __name__ == "__main__":
    sys.exit(main())

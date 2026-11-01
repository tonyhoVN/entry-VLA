#!/usr/bin/env python3
"""Regenerate the language instructions of recorded RoboTwin demos from the current task templates, without
re-simulating (e.g. after editing description/task_instruction/<task>.json).

RoboTwin draws each episode's instructions from the templates with an RNG seeded by the episode seed, filled with
that episode's objects (scene_info.json "episode_<i>".info), via description.utils.generate_episode_descriptions;
this repeats that call (scripts/collect_data.py build_episode_instructions) and rewrites
  <dir>/instruction/episode_<i:07d>.json   {"seed", "seen", "unseen"}
  <dir>/data/episode_<i:07d>.hdf5          dataset "instructions" (JSON list of the "seen" strings)
Nothing else in the HDF5 changes. The previous instruction JSONs and HDF5 strings are saved first to
<dir>/instruction_backup_<tag>/ (refuses to run if that folder exists).

Run in the robotwin env from the entry-VLA root (server):
  ~/miniconda3/envs/robotwin/bin/python scripts/robotwin/regenerate_instructions.py \\
      --dir data/raw/robotwin/demo_robodojo_fr3duo/hanging_mug/fr3_duo --task hanging_mug --tag with_rotate
  ... --dry-run     # print old -> new first instruction per episode; write nothing
"""

import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="<save_path>/<config>/<task>/<embodiment dir> of the demos")
    ap.add_argument("--task", required=True)
    ap.add_argument("--tag", required=True, help="backup folder suffix, e.g. with_rotate")
    ap.add_argument("--language-num", type=int, default=100, help="task config language_num (RoboTwin default 100)")
    ap.add_argument("--robotwin-root", default="ext/RoboTwin")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    d = os.path.abspath(a.dir)
    root = os.path.abspath(a.robotwin_root)
    with open(os.path.join(d, "seed.txt")) as f:
        seeds = [int(s) for s in f.read().split()]
    with open(os.path.join(d, "scene_info.json")) as f:
        scene = json.load(f)
    backup = os.path.join(d, f"instruction_backup_{a.tag}")
    if not a.dry_run and os.path.exists(backup):
        raise SystemExit(f"{backup} exists; pick another --tag")

    import h5py
    os.chdir(root)                                   # templates are read relative to RoboTwin's root
    sys.path.insert(0, root)
    from description.utils.generate_episode_instructions import generate_episode_descriptions

    fallback = a.task.replace("_", " ")
    done = 0
    for i, seed in enumerate(seeds):
        h5 = os.path.join(d, "data", f"episode_{i:07d}.hdf5")
        js = os.path.join(d, "instruction", f"episode_{i:07d}.json")
        if not os.path.exists(h5):
            continue
        info = scene.get(f"episode_{i}", {}).get("info", {})
        gen = generate_episode_descriptions(a.task, [info], a.language_num, seed=seed)
        new = gen[0] if gen else {"seen": [], "unseen": []}
        new = {"seed": seed, **{k: new.get(k) or [fallback] for k in ("seen", "unseen")}}
        with h5py.File(h5, "r") as f:
            old_h5 = f["instructions"][()]
        old_h5 = old_h5.decode() if isinstance(old_h5, bytes) else str(old_h5)
        old_js = json.load(open(js)) if os.path.exists(js) else None
        print(f"episode {i} (seed {seed}): {json.loads(old_h5)[0]!r} -> {new['seen'][0]!r}")
        if a.dry_run:
            continue
        os.makedirs(backup, exist_ok=True)
        with open(os.path.join(backup, f"episode_{i:07d}.json"), "w") as f:
            json.dump({"instruction_json": old_js, "hdf5_instructions": json.loads(old_h5)}, f, indent=2)
        os.makedirs(os.path.dirname(js), exist_ok=True)
        with open(js, "w", encoding="utf-8") as f:
            json.dump(new, f, ensure_ascii=False, indent=2)
        with h5py.File(h5, "r+") as f:
            del f["instructions"]
            f.create_dataset("instructions", data=json.dumps(new["seen"], ensure_ascii=False),
                             dtype=h5py.string_dtype(encoding="utf-8"))
        done += 1
    print(f"{'dry run: ' if a.dry_run else ''}{done if not a.dry_run else len(seeds)} episodes"
          + ("" if a.dry_run else f", backup in {backup}"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Review pack for one skill_library.json (for human / agent QA of the decomposition): in --out,
  overview_<arm>.png   16 evenly spaced frames of that arm's tinted video, each with frame index and time
  boundaries.png       per skill / phase boundary: frames b-6, b-3, b, b+3, b+6 of the arm's video
  contact_sheet.png    copied from the library folder
  summary.json         instruction, plan, skills (arm, status, frames, phases, Stage 3), unexplained events

  python scripts/phase_split/skill_qa_pack.py \\
      --library data/entry_process/skill_library/right_open_box/episode0/qwen38_skill_v1/skill_library.json \\
      --out data/entry_process/skill_qa/right_open_box
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.perception import video_segment as vs  # noqa: E402


def grid(imgs, cols):
    h, w = imgs[0].shape[:2]
    rows = []
    for i in range(0, len(imgs), cols):
        r = imgs[i:i + cols] + [np.full_like(imgs[0], 255)] * (cols - len(imgs[i:i + cols]))
        rows.append(np.concatenate([x[:h, :w] for x in r], 1))
    return np.concatenate(rows, 0)


def main():
    import cv2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=480)
    a = ap.parse_args()
    lib = json.load(open(a.library))
    coarse = json.load(open(lib["coarse"]))
    videos = coarse["arm_videos"]
    os.makedirs(a.out, exist_ok=True)
    infos = {arm: vs.probe_video(p) for arm, p in videos.items()}
    save = lambda name, img: cv2.imwrite(os.path.join(a.out, name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))  # noqa
    for arm, info in infos.items():
        idx = np.unique(np.round(np.linspace(0, info.num_frames - 1, 16)).astype(int))
        fr = vs.read_frames(info, idx, a.max_side)
        save(f"overview_{arm}.png", vs._label(grid([vs._label(f, [f"frame {i}  t={info.timestamps[i]:.2f}s"])
                                                    for i, f in zip(idx, fr)], 4),
                                              [f"{arm} arm video ({lib['arm_colors'].get(arm, '')} tint = this arm)"]))
    rows = []
    for s in lib["skills"]:
        if not s.get("phases"):
            continue
        info = infos[s["arm"]]
        for p in s["phases"]:
            b = p["start_frame"]
            offs = [b + d for d in (-6, -3, 0, 3, 6) if 0 <= b + d < info.num_frames]
            fr = vs.read_frames(info, offs, 320)
            strip = np.concatenate([vs._label(f, [f"{'>' if o == b else ''}frame {o}"]) for o, f in zip(offs, fr)], 1)
            rows.append(vs._label(strip, [f"{s['id']} {s['skill']} {s['object']} ({s['arm']}): start of phase "
                                          f"'{p['phase']}' [{p['executor']}] at frame {b}"]))
    if rows:
        W = max(r.shape[1] for r in rows)
        save("boundaries.png", np.concatenate([np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)), constant_values=255)
                                               for r in rows], 0))
    cs = os.path.join(os.path.dirname(a.library), "contact_sheet.png")
    if os.path.exists(cs):
        shutil.copy(cs, os.path.join(a.out, "contact_sheet.png"))
    keep = ("id", "skill", "object", "target", "arm", "stage1_arm", "stage1_arm_source", "claims", "status",
            "start_frame", "end_frame", "phases", "stage3", "stage3_support", "label", "confidence", "object_actor",
            "ends_at_episode_end", "entry_rule", "incomplete", "parent", "dual", "dual_source", "role", "coordination",
            "out_of_plan_order", "order_inversion_with")
    summ = {"instruction": lib["instruction"], "num_frames": lib["num_frames"], "arm_colors": lib["arm_colors"],
            "plan": lib["plan"], "skills": [{k: s.get(k) for k in keep} for s in lib["skills"]],
            "unexplained_events": lib["unexplained_events"], "arm_timelines": lib.get("arm_timelines"),
            "bimanual_skills": lib.get("bimanual_skills"), "coordination_segments": lib.get("coordination_segments"),
            "fps": round(1.0 / float(np.median(np.diff(next(iter(infos.values())).timestamps))), 3)}
    for s in summ["skills"]:
        for p in s.get("phases") or []:
            for k in ("start_tcp", "end_tcp", "start_time_s", "end_time_s"):
                p.pop(k, None)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1, default=str)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

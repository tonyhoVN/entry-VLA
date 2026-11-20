#!/usr/bin/env python3
"""No-model stand-in for skill_segment.py (Stages 0 + 1): write a coarse file from a hand-written plan, for when no
video-language model is served. The plan goes through the same validation as a model's plan (skill_decompose.
validate_plan: missing pick-ups inserted, kinds assigned). Stage 1 is empty: no arm claims any skill, so skill_refine.py
assigns arms and boundaries from the physical events alone (arm "any" lets the physics choose the arm).
The output is marked plan_source = "manual", stage1 = "none"; report results from it as such, not as the VLM method.

  python scripts/phase_split/skill_plan_manual.py \\
      --instruction "pick up the mug and place it on top of the cardbox" \\
      --skill pick_up:any:mug --skill place:any:mug:cardbox \\
      --arm-video left=data/entry_process/real_dual_arm/<bag>/views/arm_left.mp4 \\
      --arm-video right=data/entry_process/real_dual_arm/<bag>/views/arm_right.mp4 \\
      --output data/entry_process/real_dual_arm/<bag>/skill_coarse/manual.json
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from entry_vla.perception import skill_decompose as sd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--skill", action="append", required=True, metavar="SKILL:ARM:OBJECT[:TARGET]",
                    help=f"in plan order; SKILL in {sorted(sd.SKILLS)}, ARM in {sd.PLAN_ARMS}")
    ap.add_argument("--vla-instruction", action="append", default=[], metavar="TEXT",
                    help="per --skill, in the same order (default: '<skill> the <object> [on the <target>]')")
    ap.add_argument("--arm-video", action="append", required=True, metavar="ARM=PATH")
    ap.add_argument("--output", required=True)
    ap.add_argument("--dry-run", action="store_true", help="print the validated plan only")
    a = ap.parse_args()
    if a.vla_instruction and len(a.vla_instruction) != len(a.skill):
        ap.error("--vla-instruction: give one per --skill (or none)")
    raw = []
    for s in a.skill:
        p = s.split(":")
        if len(p) < 3:
            ap.error(f"--skill {s!r}: expected SKILL:ARM:OBJECT[:TARGET]")
        raw.append({"skill": p[0], "arm": p[1], "object": p[2], "target": p[3] if len(p) > 3 else None,
                    "vla_instruction": f"{p[0].replace('_', ' ')} the {p[2]}" + (f" on the {p[3]}" if len(p) > 3 else "")})
    # explicit per-skill VLA prompts replace the template text (same order as --skill)
    for r, text in zip(raw, a.vla_instruction):
        r["vla_instruction"] = text
    # same validation / repair as a model plan
    skills, errs, warns = sd.validate_plan({"skills": raw})
    if errs:
        raise SystemExit("plan errors: " + "; ".join(errs))
    videos = dict(x.split("=", 1) for x in a.arm_video)
    for s in skills:
        print(s["id"], s["skill"], s["arm"], s["object"], "->", s.get("target"), "|", s["vla_instruction"], s["kind"])
    if a.dry_run:
        return
    from entry_vla.perception import video_segment as vs
    contexts = {arm: json.load(open(os.path.splitext(p)[0] + ".json"))["camera_context"] for arm, p in videos.items()}
    n = vs.probe_video(next(iter(videos.values()))).num_frames
    per_arm = {arm: {"skills": {}, "timeline": [], "unplanned": [], "metadata": {"stage": "none (manual plan)"}}
               for arm in videos}
    out = {"format": "entry_vla.skill_coarse/1", "instruction": a.instruction, "plan_source": "manual", "stage1": "none",
           "plan": {"instruction": a.instruction, "skills": skills,
                    "metadata": {"stage": "plan", "version": "manual", "warnings": warns}},
           "arm_videos": videos, "contexts": contexts, "per_arm": per_arm, "num_video_frames": n,
           "skills": sd.merge_arms(skills, per_arm, n)}
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("wrote", a.output)


if __name__ == "__main__":
    main()

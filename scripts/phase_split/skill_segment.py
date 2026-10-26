#!/usr/bin/env python3
"""Skill-library Stages 0 + 1: plan the core skills from the instruction (language model, text only), then segment
each arm's video into those skills (video-language model, one query per arm on the tinted fixed view + that arm's
wrist camera; camera context from the video's sidecar JSON). Each arm's skills are tiled over the video in plan
order. Library: src/entry_vla/perception/skill_decompose.py. Output: --output JSON (plan, per-arm answers, merged
skills); --plan-only stops after Stage 0.

  python scripts/phase_split/skill_segment.py \\
      --arm-video left=data/entry_process/robotwin_views_masked/hanging_mug/episode_0000000/arm_left.mp4 \\
      --arm-video right=data/entry_process/robotwin_views_masked/hanging_mug/episode_0000000/arm_right.mp4 \\
      --instruction "Use your left arm to pick the mug ..." --base-url http://localhost:8000/v1 \\
      --output data/entry_process/skill_coarse/hanging_mug/episode_0000000/qwen38.json
"""

import argparse
import json
import logging
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from entry_vla.perception import skill_decompose as sd  # noqa: E402
from entry_vla.perception import video_segment as vs  # noqa: E402
from entry_vla.utils.config import load_config  # noqa: E402

DEFAULT_CONFIG = os.path.join(HERE, "..", "..", "configs", "skill_library.yaml")
STAGE1_CONFIG = os.path.join(HERE, "..", "..", "configs", "video_segment.yaml")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--arm-video", action="append", default=[], metavar="ARM=PATH", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--instruction")
    g.add_argument("--instruction-json", help="RoboTwin instruction JSON (first 'seen' entry)")
    ap.add_argument("--backend", default=None, choices=sorted(vs.BACKENDS))
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="validate inputs and print the plan prompt; no model call")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config, a.overrides)
    videos = dict(x.split("=", 1) for x in a.arm_video)
    if set(videos) - set(sd.ARMS):
        raise SystemExit(f"--arm-video arms must be in {sd.ARMS}")
    instr = a.instruction or json.load(open(a.instruction_json))["seen"][0]
    contexts = {arm: json.load(open(os.path.splitext(p)[0] + ".json"))["camera_context"] for arm, p in videos.items()}
    if a.dry_run:
        print(sd.PLAN_PROMPT.format(robot=sd.ONE_ARM if len(videos) == 1 else sd.TWO_ARMS, skills=sd._skill_list(),
                                    instruction=instr))
        print(json.dumps({"videos": videos, "contexts": contexts}, indent=1))
        return
    name = a.backend or cfg["backend"]
    bopts = dict(load_config(STAGE1_CONFIG, []).get("backends", {}).get(name, {}))
    if a.base_url:
        bopts["base_url"] = a.base_url
    be = vs.make_backend(name, **bopts)
    pbe = vs.make_backend(name, **{**bopts, **cfg.get("plan", {})})
    single = next(iter(videos)) if len(videos) == 1 else None  # one-arm robot (LIBERO: 'right')
    plan = sd.plan_skills(instr, pbe, cfg["retries"], robot=sd.ONE_ARM if single else sd.TWO_ARMS)
    if single:  # every skill is this arm's (a 'both' / handover answer cannot happen on one arm)
        for s in plan["skills"]:
            if s["arm"] != single:
                s["plan_arm"], s["arm"] = s["arm"], single
    out = {"format": "entry_vla.skill_coarse/1", "instruction": instr, "plan": plan, "arm_videos": videos,
           "contexts": contexts}
    for s in plan["skills"]:
        print(s["id"], s["skill"], s["arm"], s["object"], "->", s.get("target"), "|", s["vla_instruction"])
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    if not a.plan_only:
        smp = cfg["sampling"]
        per_arm = {arm: sd.segment_arm(p, plan["skills"], be, contexts[arm], sample_fps=smp["fps"],
                                       max_frames=smp["max_frames"], max_side=smp["max_side"], retries=cfg["retries"])
                   for arm, p in videos.items()}
        n = vs.probe_video(next(iter(videos.values()))).num_frames
        out["per_arm"] = per_arm
        out["num_video_frames"] = n
        out["skills"] = sd.merge_arms(plan["skills"], per_arm, n)
        for s in out["skills"]:
            print(s["id"], s["skill"], "arm", s["stage1_arm"], f"({s['stage1_arm_source']})", "claims",
                  {k: (v["start_frame"], v["end_frame"]) for k, v in s["claims"].items()},
                  "tile", (s.get("stage1_start_frame"), s.get("stage1_end_frame")))
    with open(a.output, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("wrote", a.output)


if __name__ == "__main__":
    main()

"""Skill-library decomposition of a bimanual demonstration (method: docs/skill_library_decomposition.md).

Stage 0, plan:     a language model reads the instruction and writes the ordered core skills (one arm, one object,
                   one skill such as "come and pick up", "move and place", "come and push").
Stage 1, segment:  one video-language query per arm (fixed view with per-arm colour tints + that arm's wrist camera):
                   which plan skills THIS arm performs and when. Each arm's skills are then tiled over the video in
                   plan order (contiguous, ordered, covering the arm's timeline).
Stage 2, phases:   each skill is matched to a physical event of the event-based labeller (grasp / place / contact,
                   event_segment.label_arm_multi), its boundaries move to the physical ones, and it is split into
                   a few phases, each with an executor: motion_planner (free travel, carrying, retreat), vla (contact-
                   rich manipulation: grasp-lift, place-release, push / open / press ...) or none (waiting, holding).
The result is one skill-library record per skill: arm, object, VLA instruction, frames, phases, entry pose.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .video_segment import (CORRECTION_TEMPLATE, TIMING_FRAMES, extract_json, first_turn, make_backend, probe_video,
                            read_frames, sample_indices)

log = logging.getLogger(__name__)

PLAN_VERSION = "skill_plan_v1"
SEGMENT_VERSION = "skill_segment_v1_arm"

# core skills: kind decides the physical event and the phase template
#   grasp:   travel (MP) -> grasp (VLA: final approach, close, lift)
#   place:   carry (MP, holding) -> place (VLA: lower, release) -> retreat (MP)
#   contact: travel (MP) -> manipulate (VLA) -> retreat (MP)
SKILLS: Dict[str, Dict[str, str]] = {
    "pick_up": {"kind": "grasp", "verb": "picks up", "desc": "move to the object, grasp it and lift it"},
    "place": {"kind": "place", "verb": "places", "desc": "carry the held object to the target and put it down there"},
    "hang": {"kind": "place", "verb": "hangs", "desc": "carry the held object to the target and hang it there"},
    "insert": {"kind": "place", "verb": "inserts", "desc": "carry the held object to the target and insert it"},
    "stack": {"kind": "place", "verb": "stacks", "desc": "carry the held object onto another object and release it"},
    "push": {"kind": "contact", "verb": "pushes", "desc": "move to the object and push it"},
    "pull": {"kind": "contact", "verb": "pulls", "desc": "move to the object and pull it"},
    "press": {"kind": "contact", "verb": "presses", "desc": "move to the button / switch and press it"},
    "open": {"kind": "contact", "verb": "opens", "desc": "move to the door / lid / drawer and open it"},
    "close": {"kind": "contact", "verb": "closes", "desc": "move to the door / lid / drawer and close it"},
    "rotate": {"kind": "contact", "verb": "rotates", "desc": "move to the object and rotate it"},
    "slide": {"kind": "contact", "verb": "slides", "desc": "move to the object and slide it along a surface"},
    "wipe": {"kind": "contact", "verb": "wipes", "desc": "move to the surface and wipe it"},
    "flip": {"kind": "contact", "verb": "flips", "desc": "move to the object and flip it over"},
    "handover": {"kind": "handover", "verb": "hands over",
                 "desc": "one arm passes the held object to the other arm (arm: both)"},
}
ARMS = ("left", "right")
PLAN_ARMS = ("left", "right", "both", "any")
# per-frame bimanual coordination (Stage 2)
COORDINATION = ("none", "single", "dual_same_object", "dual_parallel")
# Stage 3 description verbs that count as the same skill (a lid closed by pushing is a close)
EQUIVALENT = {"pick_up": {"pick_up", "lift"}, "place": {"place", "stack", "insert", "hang"},
              "hang": {"hang", "place", "insert"}, "insert": {"insert", "place", "hang"}, "stack": {"stack", "place"},
              "close": {"close", "push", "press"}, "open": {"open", "pull", "lift", "rotate"},
              "press": {"press", "push", "flip", "rotate"}, "push": {"push", "slide", "press", "close"},
              "pull": {"pull", "open", "slide"}, "rotate": {"rotate", "flip", "open", "close"},
              "handover": {"handover", "place", "pick_up"}}
EXECUTOR = {"travel": "motion_planner", "carry": "motion_planner", "retreat": "motion_planner",
            "grasp": "vla", "place": "vla", "manipulate": "vla", "wait": "none", "hold": "none", "rest": "none"}


# ---------------------------------------------------------------------------------------------- Stage 0: plan

TWO_ARMS = 'a robot with two arms, "left" and "right" (named from the robot\'s own point of view)'
ONE_ARM = 'a robot with ONE arm, called "right" (use "arm": "any" or "right" for every skill; there is no other arm)'
PLAN_PROMPT = """You plan robot tasks for {robot}.
Break the task instruction into the ordered list of CORE SKILLS the robot must execute.

A core skill is one arm doing one skill on one object, including the motion to get there. Skills:
{skills}

Rules:
- A pick-and-place is two skills: pick_up the object, then place / hang / insert / stack it, by the same arm.
- Repeated steps on different objects are separate skills; name each object so it can be told apart (colour, shape, position).
- Opening or closing a door, lid or drawer is one skill (open / close), even if the gripper grasps a handle.
- "arm": "left" or "right" only when the instruction says which arm does the step; "both" when the step needs BOTH arms on the same object at the same time (lifting a pot by its two handles, carrying a large tray, holding a box while opening it); otherwise "any". Words such as "left shoe" or "tips aligned left" describe objects, not arms.
- Passing an object from one arm to the other is a "handover" skill with "arm": "both", between the giving arm's pick_up and the receiving arm's place.
- Using a held object as a tool (beat with a hammer, stamp with a seal): "object" is the TOOL in the hand, "target" is what the tool acts on, e.g. {{"skill": "press", "object": "hammer", "target": "block"}}.
- Do not add skills for steps the instruction does not need, and do not add low-level motions (reach, retreat, open the gripper).
- "vla_instruction": a short imperative command for this skill alone, e.g. "pick up the red block", "place the mug on the table".
- Order the skills in the order they must happen. If two arms can work at the same time, list them in the order they start.

TASK INSTRUCTION: "{instruction}"

Return one JSON object and nothing else:
{{"skills": [{{"id": "S1", "skill": "pick_up", "arm": "any", "object": "red block", "target": null, "vla_instruction": "pick up the red block"}}]}}"""


def _skill_list() -> str:
    return "\n".join(f"- {k}: {v['desc']}" for k, v in SKILLS.items())


_SUPPORT = re.compile(r"\s+(?:on|from|off|at)\s+(?:the\s+|a\s+)?(?:table|tabletop|table top|desk|counter|surface)\b.*$",
                      re.I)


def plan_object_key(name: str) -> str:
    """Identity of a plan object: lower case, without a trailing support phrase ('left shoe on the table' and 'left
    shoe' are the same object)."""
    return _SUPPORT.sub("", name.strip()).strip().lower()


def validate_plan(obj: Any) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """(skills, errors, warnings). A place-kind skill without an earlier pick_up of the same object (plan_object_key) by a
    compatible arm gets one inserted (warning); one that names the picked object differently takes the pick's name."""
    errs, warns = [], []
    raw = obj.get("skills") if isinstance(obj, dict) else None
    if not isinstance(raw, list) or not raw:
        return [], ["'skills' must be a non-empty list"], warns
    out = []
    for i, s in enumerate(raw):
        if not isinstance(s, dict):
            errs.append(f"skills[{i}] is not an object")
            continue
        sk = str(s.get("skill", "")).strip().lower().replace(" ", "_").replace("-", "_")
        if sk not in SKILLS:
            errs.append(f"skills[{i}].skill {s.get('skill')!r} not in {sorted(SKILLS)}")
            continue
        arm = str(s.get("arm") or "any").strip().lower()
        arm = arm if arm in PLAN_ARMS else "any"
        if sk == "handover":
            arm = "both"
        obj_ = str(s.get("object") or "").strip() or "object"
        out.append({"skill": sk, "arm": arm, "object": obj_, "target": s.get("target"),
                    "vla_instruction": str(s.get("vla_instruction") or f"{sk.replace('_', ' ')} the {obj_}").strip()})
    if errs:
        return [], errs, warns
    fixed = []
    for s in out:
        if SKILLS[s["skill"]]["kind"] == "place":
            picked = [p for p in fixed if p["skill"] in ("pick_up", "handover")
                      and plan_object_key(p["object"]) == plan_object_key(s["object"])]
            if picked and picked[-1]["object"] != s["object"]:
                warns.append(f"{s['skill']} {s['object']!r} is the picked {picked[-1]['object']!r}: renamed")
                s["object"] = picked[-1]["object"]
            if not picked:
                warns.append(f"{s['skill']} {s['object']!r} has no earlier pick_up: inserted one")
                fixed.append({"skill": "pick_up", "arm": s["arm"], "object": s["object"], "target": None,
                              "vla_instruction": f"pick up the {s['object']}", "inserted": True})
            elif s["arm"] == "any" and picked[-1]["skill"] == "pick_up" and picked[-1]["arm"] in ("left", "right", "both"):
                s["arm"] = picked[-1]["arm"]
        fixed.append(s)
    for k, s in enumerate(fixed, 1):
        s["id"] = f"S{k}"
        s["order"] = k
    return assign_kinds(fixed), [], warns


_NOT_TOOL = {"the", "a", "an", "its", "it", "left", "right", "both", "arm", "arms", "hand", "hands", "gripper"}


def _tool_in(phrase: str, held: List[str]) -> Optional[str]:
    """The held object named after 'with' in a skill's command ('beat the block with the hammer' -> the held
    'hammer with claw-shaped end'), else None. Arm words ('with the left arm') do not count."""
    words = set(re.findall(r"[a-z]+", phrase.lower().split(" with ", 1)[1])) - _NOT_TOOL if " with " in phrase.lower() \
        else set()
    for o in reversed(held):
        if words & (set(re.findall(r"[a-z]+", o)) - _NOT_TOOL):
            return o
    return None


def assign_kinds(skills: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Set each plan skill's kind (in place, plan order): the vocabulary kind, except a contact skill (push, press,
    flip, rotate ...) on an object that an earlier pick_up holds and nothing has put down yet: 'held' (tool use: beat
    with a hammer, stamp with a seal, shake a bottle). A contact skill whose command names a held object after 'with'
    ('beat the block with the hammer') is also 'held': its object becomes the tool and the old object its target."""
    holding: Dict[str, bool] = {}
    for s in skills:
        s["kind"] = SKILLS[s["skill"]]["kind"]
        o = s["object"].lower()
        if s["kind"] == "contact" and holding.get(o):
            s["kind"] = "held"
        elif s["kind"] == "contact":
            tool = _tool_in(s.get("vla_instruction") or "", [k for k, v in holding.items() if v])
            if tool:
                s["kind"], s["target"] = "held", s.get("target") or s["object"]
                s["object"] = next(x["object"] for x in skills if x["object"].lower() == tool)
                s["object_from"] = "tool named in vla_instruction"
        if s["kind"] == "grasp":
            holding[o] = True
        elif s["kind"] in ("place", "handover"):
            holding[o] = s["kind"] == "handover" and holding.get(o, False)
    return skills


def plan_skills(instruction: str, backend: Any, retries: int = 1, robot: str = TWO_ARMS) -> Dict[str, Any]:
    """Stage 0: text-only plan. Returns {"instruction", "skills", "metadata"}; raises RuntimeError if no attempt
    validates."""
    be = make_backend(backend) if isinstance(backend, str) else backend
    prompt = PLAN_PROMPT.format(robot=robot, skills=_skill_list(), instruction=instruction.replace('"', "'"))
    turns = [{"role": "user", "parts": [("text", prompt)]}]
    attempts = []
    for k in range(1 + retries):
        t0 = time.time()
        text, meta = be.generate(turns)
        js = extract_json(text)
        skills, errs, warns = validate_plan(js) if js is not None else ([], ["no JSON object found"], [])
        attempts.append({"attempt": k, "latency_s": round(time.time() - t0, 3), "raw_text": text, "errors": errs, **meta})
        if skills:
            return {"instruction": instruction, "skills": skills,
                    "metadata": {"stage": "plan", "version": PLAN_VERSION, "prompt": prompt, "backend": be.describe(),
                                 "warnings": warns, "attempts": attempts}}
        turns += [{"role": "assistant", "parts": [("text", text)]},
                  {"role": "user", "parts": [("text", CORRECTION_TEMPLATE.replace("OUTPUT SCHEMA and FIELD VALUES",
                                                                                   "JSON format").format(
                      errors="\n".join(f"- {e}" for e in errs[:20])))]}]
    raise RuntimeError(f"skill plan failed after {len(attempts)} attempts: {attempts[-1]['errors'][:3]}")


# ---------------------------------------------------------------------------------------------- Stage 1: segment

SEGMENT_PROMPT = """You are annotating ONE robot arm in a demonstration video, to cut it into core skills for a robot skill library.
Your annotation must describe what the video shows.

SETUP:
{context}

SKILL PLAN for the whole robot, in order (from the task instruction; some skills may be done by the other arm, and the plan may be wrong):
{plan}

VIDEO:
- {timing}
- The video spans 0.00 to {duration} seconds.

PROCEDURE:
Step 1, timeline. Go through the frames in order. About every second, and whenever something changes, write one entry: the time; whether THIS arm's gripper is empty or holding an object, and which (look at the WRIST panel); what THIS arm does; which objects move.
Step 2, skills. For EACH plan skill decide from the timeline whether THIS arm performs it ("performed": true) and when.
- A skill includes the motion that leads to it. pick_up: from when this arm starts moving toward the object until the object is lifted. place / hang / insert / stack: from right after the pick_up until the object is released and the arm has moved away. push / press / open / close / ...: from when this arm starts moving toward the object until it has moved away after the contact.
- The skills THIS arm performs follow the plan order, do not overlap, and together cover the time this arm is active.
- "performed": true only if THIS arm (the one with the WRIST camera, tinted as described above) visibly does it. If the other arm does it, or nobody does, "performed": false with null times. For a skill done by BOTH arms together (or a handover), answer for THIS arm's part.
- If THIS arm does something the plan does not list, describe it in "unplanned".
Step 3. Return one JSON object and nothing else.

OUTPUT SCHEMA:
{{
  "timeline": [{{"t": 0.0, "gripper": "empty", "arm": "moving toward the cup", "objects": "cup on the table"}}],
  "skills": [{{"id": "S1", "performed": true, "start_time": 0.0, "end_time": 3.0, "evidence": "t=1.5-3.0: the cup is between the fingers in WRIST and rises"}}],
  "unplanned": []
}}"""


def plan_text(skills: Sequence[Dict[str, Any]]) -> str:
    rows = []
    for s in skills:
        who = {"any": "arm not specified", "both": "BOTH arms together"}.get(s["arm"], f"{s['arm']} arm")
        tgt = f" -> {s['target']}" if s.get("target") else ""
        rows.append(f"{s['id']}: {s['skill']} {s['object']}{tgt} ({who}): {SKILLS[s['skill']]['desc']}")
    return "\n".join(rows)


def validate_arm_answer(obj: Any, skills: Sequence[Dict[str, Any]], duration: float,
                        tol: float = 0.25) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """{skill id: {"performed", "start_time", "end_time", "evidence"}} for every plan skill, and errors."""
    if not isinstance(obj, dict) or not isinstance(obj.get("skills"), list):
        return {}, ["'skills' must be a list"]
    errs, out = [], {}
    ids = {s["id"] for s in skills}
    for i, r in enumerate(obj["skills"]):
        if not isinstance(r, dict) or r.get("id") not in ids:
            errs.append(f"skills[{i}].id must be one of {sorted(ids)}")
            continue
        perf = r.get("performed")
        if not isinstance(perf, bool):
            errs.append(f"{r['id']}: 'performed' must be true or false")
            continue
        ts = []
        for k in ("start_time", "end_time"):
            v = r.get(k)
            if v is None:
                ts.append(None)
            elif isinstance(v, (int, float)) and -tol <= v <= duration + tol:
                ts.append(float(min(max(v, 0.0), duration)))
            else:
                errs.append(f"{r['id']}.{k}={v!r} must be null or a number in [0, {duration:.2f}]")
                ts.append(None)
        if None not in ts and ts[1] < ts[0]:
            errs.append(f"{r['id']}: end_time < start_time")
        out[r["id"]] = {"performed": perf, "start_time": ts[0] if perf else None, "end_time": ts[1] if perf else None,
                        "evidence": r.get("evidence")}
    if not out and not errs:
        errs.append("no plan skill answered")
    for s in skills:  # a skill the answer leaves out: not performed by this arm (Stage 2 can still ground it)
        if s["id"] not in out and not errs:
            out[s["id"]] = {"performed": False, "start_time": None, "end_time": None, "evidence": None,
                            "missing_from_answer": True}
    return out, errs


def segment_arm(video: str, skills: Sequence[Dict[str, Any]], backend: Any, context: str, *, sample_fps: float = 3.0,
                max_frames: int = 64, max_side: Optional[int] = 960, retries: int = 1) -> Dict[str, Any]:
    """Stage 1 for one arm's video. Returns {"skills": {id: ...}, "timeline", "unplanned", "metadata"}."""
    be = make_backend(backend) if isinstance(backend, str) else backend
    info = probe_video(video)
    idx = sample_indices(info.timestamps, sample_fps, max_frames)
    frames, times = read_frames(info, idx, max_side), info.timestamps[idx]
    prompt = SEGMENT_PROMPT.format(context=context, plan=plan_text(skills), timing=TIMING_FRAMES.format(n=len(idx)),
                                   duration=f"{info.duration:.2f}")
    turns = [first_turn(prompt, "frames", frames, times)]
    attempts, res, js = [], None, None
    for k in range(1 + retries):
        t0 = time.time()
        text, meta = be.generate(turns)
        js = extract_json(text)
        res, errs = validate_arm_answer(js, skills, info.duration) if js is not None else ({}, ["no JSON object found"])
        attempts.append({"attempt": k, "latency_s": round(time.time() - t0, 3), "raw_text": text, "errors": errs, **meta})
        if not errs:
            break
        res = None
        turns += [{"role": "assistant", "parts": [("text", text)]},
                  {"role": "user", "parts": [("text", CORRECTION_TEMPLATE.format(
                      errors="\n".join(f"- {e}" for e in errs[:20])))]}]
    md = {"stage": "skill_segment", "version": SEGMENT_VERSION, "video": info.meta(), "prompt": prompt,
          "backend": be.describe(), "sampling": {"sample_fps": sample_fps, "max_frames": max_frames, "max_side": max_side,
                                                 "frame_indices": idx.tolist()}, "attempts": attempts}
    if res is None:
        raise RuntimeError(f"skill segmentation of {video} failed: {attempts[-1]['errors'][:3]}")
    for r in res.values():  # nearest real frame (derived)
        for k in ("start", "end"):
            t = r[f"{k}_time"]
            r[f"{k}_frame"] = None if t is None else int(np.argmin(np.abs(info.timestamps - t)))
    return {"skills": res, "timeline": js.get("timeline"), "unplanned": js.get("unplanned"), "metadata": md}


def tile(intervals: Sequence[Tuple[Optional[float], Optional[float]]], lo: float, hi: float,
         min_len: float = 1.0) -> List[Tuple[float, float]]:
    """Contiguous ordered cover of [lo, hi] by len(intervals) segments. Inner boundary k = midpoint of interval k-1's
    end and interval k's start (whichever is known); unknown boundaries are interpolated; boundaries are made
    non-decreasing (pool-adjacent-violators) and each segment gets at least ``min_len`` when room allows."""
    n = len(intervals)
    if n == 0:
        return []
    b: List[Optional[float]] = [lo] + [None] * (n - 1) + [hi]
    for k in range(1, n):
        e_prev, s_next = intervals[k - 1][1], intervals[k][0]
        vals = [v for v in (e_prev, s_next) if v is not None]
        b[k] = float(np.mean(vals)) if vals else None
    known = [i for i, v in enumerate(b) if v is not None]
    arr = np.interp(np.arange(n + 1), known, [b[i] for i in known])
    # isotonic (non-decreasing) fit of the inner boundaries, ends fixed
    blocks = [[float(v), 1] for v in arr]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / (blocks[i][1] + blocks[i + 1][1])
            blocks[i] = [v, blocks[i][1] + blocks[i + 1][1]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    arr = np.concatenate([[v] * c for v, c in blocks])
    arr = np.clip(arr, lo, hi)
    arr[0], arr[-1] = lo, hi
    if (hi - lo) >= n * min_len:
        for k in range(1, n + 1):
            arr[k] = max(arr[k], arr[k - 1] + min_len) if k < n else arr[k]
        for k in range(n - 1, 0, -1):
            arr[k] = min(arr[k], arr[k + 1] - min_len)
    return [(float(arr[k]), float(arr[k + 1])) for k in range(n)]


def merge_arms(skills: Sequence[Dict[str, Any]], per_arm: Dict[str, Dict[str, Any]], num_frames: int
               ) -> List[Dict[str, Any]]:
    """Stage 1 arm assignment and tiling. Arm: the only arm that claims the skill (even against the instruction:
    generated instructions often name the wrong arm); the instruction's arm when both or neither claim it; else open
    (resolved by Stage 2). A skill for both arms (arm 'both', handover) becomes one record per arm (id 'S2.left',
    'S2.right', ``parent`` = plan id, ``dual`` = True), each with that arm's claim only. Each arm's records are tiled
    over [0, num_frames - 1] in plan order (frames)."""
    out = []
    for s in skills:
        claims = {arm: r["skills"][s["id"]] for arm, r in per_arm.items() if r["skills"].get(s["id"], {}).get("performed")}
        keep = lambda c: {k: c[k] for k in ("start_frame", "end_frame", "start_time", "end_time", "evidence")}  # noqa
        if s["arm"] == "both":
            for arm in ARMS:
                out.append({**s, "id": f"{s['id']}.{arm}", "parent": s["id"], "dual": True, "dual_source": "plan",
                            "arm": arm, "stage1_arm": arm, "stage1_arm_source": "both_arms_skill",
                            "claims": {arm: keep(claims[arm])} if arm in claims else {}})
            continue
        if s["arm"] in ARMS and (s["arm"] in claims or not claims):
            arm, why = s["arm"], "instruction"
        elif s["arm"] in ARMS and len(claims) == 1:
            arm, why = next(iter(claims)), "claim_over_instruction"
        elif len(claims) == 1:
            arm, why = next(iter(claims)), "only_claimant"
        else:
            arm, why = None, "both_claim" if claims else "no_claim"
        out.append({**s, "stage1_arm": arm, "stage1_arm_source": why,
                    "claims": {a: keep(c) for a, c in claims.items()}})
    for arm in ARMS:
        mine = [s for s in out if s["stage1_arm"] == arm]
        iv = [((s["claims"].get(arm) or {}).get("start_frame"), (s["claims"].get(arm) or {}).get("end_frame"))
              for s in mine]
        for s, (a, b) in zip(mine, tile(iv, 0, num_frames - 1)):
            s["stage1_start_frame"], s["stage1_end_frame"] = int(round(a)), int(round(b))
    return out


# ---------------------------------------------------------------------------------------------- Stage 2: phases

def physical_events(res, min_frames: int = 1) -> List[Dict[str, Any]]:
    """Events of one arm from an event_segment.ArmResult: per interaction (maximal run of manipulation segments on one
    object) a 'contact' event over the whole interaction, plus a 'grasp' event (first grasp .. end of lift) and a
    'place' event (place / release stretch) when the gripper closed on the object."""
    from .event_segment import PHASE
    groups, cur = [], []
    for g in res.segments:
        manip = g["phase"] == "manipulation" or (g["label"] == "unknown" and PHASE.get(g["candidate"]) == "manipulation")
        if manip and cur and g["object"] != cur[-1]["object"]:
            groups.append(cur)
            cur = []
        if manip:
            cur.append(g)
        elif cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    ev = []
    for n_, grp in enumerate(groups):
        s, e, ob = grp[0]["start_frame"], grp[-1]["end_frame"], grp[0]["object"]
        iid = f"{res.arm}:{n_}"
        if e - s + 1 < min_frames:
            continue
        cands = [g["candidate"] for g in grp]
        conf = float(np.mean([g["confidence"] for g in grp]))
        ev.append({"kind": "contact", "arm": res.arm, "object": ob, "s": s, "e": e, "confidence": conf,
                   "primitives": cands, "iid": iid})
        if "grasp" in cands:
            gi = cands.index("grasp")
            li = [i for i, c in enumerate(cands) if c == "lift"]
            ti = [i for i, c in enumerate(cands) if c in ("transport", "place", "release")]
            end_i = li[-1] if li else (ti[0] - 1 if ti and ti[0] > gi else gi)
            ev.append({"kind": "grasp", "arm": res.arm, "object": ob, "s": grp[gi]["start_frame"],
                       "e": grp[end_i]["end_frame"], "confidence": conf, "primitives": cands[gi:end_i + 1],
                       "iid": iid})
            # held: what the arm does with the object between the lift and the release (tool use, shaking); narrowed
            # to the object's contact with a target (hammer on block, seal on paper) when that is observed. A strike or
            # stamp moves down like a place (and demos may open the fingers at the end), so without target contact
            # before the place stretch, it is searched to the end of the interaction ('extended': only tool-use
            # skills may take such an event, not rotate / flip and not the part before a planned place).
            hs = grp[end_i + 1]["start_frame"] if end_i + 1 < len(grp) else None
            rel = [i for i, c in enumerate(cands) if c in ("place", "release") and i > end_i]
            he = grp[rel[0]]["start_frame"] - 1 if rel else e
            he_ext, extended = e, False
            om = (getattr(res, "object_masks", {}) or {}).get(ob, {})
            tgt = om.get("object_on_target")
            rot = om.get("object_rotating")
            on_in = lambda a_, b_: (np.flatnonzero(np.asarray(tgt, bool)[a_:b_ + 1]) + a_  # noqa: E731
                                    if tgt is not None and hs is not None and b_ >= a_ else np.array([], int))
            on = on_in(hs, he)
            if not len(on) and he_ext > he:
                on = on_in(max(hs, he + 1), he_ext) if hs is not None else on
                if len(on):
                    he, extended = he_ext, True
            if hs is not None and he - hs + 1 >= 3:
                s_h, e_h = (int(on[0]), int(on[-1])) if len(on) else (hs, he)
                ev.append({"kind": "held", "arm": res.arm, "object": ob, "s": s_h, "e": e_h, "confidence": conf,
                           "primitives": cands[end_i + 1:(rel[0] if rel else len(cands))], "iid": iid,
                           "target_contact": bool(len(on)), "extended": extended,
                           "rotated": None if rot is None else bool(np.asarray(rot, bool)[hs:he + 1].any())})
            if "release" in cands:
                ri = max(i for i, c in enumerate(cands) if c == "release")
                pi = [i for i, c in enumerate(cands) if c == "place" and i <= ri]
                p0 = pi[0] if pi else ri
                carry0 = end_i + 1 if end_i + 1 <= p0 else p0
                ev.append({"kind": "place", "arm": res.arm, "object": ob, "s": grp[p0]["start_frame"],
                           "e": grp[ri]["end_frame"], "carry_start": grp[carry0]["start_frame"], "confidence": conf,
                           "primitives": cands[carry0:ri + 1], "iid": iid,
                           "ends_on": _ends_on(om, grp[p0]["start_frame"], grp[ri]["end_frame"])})
    return ev


def _ends_on(om: Dict[str, Any], s: int, e: int) -> Optional[str]:
    """Where a placed object rests in the last frames of its place stretch [s, e]: 'target' (touches a non-support
    object: rack, basket, plate), 'support' (only the table), or None when neither signal is available."""
    tgt, sup = om.get("object_on_target"), om.get("object_supported")
    if tgt is None and sup is None:
        return None
    w = slice(max(s, e - 2), e + 1)
    if tgt is not None and np.asarray(tgt, bool)[w].any():
        return "target"
    return "support" if sup is not None and np.asarray(sup, bool)[w].any() else None


SUPPORT_WORDS = ("table", "surface", "desk", "ground", "floor", "counter")


def _cost(s: Dict[str, Any], ev: Dict[str, Any], num_frames: int, arm_cost: float, instructed_arm_cost: float,
          unclaimed_cost: float, object_cost: float, short_cost: float, want: Optional[str],
          target_cost: float = 60.0) -> float:
    """Cost (frames) of grounding plan skill ``s`` on physical event ``ev`` of the same kind. A place whose target is
    the table should end on the table; one onto a named object (rack, basket) should end touching it."""
    claim = s["claims"].get(ev["arm"]) or next(iter(s["claims"].values()), None)
    ref = (claim["start_frame"], claim["end_frame"]) if claim and claim["start_frame"] is not None else \
        (s.get("stage1_start_frame"), s.get("stage1_end_frame"))
    if ref[0] is None:
        c = num_frames / 4
    elif s["kind"] == "place":  # the physical place event is the end of the skill
        c = abs(ev["e"] - ref[1])
    elif s["kind"] == "grasp":  # ... the grasp is the end of the pick_up
        c = abs(ev["e"] - ref[1]) + max(0, ref[0] - ev["s"])
    else:
        c = max(0, ref[0] - ev["s"]) + max(0, ev["e"] - ref[1]) + 0.25 * (abs(ev["s"] - ref[0]) + abs(ev["e"] - ref[1]))
    if s["arm"] in ARMS and ev["arm"] != s["arm"]:
        c += instructed_arm_cost
    elif ev["arm"] not in s["claims"]:
        c += arm_cost if s["claims"] else unclaimed_cost
    if want is not None and ev["object"] is not None and want != ev["object"]:
        c += object_cost
    if ev["e"] - ev["s"] + 1 <= 2:
        c += short_cost
    if s["kind"] == "place" and ev.get("ends_on"):
        tgt = (s.get("target") or "").lower()
        to_support = not tgt or any(w in tgt for w in SUPPORT_WORDS)
        if (ev["ends_on"] == "target") == to_support:
            c += target_cost
    return float(c)


def skill_units(skills: Sequence[Dict[str, Any]]) -> List[Tuple[str, List[int]]]:
    """Records grouped for matching, in plan order, as (type, record indices):
    single [i]; pickplace [pick, place] (one arm, ONE grasp interaction); dual [left, right] (both arms, same object,
    same time); dual_pickplace [pick.left, pick.right, place.left, place.right]; handover [left, right]."""
    used, units = set(), []
    parent_idx: Dict[str, Dict[str, int]] = {}
    for i, s in enumerate(skills):
        if s.get("dual"):
            parent_idx.setdefault(s["parent"], {})[s["arm"]] = i
    obj = lambda i: skills[i]["object"].lower()  # noqa: E731
    for i, s in enumerate(skills):
        if i in used:
            continue
        if s.get("dual"):
            pair = parent_idx[s["parent"]]
            ids = [pair[a] for a in ARMS if a in pair]
            if s["kind"] == "handover":
                units.append(("handover", ids))
                used.update(ids)
                continue
            if s["kind"] == "grasp" and len(ids) == 2:  # a later dual place of the same object: one unit
                nxt = None
                for k in range(i + 1, len(skills)):
                    o = skills[k]
                    if k in used or o["object"].lower() != s["object"].lower() or o.get("parent") == s["parent"]:
                        continue
                    if o["kind"] in ("grasp", "handover") or not o.get("dual"):
                        break
                    if o["kind"] == "place":
                        nxt = parent_idx[o["parent"]]
                        break
                if nxt is not None and len(nxt) == 2:
                    unit = ids + [nxt["left"], nxt["right"]]
                    units.append(("dual_pickplace", unit))
                    used.update(unit)
                    continue
            units.append(("dual", ids))
            used.update(ids)
            continue
        unit = [i]
        if s["kind"] == "grasp":  # pick_up [+ held skills on the same object] [+ its place]: one interaction
            for k in range(i + 1, len(skills)):
                o = skills[k]
                if k in used or o["object"].lower() != obj(i):
                    continue
                if o["kind"] in ("grasp", "handover") or o.get("dual"):
                    break
                if o["kind"] == "held":
                    unit.append(k)
                    continue
                if o["kind"] == "place":
                    unit.append(k)
                    break
        used.update(unit)
        units.append(("pickplace" if len(unit) >= 2 else "single", unit))
    return sorted(units, key=lambda u: min(skills[i].get("order", i) for i in u[1]))


def detect_handovers(events: Sequence[Dict[str, Any]], sync_frames: int = 40, alone_frames: int = 10
                     ) -> List[Tuple[int, int]]:
    """Physical handovers: (giver place event, receiver grasp event) on the same object (``object_key``) and
    different arms, where the receiver closes on the object before the giver's release ends and within
    ``sync_frames`` of the giver's place stretch (both hold it at once), the giver held it alone first (its grasp
    started >= ``alone_frames`` before the receiver's) and the receiver keeps it after the release. A joint lift,
    where both arms grasp together and let go together, is not a handover."""
    by_iid: Dict[Any, Dict[str, Dict[str, Any]]] = {}
    for e in events:
        by_iid.setdefault(e.get("iid"), {})[e["kind"]] = e
    out = []
    for i, a in enumerate(events):
        if a["kind"] != "place":
            continue
        a_grasp = by_iid.get(a.get("iid"), {}).get("grasp")
        for j, b in enumerate(events):
            if b["kind"] != "grasp" or b["arm"] == a["arm"]:
                continue
            if a["object"] is not None and b["object"] is not None and object_key(a["object"]) != object_key(b["object"]):
                continue
            if not (b["s"] <= a["e"] and b["e"] >= a["s"] - sync_frames):
                continue
            b_inter = by_iid.get(b.get("iid"), {}).get("contact", b)
            if (a_grasp is not None and a_grasp["s"] + alone_frames > b["s"]) or b_inter["e"] <= a["e"]:
                continue
            out.append((i, j))
    return out


def match_skills(skills: Sequence[Dict[str, Any]], events: Sequence[Dict[str, Any]], num_frames: int,
                 arm_cost: float = 60.0, instructed_arm_cost: float = 60.0, unclaimed_cost: float = 30.0,
                 object_cost: float = 200.0, short_cost: float = 30.0, skip_cost: float = 150.0, sync_s_frames: int = 40,
                 target_cost: float = 60.0,
                 actor_of: Optional[Dict[str, Optional[str]]] = None) -> Tuple[List[Optional[int]], Dict[int, str]]:
    """Ground records on physical events: dynamic programming over ``skill_units`` in plan order. State = the last
    used frame on each arm, so each arm's skills follow plan order without overlapping; single-arm units on different
    arms may run at the same time. Dual units take one event per arm on the same object, starting within
    ``sync_s_frames`` of each other (or overlapping); a handover takes the giver's place event and the receiver's grasp
    event of the same object. Costs as in ``_cost``; leaving a record ungrounded costs max(skip_cost, T/2).
    Returns (event index per record or None, {record index: kind it was grounded as} for handover roles)."""
    skip = max(skip_cost, num_frames / 2)
    # a known wrong object always costs more than leaving the record to the second pass (skip grows with T)
    kw = dict(arm_cost=arm_cost, instructed_arm_cost=instructed_arm_cost, unclaimed_cost=unclaimed_cost,
              object_cost=max(object_cost, skip + 1.0), short_cost=short_cost, target_cost=target_cost)

    def cost(i, j, kind=None):
        rec = skills[i] if kind is None else {**skills[i], "kind": kind}
        return _cost(rec, events[j], num_frames, want=(actor_of or {}).get(skills[i]["id"]), **kw)

    def wrong_object(i, j):
        want = (actor_of or {}).get(skills[i]["id"])
        return kw["object_cost"] if want is not None and events[j]["object"] not in (None, want) else 0.0
    by_iid: Dict[Any, Dict[str, int]] = {}
    for j, ev in enumerate(events):
        by_iid.setdefault(ev.get("iid", j), {})[ev["kind"]] = j
    handovers = detect_handovers(events, sync_s_frames)
    reserved = {j for pair in handovers for j in pair}  # only handover skills may use these events
    of_kind = lambda kind, arm: [j for j, e in enumerate(events) if e["kind"] == kind and e["arm"] == arm]  # noqa

    def held_ok(i, j):  # a held rotate / flip needs the object to rotate (when rotation is observed at all)
        if events[j]["kind"] == "held" and events[j].get("extended") and skills[i]["skill"] in ("rotate", "flip"):
            return False  # a strike / stamp at the end of the interaction is no rotation
        if events[j]["kind"] != "held" or skills[i]["skill"] not in ("rotate", "flip"):
            return True
        return events[j].get("rotated") is not False
    same_obj = lambda a, b: (a["object"] is None or b["object"] is None  # noqa: E731
                             or object_key(a["object"]) == object_key(b["object"]))
    sync = lambda a, b: (a["s"] <= b["e"] and b["s"] <= a["e"]) or abs(a["s"] - b["s"]) <= sync_s_frames  # noqa
    states: Dict[Tuple[int, int], Tuple[float, Dict[int, Any]]] = {(-1, -1): (0.0, {})}
    for utype, unit in skill_units(skills):
        opts = []  # ({arm: (first, last)}, cost, {record: event or (event, kind)})
        if utype == "pickplace":
            i = unit[0]
            mids = [k for k in unit[1:] if skills[k]["kind"] == "held"]
            k = unit[-1] if skills[unit[-1]]["kind"] == "place" else None
            for kinds in by_iid.values():
                if "grasp" not in kinds or kinds["grasp"] in reserved:
                    continue
                g = kinds["grasp"]
                ev = events[g]
                # the later parts' arm and time follow from the grasp interaction: compare only with a claim on that
                # arm (another arm's claim of the same step is the usual Stage 1 confusion)
                part = lambda r, j: cost(r, j) if ev["arm"] in skills[r]["claims"] else \
                    unclaimed_cost + wrong_object(r, j)  # noqa: E731
                asg, c, last = {i: g}, cost(i, g), ev["e"]
                for n_, m in enumerate(mids):  # one held stretch per interaction: the first held skill takes it
                    if n_ == 0 and "held" in kinds and held_ok(m, kinds["held"]) \
                            and not (k is not None and events[kinds["held"]].get("extended")):
                        asg[m], last = kinds["held"], events[kinds["held"]]["e"]
                        c += part(m, kinds["held"])
                    else:
                        c += skip
                opts.append(({ev["arm"]: (ev["s"], last)}, c + (skip if k is not None else 0), dict(asg)))
                if k is not None and "place" in kinds and kinds["place"] not in reserved:
                    p_ = kinds["place"]
                    opts.append(({ev["arm"]: (ev["s"], events[p_]["e"])}, c + part(k, p_), {**asg, k: p_}))
        elif utype == "single":
            i = unit[0]
            for j, ev in enumerate(events):
                if ev["kind"] == skills[i]["kind"] and held_ok(i, j) and j not in reserved:
                    opts.append(({ev["arm"]: (ev["s"], ev["e"])}, cost(i, j), {i: j}))
        elif utype == "dual" and len(unit) == 2:
            iL, iR = unit
            kind = skills[iL]["kind"]
            for jL in of_kind(kind, "left"):
                for jR in of_kind(kind, "right"):
                    if jL in reserved or jR in reserved:
                        continue
                    a, b = events[jL], events[jR]
                    if same_obj(a, b) and sync(a, b):
                        opts.append(({"left": (a["s"], a["e"]), "right": (b["s"], b["e"])},
                                     cost(iL, jL) + cost(iR, jR) + 0.25 * abs(a["s"] - b["s"]), {iL: jL, iR: jR}))
        elif utype == "dual_pickplace":
            pL, pR, qL, qR = unit
            inter = {arm: [k_ for k_ in by_iid.values() if "grasp" in k_ and events[k_["grasp"]]["arm"] == arm]
                     for arm in ARMS}
            for kl in inter["left"]:
                for kr in inter["right"]:
                    gL, gR = events[kl["grasp"]], events[kr["grasp"]]
                    if not (same_obj(gL, gR) and sync(gL, gR)):
                        continue
                    c = cost(pL, kl["grasp"]) + cost(pR, kr["grasp"]) + 0.25 * abs(gL["s"] - gR["s"])
                    asg = {pL: kl["grasp"], pR: kr["grasp"]}
                    eL, eR = gL["e"], gR["e"]
                    if "place" in kl and "place" in kr:
                        c += cost(qL, kl["place"]) + cost(qR, kr["place"])
                        asg.update({qL: kl["place"], qR: kr["place"]})
                        eL, eR = events[kl["place"]]["e"], events[kr["place"]]["e"]
                    else:
                        c += 2 * skip
                    opts.append(({"left": (gL["s"], eL), "right": (gR["s"], eR)}, c, asg))
        elif utype == "handover" and len(unit) == 2:
            iL, iR = unit
            for giver, recv, ig, ir in (("left", "right", iL, iR), ("right", "left", iR, iL)):
                for jg, jr in handovers:  # physically detected handovers only
                    if events[jg]["arm"] != giver or events[jr]["arm"] != recv:
                        continue
                    a, b = events[jg], events[jr]
                    if same_obj(a, b):
                            opts.append(({giver: (a["s"], a["e"]), recv: (b["s"], b["e"])},
                                         cost(ig, jg, "place") + cost(ir, jr, "grasp"),
                                         {ig: (jg, "place"), ir: (jr, "grasp")}))
        new: Dict[Tuple[int, int], Tuple[float, Dict[int, Any]]] = {}

        def push(key, c, asg):
            if key not in new or c < new[key][0]:
                new[key] = (c, asg)
        for key, (c0, asg0) in states.items():
            push(key, c0 + skip * len(unit), asg0)
            for spans, c, asg in opts:
                if all(s_ > key[ARMS.index(arm)] for arm, (s_, _) in spans.items()):
                    k2 = list(key)
                    for arm, (_, e_) in spans.items():
                        k2[ARMS.index(arm)] = e_
                    push(tuple(k2), c0 + c, {**asg0, **asg})
        states = new
    best = min(states.values(), key=lambda x: x[0])[1]
    match, roles = [], {}
    for i in range(len(skills)):
        v = best.get(i)
        if isinstance(v, tuple):
            match.append(v[0])
            roles[i] = v[1]
        else:
            match.append(v)
    # second pass: single-arm records the ordered DP left out (demos may do steps in another order than the
    # instruction) take unused events of their kind that overlap nothing already used on that arm; a place follows
    # the interaction of its pick_up when that was placed here. Marked as order inversions.
    def free(j):
        e = events[j]
        return all(not (events[m]["arm"] == e["arm"] and events[m]["s"] <= e["e"] and e["s"] <= events[m]["e"])
                   for m in match if m is not None)
    for i, s in enumerate(skills):
        if match[i] is not None or s.get("dual") or s["kind"] == "handover":
            continue
        cands = [j for j, e in enumerate(events) if e["kind"] == s["kind"] and free(j) and held_ok(i, j) and j not in reserved]
        if s["kind"] == "place":
            prev = [k for k in range(i) if skills[k]["kind"] == "grasp" and skills[k]["object"].lower() == s["object"].lower()
                    and match[k] is not None]
            if prev and prev[-1] in roles.get("_second_pass", ()):
                cands = [j for j in cands if events[j].get("iid") == events[match[prev[-1]]].get("iid")]
        # Stage 1 times follow the instruction's order, which is what was violated: score without them
        untimed = {**s, "claims": {}, "stage1_start_frame": None, "stage1_end_frame": None}
        scored = sorted((_cost(untimed, events[j], num_frames, want=(actor_of or {}).get(s["id"]), **kw), j)
                        for j in cands)
        if scored and scored[0][0] < skip:
            match[i] = scored[0][1]
            roles.setdefault("_second_pass", set()).add(i)
    roles["_handovers"] = handovers
    return match, roles


def object_key(name: Optional[str]) -> Optional[str]:
    """Object identity across the links of one articulated object ('060_kitchenpot/link_0' -> '060_kitchenpot')."""
    return None if name is None else str(name).split("/")[0]


def promote_dual(skills: List[Dict[str, Any]], match: List[Optional[int]], events: Sequence[Dict[str, Any]],
                 min_overlap: float = 0.3) -> None:
    """Physical bimanual detection, in place: a single-arm record grounded on arm A whose event overlaps (>= min_overlap
    of the shorter one) an unused event of the same kind on the other arm, on the same object, that no record of that
    arm overlaps, becomes a dual skill: the record gets id '<id>.<A>' and a partner record '<id>.<B>' is added
    (``dual_source`` 'physical'). Catches e.g. lifting a pot with both arms when the plan named one arm."""
    used = {j for j in match if j is not None}
    n0 = len(skills)
    for i in range(n0):
        j = match[i]
        if j is None or skills[i].get("dual"):
            continue
        a = events[j]
        other = "right" if a["arm"] == "left" else "left"
        busy = [events[m] for m in match if m is not None and events[m]["arm"] == other]
        for k, b in enumerate(events):
            if k in used or b["arm"] != other or b["kind"] != a["kind"]:
                continue
            if a["object"] is not None and b["object"] is not None and object_key(a["object"]) != object_key(b["object"]):
                continue
            ov = min(a["e"], b["e"]) - max(a["s"], b["s"]) + 1
            if ov < min_overlap * min(a["e"] - a["s"] + 1, b["e"] - b["s"] + 1):
                continue
            if any(x["s"] <= b["e"] and b["s"] <= x["e"] for x in busy):
                continue
            pid = skills[i]["id"]
            skills[i].update({"id": f"{pid}.{a['arm']}", "parent": pid, "dual": True, "dual_source": "physical"})
            skills.append({**skills[i], "id": f"{pid}.{other}", "arm": other, "stage1_arm": other,
                           "stage1_arm_source": "physical_partner", "claims": {}})
            match.append(k)
            used.add(k)
            break


def coordination(arms_res: Dict[str, Any], T: int) -> Tuple[Dict[str, List[str]], List[Dict[str, Any]]]:
    """Per frame and arm: 'single' (only this arm is in contact with / holds an object), 'dual_same_object' (both arms
    on the same object: joint lift, handover), 'dual_parallel' (both arms on different objects), 'none' (this arm is
    not manipulating). Links of one articulated object are one object (``object_key``). Also the episode-level runs
    of single_left / single_right / dual_same_object / dual_parallel."""
    from .event_segment import PHASE
    active = {}
    for arm, res in arms_res.items():
        hold = np.asarray(res.masks.get("holding", np.zeros(T, bool)), bool)
        active[arm] = [object_key(res.owner[t]) if (PHASE.get(res.labels[t]) == "manipulation" or hold[t])
                       and res.owner[t] is not None else None for t in range(T)]
    per = {arm: [] for arm in arms_res}
    ep = []
    for t in range(T):
        L, R = active.get("left", [None] * T)[t], active.get("right", [None] * T)[t]
        if L is not None and R is not None:
            lab = "dual_same_object" if L == R else "dual_parallel"
            per.get("left", []).append(lab)
            per.get("right", []).append(lab)
            ep_lab = lab
        else:
            for arm, o in (("left", L), ("right", R)):
                if arm in per:
                    per[arm].append("single" if o is not None else "none")
            ep_lab = "single_left" if L is not None else ("single_right" if R is not None else "none")
        if ep and ep[-1]["mode"] == ep_lab:
            ep[-1]["end_frame"] = t
        else:
            ep.append({"mode": ep_lab, "start_frame": t, "end_frame": t})
    for seg in ep:
        if seg["mode"] == "dual_same_object":
            seg["object"] = active["left"][seg["start_frame"]]
    return per, [x for x in ep if x["mode"] != "none"]


def tcp_speed(ee_pos: np.ndarray, dt: float) -> np.ndarray:
    """(T,) central-difference TCP speed (m/s)."""
    p = np.asarray(ee_pos, float)
    v = np.zeros(len(p))
    if len(p) > 2:
        v[1:-1] = np.linalg.norm(p[2:] - p[:-2], axis=1) / (2 * dt)
        v[0], v[-1] = v[1], v[-2]
    return v


def choose_entry(ev: Dict[str, Any], S: int, speed: np.ndarray, dt: float, dist: Optional[np.ndarray] = None,
                 closings: Sequence[Tuple[int, int]] = (), *, v_stop: float = 0.02, slow_frac: float = 0.3,
                 min_lead_s: float = 0.3, max_lead_s: float = 2.5, lead_s: float = 0.75, standoff_m: float = 0.03,
                 near_m: float = 0.15, pos: Optional[np.ndarray] = None, kind: str = "grasp") -> Tuple[int, str]:
    """VLA entry frame before physical event ``ev`` within its skill tile starting at S. Rules, in order:
    1. pause: the last frame of the last stop (speed < v_stop) in [ev.s - max_lead, ev.s - min_lead], after the arm
       moved within the skill and within near_m of the TCP position at the event (motion planners stop at the
       pre-grasp / pre-place pose; a hover over the pick location or a parked hold is not one);
    2. else the earlier of the final slowdown start (speed < slow_frac x the skill's peak speed) and lead_s before
       the event (a slowdown can begin only at the final approach).
    Then, for grasp / contact skills, the entry is moved before the last frame at >= standoff_m from the object
    (detected contact can lag the real one), and contact skills start before a gripper closing (start, end) that is
    still running at the entry (fingers closed in mid-air before pressing a switch). Returns (frame, rule)."""
    lo = max(S, ev["s"] - int(round(max_lead_s / dt)))
    hi = max(lo, ev["s"] - int(round(min_lead_s / dt)))
    # a pause counts only after the arm has moved within the skill (not the initial wait at the tile start)
    moved = np.cumsum(speed[S:hi + 1] >= 2 * v_stop) > 0
    ok = (speed[lo:hi + 1] < v_stop) & moved[lo - S:]
    if pos is not None:
        ok &= np.linalg.norm(np.asarray(pos)[lo:hi + 1] - np.asarray(pos)[ev["s"]], axis=1) <= near_m
    stop = np.flatnonzero(ok)
    fixed = int(min(max(ev["s"] - int(round(lead_s / dt)), lo), hi))
    if len(stop):
        entry, rule = int(lo + stop[-1]), "pause"
    else:
        vref = float(np.max(speed[S:ev["s"] + 1])) if ev["s"] > S else 0.0
        k = ev["s"] - 1
        while k > lo and vref > 0 and speed[k] < slow_frac * vref:
            k -= 1
        if vref > 0 and k < ev["s"] - 1 and min(max(k + 1, lo), hi) < fixed:
            entry, rule = int(min(max(k + 1, lo), hi)), "slowdown"
        else:
            entry, rule = fixed, "fixed_lead"
    if kind != "place" and dist is not None:
        far = np.flatnonzero(np.nan_to_num(np.asarray(dist[S:ev["s"]], float), nan=-1.0) >= standoff_m)
        if len(far) and S + far[-1] < entry:
            entry, rule = int(max(S + far[-1], S)), rule + "+standoff"
    running = [a_ for a_, b_ in closings if a_ < entry <= b_ + 1 and a_ < ev["s"]]
    if kind == "contact" and running:
        entry, rule = int(max(S, min(running) - 2)), rule + "+before_closing"
    return max(S, entry), rule


def contact_frame(ev: Dict[str, Any], kind: str, contact: Optional[np.ndarray] = None) -> int:
    """The frame where the skill's contact happens, from the arm's per-frame contact mask inside the event [s, e]:
    grasp / contact skills: the first contact frame (fingers touch the object); place: the last contact frame (the
    release on the target). Without a contact mask or contact frames in the event: ev.s (grasp) / ev.e (place)."""
    s, e = int(ev["s"]), int(ev["e"])
    on = np.flatnonzero(np.asarray(contact, bool)[s:e + 1]) if contact is not None else np.array([], int)
    if kind == "place":
        return s + int(on[-1]) if len(on) else e
    return s + int(on[0]) if len(on) else s


def contact_radius_entry(ev: Dict[str, Any], S: int, pos: np.ndarray, kind: str, contact: Optional[np.ndarray] = None,
                         radius_m: float = 0.20) -> Tuple[int, str, int]:
    """Simple alternative to choose_entry: the VLA entry is the first frame of the last uninterrupted stretch in which
    the TCP stays within ``radius_m`` of its position at the contact frame (contact_frame). Walking back from the
    contact frame, the entry is where the TCP last entered that sphere; not before the skill tile start S and not
    after the event start (the VLA phase must contain the event). Returns (entry frame, rule, contact frame)."""
    pos = np.asarray(pos, float)
    c = contact_frame(ev, kind, contact)
    # frames S..c inside the sphere around the contact TCP position
    inside = np.linalg.norm(pos[S:c + 1] - pos[c], axis=1) <= radius_m
    # walk back from c while inside: the last frame outside (+1) is the entry
    out = np.flatnonzero(~inside)
    entry = S + (int(out[-1]) + 1 if len(out) else 0)
    rule = f"contact_radius({radius_m:g}m)"
    if entry > ev["s"]:  # still inside the event (e.g. a place whose release is > radius below the lowering start)
        entry, rule = int(ev["s"]), rule + "+event_start"
    return int(entry), rule, int(c)


def _split_still(name: str, a: int, b: int, still: np.ndarray, holding: np.ndarray, min_rest: int, T: int,
                 holds: bool) -> List[Tuple[str, int, int]]:
    """A motion-planner phase [a, b] with every still run of >= min_rest frames split out: hold (object in the
    gripper), rest (empty, until the end of the episode) or wait (empty, before moving on)."""
    out, cur = [], a
    for s_, e_ in _runs(still[a:b + 1]):
        s_, e_ = s_ + a, e_ + a
        if e_ - s_ + 1 < min_rest:
            continue
        if s_ > cur:
            out.append((name, cur, s_ - 1))
        held = holds and holding[s_:e_ + 1].mean() > 0.5
        out.append(("hold" if held else ("rest" if e_ >= T - 1 else "wait"), s_, e_))
        cur = e_ + 1
    if cur <= b:
        out.append((name, cur, b))
    return out


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    m = np.asarray(mask, bool).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return [(int(x), int(y) - 1) for x, y in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def skill_phases(skill: Dict[str, Any], ev: Dict[str, Any], S: int, E: int, still: np.ndarray, holding: np.ndarray,
                 lead: int = 15, min_rest: int = 8, T: Optional[int] = None, entry: Optional[int] = None,
                 end_fold: Optional[int] = None, pos: Optional[np.ndarray] = None, fold_move_m: float = 0.03,
                 release_still_max: Optional[int] = None) -> Tuple[List[Dict[str, Any]], Dict]:
    """Phases of one grounded skill tile [S, E] (frames, inclusive) from its physical event ``ev`` (with
    ``ev['vla_end']``: end of the contact-rich part, e.g. the lift height reached after a grasp).
    The VLA phase starts at ``entry`` (default ``lead`` frames before the physical event: the entry pose, before
    contact). A place's VLA phase also takes the stillness right after the release (fingers opening). Returns
    (phases, flags); flags["ends_at_episode_end"] when the demo stops within ``end_fold`` frames (default min_rest)
    of the end of the contact-rich part and the arm moves less than fold_move_m there: the remainder is folded into
    the VLA phase (no retreat shown). A real retreat, however short, stays a retreat.
    ``release_still_max``: at most this many still frames after a release join the place's VLA phase (None = all of
    them). A demo that stops still after the release (real teleoperation) then ends in a 'rest' phase instead of a
    VLA phase that runs to the end of the episode."""
    T = T if T is not None else len(still)
    k = skill["kind"]
    entry = max(S, ev["s"] - lead) if entry is None else int(min(max(entry, S), ev["s"]))
    vend = min(max(ev.get("vla_end", ev["e"]), entry), E)
    if k == "place":
        stop = E if release_still_max is None else min(E, vend + release_still_max)
        while vend + 1 <= stop and still[vend + 1]:
            vend += 1
    first, vla, after = {"grasp": ("travel", "grasp", "carry"), "place": ("carry", "place", "retreat"),
                         "contact": ("travel", "manipulate", "retreat"), "held": ("carry", "manipulate", "carry")}[k]
    flags = {}
    rest_move = 0.0 if pos is None or vend >= E else float(np.max(np.linalg.norm(
        np.asarray(pos)[vend + 1:E + 1] - np.asarray(pos)[vend], axis=1)))
    if E >= T - 1 and E - vend <= (min_rest if end_fold is None else end_fold) and rest_move < fold_move_m:
        vend = E
        flags["ends_at_episode_end"] = True
    holds = k != "contact"  # a push / press / open has no object in the gripper to hold
    ph = []
    if entry > S:
        ph += _split_still(first, S, entry - 1, still, holding, min_rest, T, holds)
    ph.append((vla, entry, vend))
    if vend < E:
        ph += _split_still(after, vend + 1, E, still, holding, min_rest, T, holds)
    out = [{"phase": n, "executor": EXECUTOR[n], "start_frame": int(a), "end_frame": int(b)} for n, a, b in ph if b >= a]
    for p in out:
        p["holding_start"] = bool(holds and holding[p["start_frame"]])
        p["holding_end"] = bool(holds and holding[p["end_frame"]])
    return out, flags


def arm_timeline(skills: Sequence[Dict[str, Any]], arm: str, still: np.ndarray, T: int, min_rest: int
                 ) -> List[Dict[str, Any]]:
    """Every frame of one arm: the phases of its skills, and outside them 'idle' (still, executor none) or
    'reposition' (moving without any object interaction, motion planner)."""
    lab: List[Optional[Tuple[str, str, str]]] = [None] * T
    for s in skills:
        if s.get("arm") == arm and s.get("phases"):
            for p in s["phases"]:
                for f in range(p["start_frame"], p["end_frame"] + 1):
                    lab[f] = (s["id"], p["phase"], p["executor"])
    for a, b in _runs(np.array([x is None for x in lab])):
        for n, s_, e_ in _split_still("reposition", a, b, still, np.zeros(T, bool), min_rest, T, False):
            n = "idle" if n in ("wait", "rest") else n
            for f in range(s_, e_ + 1):
                lab[f] = (None, n, "none" if n == "idle" else "motion_planner")
    out = []
    for f, x in enumerate(lab):
        if out and (out[-1]["skill"], out[-1]["phase"]) == x[:2]:
            out[-1]["end_frame"] = f
        else:
            out.append({"skill": x[0], "phase": x[1], "executor": x[2], "start_frame": f, "end_frame": f})
    return out


def refine_skills(merged: Sequence[Dict[str, Any]], arms_res: Dict[str, Any], arm_signals: Dict[str, Any],
                  actor_of: Optional[Dict[str, Optional[str]]] = None, entry_lead_s: float = 0.75,
                  still_speed: float = 0.02, min_rest_s: float = 0.4, lift_m: float = 0.04, end_fold_s: float = 0.75,
                  entry: Optional[Dict[str, float]] = None, release_still_max_s: Optional[float] = None,
                  distances: Optional[Dict[str, Dict[str, np.ndarray]]] = None, entry_mode: str = "rules",
                  contact_radius_m: float = 0.20, **cost_kw) -> Dict[str, Any]:
    """Stage 2. ``merged``: Stage 1 skills (merge_arms); ``arms_res``: event_segment.ArmResult per arm;
    ``arm_signals``: event_segment.ArmSignals per arm (TCP pose for phase poses, still detection, gripper events);
    ``distances[arm][object]``: gripper-object distance (m) for the entry standoff; ``entry``: choose_entry options.
    Returns {"skills": [...], "unexplained_events": [...], "events": [...], "arm_timelines": {arm: [...]},
    "bimanual_skills": [...], "coordination_segments": [...]}."""
    from ..geometry.rotations import matrix_to_quat
    T = len(next(iter(arms_res.values())).labels)
    events = [e for arm in ARMS if arm in arms_res for e in physical_events(arms_res[arm])]
    merged = [dict(m) for m in merged]
    match, roles = match_skills(merged, events, T, actor_of=actor_of, **cost_kw)
    # one arm cannot do two skills at once: overlapping matched events on one arm keep the grasp / place match, else
    # the earlier record; the other record loses its event (the DP already forbids this, kept as a guard)
    conflicts = {}
    for i in range(len(match)):
        for k in range(i + 1, len(match)):
            if match[i] is None or match[k] is None:
                continue
            a, b = events[match[i]], events[match[k]]
            if a["arm"] == b["arm"] and a["s"] <= b["e"] and b["s"] <= a["e"]:
                drop = k if (merged[k]["kind"] == "contact" or merged[i]["kind"] != "contact") else i
                conflicts[merged[drop]["id"]] = merged[k if drop == i else i]["id"]
                match[drop] = None
    second = roles.pop("_second_pass", set())
    handovers = roles.pop("_handovers", [])
    for i, kind in roles.items():  # handover: the giver releases (place template), the receiver grasps
        merged[i]["kind"], merged[i]["role"] = kind, "giver" if kind == "place" else "receiver"
    for i in second:
        merged[i]["out_of_plan_order"] = True
    promote_dual(merged, match, events)
    # handovers the plan does not mention: added as dual skills from the physics ('H1', ...)
    used0 = {j for j in match if j is not None}
    k_h = 0
    for jg, jr in handovers:
        if jg in used0 or jr in used0:
            continue
        k_h += 1
        g_ev = events[jg]
        name = next((m["object"] for m, j in zip(merged, match) if j is not None
                     and events[j].get("iid") == g_ev.get("iid")), object_key(g_ev["object"]) or "object")
        before = [m.get("order", 0) for m, j in zip(merged, match) if j is not None and events[j]["s"] <= g_ev["s"]]
        base = {"skill": "handover", "object": name, "target": None, "vla_instruction": f"hand over the {name}",
                "parent": f"H{k_h}", "dual": True, "dual_source": "physical", "claims": {},
                "stage1_arm_source": "physical_handover", "order": (max(before) if before else 0) + 0.5}
        for j, role, kind in ((jg, "giver", "place"), (jr, "receiver", "grasp")):
            arm = events[j]["arm"]
            merged.append({**base, "id": f"H{k_h}.{arm}", "arm": arm, "stage1_arm": arm, "kind": kind, "role": role})
            match.append(j)
    used = {j for j in match if j is not None}
    skills = []
    for s, j in zip(merged, match):
        rec = {k: v for k, v in s.items()}
        if j is None:
            rec.update({"status": "no_physical_event", "arm": s["stage1_arm"]})
            if s["id"] in conflicts:
                rec["overlaps_skill"] = conflicts[s["id"]]
        else:
            ev = events[j]
            rec.update({"status": "grounded" if ev["arm"] == s["stage1_arm"] else
                        ("arm_resolved" if s["stage1_arm"] is None else "arm_corrected"),
                        "arm": ev["arm"], "event": {k: ev[k] for k in ev}, "object_actor": ev["object"],
                        "confidence": round(ev["confidence"], 3)})
            if s.get("dual_source") == "physical" and s.get("stage1_arm_source") == "physical_partner":
                rec["status"] = "physical_partner"
        skills.append(rec)
    # handover timing: the giver's contact-rich part starts when the receiver starts closing on the object (before
    # that it only holds still, waiting); the receiver's ends when the giver has let go
    for s in skills:
        if s.get("role") not in ("giver", "receiver") or "event" not in s:
            continue
        mate = next((x for x in skills if x.get("parent") == s["parent"] and x is not s and "event" in x), None)
        if mate is None:
            continue
        if s["role"] == "giver":
            s["event"]["s"] = int(min(max(s["event"]["s"], mate["event"]["s"]), s["event"]["e"]))
        else:
            s["event"]["handover_end"] = int(max(s["event"]["s"], min(s["event"]["e"], mate["event"]["e"])))
    # tile each arm's grounded skills over its timeline, cutting at physical boundaries
    timelines = {}
    for arm in ARMS:
        if arm not in arms_res:
            continue
        res, sig = arms_res[arm], arm_signals[arm]
        dt = float(np.median(np.diff(sig.t))) if len(sig.t) > 1 else 0.05
        lead, min_rest = max(1, int(round(entry_lead_s / dt))), max(1, int(round(min_rest_s / dt)))
        pos = np.asarray(sig.ee_pos, float)
        speed = tcp_speed(pos, dt)
        still = speed < still_speed
        from .event_segment import gripper_events
        closings = gripper_events(np.asarray(sig.aperture, float), 0.005, 0.05)["closing"]
        holding = np.asarray(res.masks.get("holding", np.zeros(T, bool)), bool)
        mine = sorted([s for s in skills if s["arm"] == arm and "event" in s], key=lambda s: s["event"]["s"])
        for k, s in enumerate(mine):  # end of the contact-rich part
            ev = s["event"]
            ev["vla_end"] = ev["e"]
            if "handover_end" in ev:  # receiver: done once the giver has let go
                ev["vla_end"] = ev["handover_end"]
            elif s["kind"] == "grasp":  # until the gripper has risen lift_m above its grasp height
                limit = mine[k + 1]["event"]["s"] - 1 if k + 1 < len(mine) else T - 1
                z0 = float(np.min(pos[ev["s"]:ev["e"] + 1, 2]))
                up = np.flatnonzero(pos[ev["e"]:limit + 1, 2] >= z0 + lift_m)
                if len(up):
                    ev["vla_end"] = int(ev["e"] + up[0])
        bounds = [0]
        for x, y in zip(mine, mine[1:]):
            ex, ey = x["event"], y["event"]
            if x["kind"] == "grasp" and y["kind"] == "place" and ex["object"] == ey["object"]:
                b = ex["vla_end"] + 1  # carry starts once the object is lifted
            else:
                b = ex["vla_end"] + 1  # after the retreat that follows x, keeping y's entry lead free
                while b < ey["s"] and res.labels[b] in ("retreat", "unknown"):
                    b += 1
                b = min(b, max(ex["vla_end"] + 1, ey["s"] - int(round((entry or {}).get("max_lead_s", 2.5) / dt))))
            bounds.append(int(np.clip(b, ex["vla_end"] + 1, max(ex["vla_end"] + 1, ey["s"]))))
        bounds.append(T)
        for k, s in enumerate(mine):
            S_, E_ = bounds[k], bounds[k + 1] - 1
            s["start_frame"], s["end_frame"] = int(S_), int(E_)
            s["start_time_s"], s["end_time_s"] = float(sig.t[S_]), float(sig.t[E_])
            d = (distances or {}).get(arm, {}).get(s["event"]["object"])
            if entry_mode == "contact_radius":
                # simple rule: entry = where the TCP last entered the sphere around its contact-frame position
                ent, rule, c_f = contact_radius_entry(s["event"], S_, pos, s["kind"], res.masks.get("contact"),
                                                      contact_radius_m)
                s["contact_frame"] = c_f
            elif entry_mode == "rules":
                ent, rule = choose_entry(s["event"], S_, speed, dt, d, closings, kind=s["kind"], pos=pos,
                                         **{"lead_s": entry_lead_s, **(entry or {})})
            else:
                raise ValueError(f"entry_mode {entry_mode!r}: expected 'rules' or 'contact_radius'")
            s["phases"], flags = skill_phases(s, s["event"], S_, E_, still, holding, lead, min_rest, T, ent,
                                              max(1, int(round(end_fold_s / dt))), pos,
                                              release_still_max=None if release_still_max_s is None
                                              else int(round(release_still_max_s / dt)))
            s.update(flags)
            s["entry_rule"] = rule
            vla_ph = [p for p in s["phases"] if p["executor"] == "vla"]
            if s["kind"] == "place" and flags.get("ends_at_episode_end") and vla_ph and vla_ph[-1]["holding_end"]:
                s["incomplete"] = "object still held when the demo ends (no release)"
            for p in s["phases"]:
                for key, f in (("start", p["start_frame"]), ("end", p["end_frame"])):
                    q = matrix_to_quat(np.asarray(sig.ee_rot[f]), "wxyz") if sig.ee_rot is not None else None
                    p[f"{key}_time_s"] = float(sig.t[f])
                    p[f"{key}_tcp"] = {"pos": [round(float(v), 4) for v in sig.ee_pos[f]],
                                       "quat_wxyz": None if q is None else [round(float(v), 4) for v in q]}
            vla = [p for p in s["phases"] if p["executor"] == "vla"]
            if vla:
                s["entry"] = {"frame": vla[0]["start_frame"], "time_s": vla[0]["start_time_s"], "tcp": vla[0]["start_tcp"]}
        for a_, b_ in zip(mine, mine[1:]):  # plan order vs physical order on one arm
            if a_.get("order", 0) > b_.get("order", 0):
                b_.setdefault("order_inversion_with", a_["id"])
        timelines[arm] = arm_timeline(skills, arm, still, T, min_rest)
    # bimanual coordination of every phase and timeline segment, from the physical contact / holding state
    coord, modes = coordination(arms_res, T)
    for s in skills:
        for p in s.get("phases", []):
            labs = coord[s["arm"]][p["start_frame"]:p["end_frame"] + 1]
            act = [x for x in labs if x != "none"]
            p["coordination"] = max(set(act), key=act.count) if act else "single"
            p["dual_fraction"] = round(sum(x.startswith("dual") for x in labs) / max(1, len(labs)), 3)
        vla = [p for p in s.get("phases", []) if p["executor"] == "vla"]
        if vla:
            s["coordination"] = vla[0]["coordination"]
    for arm, tl in timelines.items():
        for seg in tl:
            labs = coord[arm][seg["start_frame"]:seg["end_frame"] + 1]
            act = [x for x in labs if x != "none"]
            seg["coordination"] = max(set(act), key=act.count) if act else ("none" if seg["phase"] == "idle" else "single")
    bimanual = []
    for pid in sorted({s["parent"] for s in skills if s.get("dual")}, key=lambda x: (x[0], int(x[1:]))):
        mem = [s for s in skills if s.get("parent") == pid]
        g = [m for m in mem if m.get("phases")]
        bimanual.append({"id": pid, "skill": mem[0]["skill"], "object": mem[0]["object"],
                         "source": mem[0].get("dual_source"), "members": [m["id"] for m in mem],
                         "grounded_arms": [m["arm"] for m in g],
                         "roles": {m["arm"]: m["role"] for m in mem if m.get("role")},
                         "entry_by_arm": {m["arm"]: m.get("entry") for m in g},
                         "start_frame": min(m["start_frame"] for m in g) if g else None,
                         "end_frame": max(m["end_frame"] for m in g) if g else None,
                         "coordination": sorted({m.get("coordination") for m in g if m.get("coordination")})})
    unexplained = [{k: e[k] for k in ("kind", "arm", "object", "s", "e", "confidence")}
                   for j, e in enumerate(events) if j not in used and e["kind"] == "contact"
                   and not any(events[u]["arm"] == e["arm"] and events[u]["s"] <= e["e"] and e["s"] <= events[u]["e"]
                               for u in used)]
    return {"skills": skills, "unexplained_events": unexplained, "events": events, "arm_timelines": timelines,
            "bimanual_skills": bimanual, "coordination_segments": modes}

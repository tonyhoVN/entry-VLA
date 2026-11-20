"""Skill-library decomposition (Stages 0-2) on mocked model answers and the synthetic pick-and-place of
tests/test_event_segment.py (no simulator, no model server)."""

import json
import os
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")
from entry_vla.perception import event_segment as es  # noqa: E402
from entry_vla.perception import skill_decompose as sd  # noqa: E402
from entry_vla.perception.video_segment import CallableBackend  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_event_segment import pick_place  # noqa: E402


def test_plan_validation_inserts_missing_pick_and_inherits_arm():
    obj = {"skills": [{"skill": "pick up", "arm": "left", "object": "mug"},
                      {"skill": "hang", "arm": "any", "object": "mug", "target": "rack"},
                      {"skill": "place", "arm": "right", "object": "cup"}]}
    skills, errs, warns = sd.validate_plan(obj)
    assert not errs
    assert [(s["id"], s["skill"], s["arm"]) for s in skills] == [
        ("S1", "pick_up", "left"), ("S2", "hang", "left"), ("S3", "pick_up", "right"), ("S4", "place", "right")]
    assert skills[2]["inserted"] and warns
    assert sd.validate_plan({"skills": [{"skill": "teleport", "object": "x"}]})[1]


def test_plan_skills_retries_until_valid():
    answers = iter(["not json", json.dumps({"skills": [{"skill": "press", "object": "button"}]})])
    be = CallableBackend(lambda turns: next(answers))
    plan = sd.plan_skills("press the button", be, retries=1)
    assert plan["skills"][0]["skill"] == "press" and plan["skills"][0]["arm"] == "any"
    assert len(plan["metadata"]["attempts"]) == 2 and plan["metadata"]["attempts"][0]["errors"]


def test_tile_is_ordered_contiguous_and_covering():
    iv = [(5, 40), (None, None), (30, 90)]  # overlap 30-40 and a skill without times
    t = sd.tile(iv, 0, 100)
    assert t[0][0] == 0 and t[-1][1] == 100
    assert all(a[1] == b[0] for a, b in zip(t, t[1:]))
    assert all(b - a >= 1 for a, b in t)
    t2 = sd.tile([(50, 60), (10, 20)], 0, 100)  # inverted answer: still ordered
    assert t2[0][1] <= t2[1][0] or t2[0][1] == t2[1][0]


def test_arm_answer_validation_and_merge():
    skills = sd.validate_plan({"skills": [{"skill": "pick_up", "object": "mug"}, {"skill": "place", "object": "mug"}]})[0]
    ans, errs = sd.validate_arm_answer({"skills": [{"id": "S1", "performed": True, "start_time": 0.5, "end_time": 4.0},
                                                   {"id": "S2", "performed": True, "start_time": 4.0, "end_time": 99}]},
                                       skills, 10.0)
    assert errs and "S2.end_time" in errs[0]
    ans, errs = sd.validate_arm_answer({"skills": [{"id": "S1", "performed": True, "start_time": 0.5,
                                                    "end_time": 4.0}]}, skills, 10.0)
    assert not errs and ans["S2"]["performed"] is False and ans["S2"]["missing_from_answer"]
    assert sd.validate_arm_answer({"skills": []}, skills, 10.0)[1] == ["no plan skill answered"]
    per = {"left": {"skills": {"S1": {"performed": True, "start_frame": 5, "end_frame": 40, "start_time": .5,
                                      "end_time": 4, "evidence": ""},
                               "S2": {"performed": True, "start_frame": 40, "end_frame": 110, "start_time": 4,
                                      "end_time": 11, "evidence": ""}}},
           "right": {"skills": {"S1": {"performed": False}, "S2": {"performed": True, "start_frame": 50, "end_frame": 90,
                                                                  "start_time": 5, "end_time": 9, "evidence": ""}}}}
    m = sd.merge_arms(skills, per, 120)
    assert m[0]["stage1_arm"] == "left" and m[0]["stage1_arm_source"] == "only_claimant"
    assert m[1]["stage1_arm"] is None and m[1]["stage1_arm_source"] == "both_claim"
    assert m[0]["stage1_start_frame"] == 0 and m[0]["stage1_end_frame"] == 119  # only S1 tiled on the left


def _results():
    arm_l, obj = pick_place()
    arm_r = es.ArmSignals("right", arm_l.t, np.tile([0.5, -0.4, 0.3], (len(arm_l.t), 1)), np.ones(len(arm_l.t)),
                          "measured", 0.0, np.full(len(arm_l.t), 0.3), np.zeros(len(arm_l.t)), "sim_contact",
                          arm_l.ee_rot)
    res = {"left": es.label_arm(arm_l, obj), "right": es.label_arm(arm_r, obj)}
    return res, {"left": arm_l, "right": arm_r}


def test_physical_events_of_pick_place():
    res, _ = _results()
    ev = sd.physical_events(res["left"])
    kinds = {e["kind"]: e for e in ev}
    assert set(kinds) == {"contact", "grasp", "held", "place"} and not sd.physical_events(res["right"])
    assert kinds["grasp"]["e"] < kinds["held"]["s"] <= kinds["held"]["e"] < kinds["place"]["s"]  # carrying in between
    assert kinds["grasp"]["s"] == 30 and kinds["grasp"]["e"] < kinds["place"]["s"] <= kinds["place"]["e"]


def test_refine_grounds_skills_on_the_right_arm_and_phases_cover_the_video():
    res, sig = _results()
    skills = sd.validate_plan({"skills": [{"skill": "pick_up", "object": "mug"}, {"skill": "place", "object": "mug"}]})[0]
    # Stage 1 credited both skills to the idle right arm (the failure the tints / Stage 2 must catch)
    per = {"right": {"skills": {"S1": {"performed": True, "start_frame": 0, "end_frame": 45, "start_time": 0,
                                       "end_time": 4.5, "evidence": ""},
                                "S2": {"performed": True, "start_frame": 46, "end_frame": 119, "start_time": 4.6,
                                       "end_time": 11.9, "evidence": ""}}},
           "left": {"skills": {"S1": {"performed": False}, "S2": {"performed": False}}}}
    merged = sd.merge_arms(skills, per, 120)
    out = sd.refine_skills(merged, res, sig)
    s1, s2 = out["skills"]
    assert s1["arm"] == s2["arm"] == "left" and s1["status"] == s2["status"] == "arm_corrected"
    assert s1["start_frame"] == 0 and s2["end_frame"] == 119 and s1["end_frame"] + 1 == s2["start_frame"]
    assert [p["phase"] for p in s1["phases"]] == ["wait", "travel", "grasp"]
    assert [p["phase"] for p in s2["phases"]] == ["carry", "place", "retreat"]
    ex = {p["phase"]: p["executor"] for s in (s1, s2) for p in s["phases"]}
    assert ex["travel"] == ex["carry"] == ex["retreat"] == "motion_planner" and ex["grasp"] == ex["place"] == "vla"
    frames = [f for s in (s1, s2) for p in s["phases"] for f in range(p["start_frame"], p["end_frame"] + 1)]
    assert frames == list(range(120))  # phases tile the arm's timeline without gaps or overlaps
    assert s1["entry"]["frame"] == 22 and len(s1["entry"]["tcp"]["quat_wxyz"]) == 4  # 0.75 s before contact (30)
    assert s1["phases"][-1]["end_frame"] == 43  # grasp lasts until the gripper rose 4 cm (lift starts at 40)
    assert out["arm_timelines"]["right"] == [{"skill": None, "phase": "idle", "executor": "none", "start_frame": 0,
                                              "end_frame": 119, "coordination": "none"}]
    assert {p["coordination"] for s in (s1, s2) for p in s["phases"] if p["executor"] == "vla"} == {"single"}


def test_unmatched_skill_is_kept_without_phases():
    res, sig = _results()
    skills = sd.validate_plan({"skills": [{"skill": "press", "object": "button"}]})[0]
    merged = sd.merge_arms(skills, {"left": {"skills": {"S1": {"performed": True, "start_frame": 10, "end_frame": 50,
                                                               "start_time": 1, "end_time": 5, "evidence": ""}}}}, 120)
    out = sd.refine_skills(merged, res, sig)
    # the only contact event is a grasp-lift-release interaction: a press may match it (kind contact) but a
    # pick_up-only plan would not; here the press is grounded on the left arm's interaction
    assert out["skills"][0]["status"] in ("grounded", "no_physical_event")
    out2 = sd.refine_skills(sd.merge_arms(sd.validate_plan({"skills": [{"skill": "push", "object": "box"}]})[0],
                                          {"left": {"skills": {"S1": {"performed": False}}}}, 120),
                            {"right": res["right"], "left": res["right"]}, {"right": sig["right"], "left": sig["right"]})
    assert out2["skills"][0]["status"] == "no_physical_event" and "phases" not in out2["skills"][0]


def test_claim_overrides_wrong_instructed_arm():
    skills = sd.validate_plan({"skills": [{"skill": "pick_up", "arm": "left", "object": "mug"}]})[0]
    per = {"right": {"skills": {"S1": {"performed": True, "start_frame": 0, "end_frame": 40, "start_time": 0,
                                       "end_time": 4, "evidence": ""}}},
           "left": {"skills": {"S1": {"performed": False}}}}
    m = sd.merge_arms(skills, per, 120)
    assert m[0]["stage1_arm"] == "right" and m[0]["stage1_arm_source"] == "claim_over_instruction"


def test_overlapping_matches_on_one_arm_keep_the_grasp():
    res, sig = _results()
    skills = sd.validate_plan({"skills": [{"skill": "pick_up", "object": "mug"}, {"skill": "rotate", "object": "mug"},
                                          {"skill": "place", "object": "mug"}]})[0]
    per = {"left": {"skills": {k: {"performed": True, "start_frame": a, "end_frame": b, "start_time": a / 10,
                                   "end_time": b / 10, "evidence": ""}
                               for k, a, b in (("S1", 0, 45), ("S2", 30, 60), ("S3", 46, 119))}}}
    out = sd.refine_skills(sd.merge_arms(skills, per, 120), res, sig)
    st = {s["id"]: s["status"] for s in out["skills"]}
    assert st["S1"] != "no_physical_event" and st["S3"] != "no_physical_event"
    # a rotate after the pick_up is done with the object in the gripper (kind held); the mug never rotates here, so
    # it stays ungrounded
    assert st["S2"] == "no_physical_event" and out["skills"][1]["kind"] == "held"
    assert all(any(p["executor"] == "vla" for p in s["phases"]) for s in out["skills"] if s.get("phases"))


def test_pick_place_units_follow_interactions_despite_swapped_claims():
    from dataclasses import replace
    T2 = 260
    arm_l, obj_l = pick_place(T=T2, start=0)
    arm_r, obj_r = pick_place(T=T2, start=130, y=0.3)
    arm_r = replace(arm_r, arm="right")
    res = {"left": es.label_arm(arm_l, obj_l), "right": es.label_arm(arm_r, obj_r)}
    plan = sd.validate_plan({"skills": [{"skill": "pick_up", "arm": "left", "object": "mug"},
                                        {"skill": "rotate", "arm": "left", "object": "mug"},
                                        {"skill": "place", "arm": "left", "object": "mug", "target": "table"},
                                        {"skill": "pick_up", "arm": "left", "object": "mug"},
                                        {"skill": "hang", "arm": "left", "object": "mug", "target": "rack"}]})[0]
    c = lambda a, b: {"performed": True, "start_frame": a, "end_frame": b, "start_time": a / 10, "end_time": b / 10,
                      "evidence": ""}  # noqa: E731
    # like Qwen on hanging_mug: the left arm claims the hang, the right arm claims the first place
    per = {"left": {"skills": {"S1": c(0, 60), "S2": {"performed": False}, "S3": {"performed": False},
                               "S4": {"performed": False}, "S5": c(60, 210)}},
           "right": {"skills": {"S1": {"performed": False}, "S2": {"performed": False}, "S3": c(180, 259),
                                "S4": {"performed": False}, "S5": {"performed": False}}}}
    out = sd.refine_skills(sd.merge_arms(plan, per, T2), res, {"left": arm_l, "right": arm_r})
    arm = {s["id"]: s["arm"] for s in out["skills"] if s["status"] != "no_physical_event"}
    assert arm == {"S1": "left", "S3": "left", "S4": "right", "S5": "right"}, arm
    left = [s for s in out["skills"] if s.get("arm") == "left" and s.get("phases")]
    assert [s["id"] for s in sorted(left, key=lambda s: s["start_frame"])] == ["S1", "S3"]


def test_still_runs_inside_motion_phases_and_episode_end():
    still = np.zeros(100, bool)
    still[20:40] = True
    still[90:] = True
    holding = np.zeros(100, bool)
    holding[30:] = True
    out = sd._split_still("carry", 10, 99, still, holding, 8, 100, True)
    assert out == [("carry", 10, 19), ("wait", 20, 39), ("carry", 40, 89), ("hold", 90, 99)]
    skill = {"kind": "contact"}
    ph, flags = sd.skill_phases(skill, {"s": 50, "e": 95}, 0, 99, np.zeros(100, bool), holding, lead=10, min_rest=8)
    assert flags == {"ends_at_episode_end": True} and [p["phase"] for p in ph] == ["travel", "manipulate"]
    assert ph[1]["start_frame"] == 40 and ph[1]["end_frame"] == 99
    assert not any(p["holding_start"] or p["holding_end"] for p in ph)
    tl = sd.arm_timeline([], "left", np.r_[np.ones(20, bool), np.zeros(30, bool), np.ones(50, bool)], 100, 8)
    assert [(x["phase"], x["start_frame"], x["end_frame"]) for x in tl] == [("idle", 0, 19), ("reposition", 20, 49),
                                                                           ("idle", 50, 99)]


def test_choose_entry_rules():
    dt = 0.06
    # travel 0-20, stop at the pre-grasp pose 21-24, descend 25-33, contact at 34 (RoboTwin blocks profile)
    v = np.r_[np.full(21, 0.3), np.zeros(4), np.full(9, 0.2), np.zeros(10)]
    ev = {"s": 34, "e": 40}
    assert sd.choose_entry(ev, 0, v, dt) == (24, "pause")
    # no pause: final slowdown start; no slowdown either: fixed lead
    v2 = np.r_[np.full(25, 0.4), np.full(9, 0.05), np.zeros(10)]
    assert sd.choose_entry(ev, 0, v2, dt) == (22, "fixed_lead")  # the slowdown (25) is later than the lead
    v3 = np.r_[np.full(15, 0.4), np.full(19, 0.05), np.zeros(10)]
    assert sd.choose_entry(ev, 0, v3, dt) == (15, "slowdown")  # an earlier slowdown wins
    assert sd.choose_entry(ev, 0, np.full(44, 0.3), dt)[1] == "fixed_lead"
    # detected contact lags: entry moved before the last frame >= 3 cm from the object
    dist = np.r_[np.linspace(0.3, 0.031, 20), np.full(24, 0.0)]
    e, rule = sd.choose_entry(ev, 0, v, dt, dist)
    assert e == 19 and rule == "pause+standoff"
    # contact skill: fingers closed in mid-air before the press -> entry before the closing
    e, rule = sd.choose_entry(ev, 0, v, dt, None, closings=[(28, 31)], kind="contact")
    assert e == 24 and rule == "pause"  # closing after the entry: already inside the VLA phase
    e, rule = sd.choose_entry(ev, 0, v, dt, None, closings=[(22, 26)], kind="contact")
    assert e == 20 and rule.endswith("before_closing")


def test_entry_pause_must_be_near_the_event_and_fallback_takes_the_earlier():
    dt = 0.05
    pos = np.zeros((60, 3))
    pos[:, 0] = np.r_[np.linspace(0, 0.5, 30), np.full(30, 0.5)]  # far pause at frames 10-13, then arrival
    v = np.r_[np.full(10, 0.3), np.zeros(4), np.full(30, 0.3), np.zeros(16)]
    ev = {"s": 44, "e": 50}
    pos[10:14, 0] = 0.1  # the pause happens 0.4 m away from the event position
    e, rule = sd.choose_entry(ev, 0, v, dt, pos=pos)
    assert rule == "fixed_lead" and e == 44 - 15
    # slowdown that starts later than the fixed lead -> the fixed lead (earlier) wins
    v2 = np.r_[np.full(40, 0.3), np.full(4, 0.02), np.zeros(16)]
    assert sd.choose_entry(ev, 0, v2, dt)[1] == "fixed_lead"


def test_real_short_retreat_is_not_folded():
    still = np.zeros(100, bool)
    pos = np.zeros((100, 3))
    pos[96:, 2] = np.linspace(0.01, 0.06, 4)  # the arm lifts 6 cm after the event
    ph, flags = sd.skill_phases({"kind": "contact"}, {"s": 60, "e": 95}, 0, 99, still, np.zeros(100, bool),
                                lead=10, min_rest=8, entry=50, end_fold=8, pos=pos)
    assert "ends_at_episode_end" not in flags and ph[-1]["phase"] == "retreat"


def _two_arm(T2, start_l, start_r, y_r=-0.15):
    from dataclasses import replace
    arm_l, obj_l = pick_place(T=T2, start=start_l, y=0.15)
    arm_r, obj_r = pick_place(T=T2, start=start_r, y=y_r)
    arm_r = replace(arm_r, arm="right")
    res = {"left": es.label_arm(arm_l, obj_l), "right": es.label_arm(arm_r, obj_r)}  # same object name: "mug"
    return res, {"left": arm_l, "right": arm_r}


def _claim(a, b):
    return {"performed": True, "start_frame": a, "end_frame": b, "start_time": a / 10, "end_time": b / 10,
            "evidence": ""}


def test_dual_skill_from_plan_grounds_both_arms_and_marks_coordination():
    res, sig = _two_arm(120, 0, 0)
    plan = sd.validate_plan({"skills": [{"skill": "pick_up", "arm": "both", "object": "mug"},
                                        {"skill": "place", "arm": "both", "object": "mug"}]})[0]
    assert [s["arm"] for s in plan] == ["both", "both"]
    per = {arm: {"skills": {"S1": _claim(0, 45), "S2": _claim(46, 119)}} for arm in ("left", "right")}
    merged = sd.merge_arms(plan, per, 120)
    assert [m["id"] for m in merged] == ["S1.left", "S1.right", "S2.left", "S2.right"]
    assert sd.skill_units(merged) == [("dual_pickplace", [0, 1, 2, 3])]
    out = sd.refine_skills(merged, res, sig)
    assert {s["id"]: s["arm"] for s in out["skills"] if s.get("phases")} == {
        "S1.left": "left", "S1.right": "right", "S2.left": "left", "S2.right": "right"}
    assert all(s["coordination"] == "dual_same_object" for s in out["skills"])
    b = {x["id"]: x for x in out["bimanual_skills"]}
    assert set(b) == {"S1", "S2"} and b["S1"]["grounded_arms"] == ["left", "right"]
    assert set(b["S1"]["entry_by_arm"]) == {"left", "right"} and b["S1"]["source"] == "plan"
    assert any(m["mode"] == "dual_same_object" for m in out["coordination_segments"])


def test_single_arm_plan_is_promoted_to_dual_by_physics():
    res, sig = _two_arm(120, 0, 0)
    plan = sd.validate_plan({"skills": [{"skill": "pick_up", "arm": "any", "object": "mug"},
                                        {"skill": "place", "arm": "any", "object": "mug"}]})[0]
    per = {"left": {"skills": {"S1": _claim(0, 45), "S2": _claim(46, 119)}},
           "right": {"skills": {"S1": {"performed": False}, "S2": {"performed": False}}}}
    out = sd.refine_skills(sd.merge_arms(plan, per, 120), res, sig)
    ids = {s["id"]: s for s in out["skills"]}
    assert set(ids) == {"S1.left", "S2.left", "S1.right", "S2.right"}
    assert ids["S1.right"]["status"] == "physical_partner" and ids["S1.right"]["dual_source"] == "physical"
    assert [x["source"] for x in out["bimanual_skills"]] == ["physical", "physical"]


def test_handover_left_to_right():
    # left picks at 30 and releases at 95-99; right grasps at 80 (pick_place shifted by 50) and places at 145-149
    res, sig = _two_arm(170, 0, 50, y_r=0.15)
    plan = sd.validate_plan({"skills": [{"skill": "pick_up", "object": "mug"}, {"skill": "handover", "object": "mug"},
                                        {"skill": "place", "object": "mug"}]})[0]
    assert [s["arm"] for s in plan] == ["any", "both", "any"]
    per = {"left": {"skills": {"S1": _claim(0, 45), "S2": _claim(46, 100), "S3": {"performed": False}}},
           "right": {"skills": {"S1": {"performed": False}, "S2": _claim(60, 95), "S3": _claim(96, 169)}}}
    merged = sd.merge_arms(plan, per, 170)
    assert [u[0] for u in sd.skill_units(merged)] == ["single", "handover", "single"]
    out = sd.refine_skills(merged, res, sig)
    ids = {s["id"]: s for s in out["skills"]}
    assert ids["S1"]["arm"] == "left" and ids["S3"]["arm"] == "right"
    assert ids["S2.left"]["role"] == "giver" and ids["S2.right"]["role"] == "receiver"
    assert ids["S2.left"]["kind"] == "place" and ids["S2.right"]["kind"] == "grasp"
    assert out["bimanual_skills"][0]["roles"] == {"left": "giver", "right": "receiver"}
    assert ids["S2.left"]["coordination"] == "dual_same_object"


def test_object_key_merges_articulation_links():
    assert sd.object_key("060_kitchenpot/link_0") == sd.object_key("060_kitchenpot/link_1") == "060_kitchenpot"
    assert sd.object_key("block1") == "block1" and sd.object_key(None) is None


def test_tool_use_after_pick_up_grounds_on_the_held_stretch():
    res, sig = _results()
    plan = sd.validate_plan({"skills": [{"skill": "pick_up", "object": "mug"}, {"skill": "press", "object": "mug"},
                                        {"skill": "place", "object": "mug"}]})[0]
    assert [s["kind"] for s in plan] == ["grasp", "held", "place"]
    per = {"left": {"skills": {"S1": _claim(0, 40), "S2": _claim(41, 80), "S3": _claim(81, 119)}}}
    out = sd.refine_skills(sd.merge_arms(plan, per, 120), res, sig)
    s1, s2, s3 = out["skills"]
    assert all(s["status"] == "grounded" for s in (s1, s2, s3))
    assert s1["end_frame"] < s2["start_frame"] <= s2["end_frame"] < s3["start_frame"]
    assert [p["executor"] for p in s2["phases"] if p["phase"] == "manipulate"] == ["vla"]
    assert all(p["holding_start"] for p in s2["phases"])


def test_tool_named_after_with_makes_a_held_skill():
    plan = sd.validate_plan({"skills": [
        {"skill": "pick_up", "object": "hammer with claw-shaped end"},
        {"skill": "press", "object": "block", "vla_instruction": "beat the block with the hammer"},
        {"skill": "press", "object": "button", "vla_instruction": "press the button with the left arm"}]})[0]
    assert [s["kind"] for s in plan] == ["grasp", "held", "contact"]
    assert plan[1]["object"] == "hammer with claw-shaped end" and plan[1]["target"] == "block"
    assert plan[2]["object"] == "button"
    assert [s["kind"] for s in sd.assign_kinds(plan)] == ["grasp", "held", "contact"]  # re-run: unchanged


def test_strike_inside_the_place_stretch_is_an_extended_held_event():
    from types import SimpleNamespace
    seg = lambda c, s, e: {"phase": "manipulation", "label": c, "candidate": c, "object": "hammer",  # noqa: E731
                           "start_frame": s, "end_frame": e, "confidence": 0.9}
    tgt = np.zeros(120, bool)
    tgt[112:118] = True  # the hammer touches the block only at the end, while the fingers already open
    res = SimpleNamespace(arm="left", segments=[seg("grasp", 40, 60), seg("lift", 61, 70), seg("place", 71, 105),
                                                seg("release", 106, 119)],
                          object_masks={"hammer": {"object_on_target": tgt}})
    held = [e for e in sd.physical_events(res) if e["kind"] == "held"]
    assert len(held) == 1 and (held[0]["s"], held[0]["e"]) == (112, 117)
    assert held[0]["extended"] and held[0]["target_contact"]
    # a tool-use press may take it, a rotate may not
    events = sd.physical_events(res)
    for skill, ok in (("press", True), ("rotate", False)):
        plan = sd.validate_plan({"skills": [{"skill": "pick_up", "object": "hammer"},
                                            {"skill": skill, "object": "hammer"}]})[0]
        per = {"left": {"skills": {"S1": _claim(0, 70), "S2": _claim(71, 119)}}}
        match, _ = sd.match_skills(sd.merge_arms(plan, per, 120), events, 120)
        assert (match[1] is not None and events[match[1]]["kind"] == "held") == ok, (skill, match)


def test_place_target_term_prefers_the_right_surface():
    kw = dict(num_frames=100, arm_cost=60, instructed_arm_cost=60, unclaimed_cost=30, object_cost=200, short_cost=30,
              want=None)
    rack = {"kind": "place", "arm": "left", "object": "mug", "s": 10, "e": 20, "ends_on": "target"}
    table = {**rack, "ends_on": "support"}
    put_down = {"kind": "place", "arm": "any", "target": "table", "claims": {}}
    hang = {**put_down, "target": "smooth rack"}
    assert sd._cost(put_down, table, **kw) + 60 == sd._cost(put_down, rack, **kw)
    assert sd._cost(hang, rack, **kw) + 60 == sd._cost(hang, table, **kw)
    assert sd._cost(hang, {**rack, "ends_on": None}, **kw) == sd._cost(hang, rack, **kw)  # no signal: no term


def test_steps_done_in_another_order_than_planned_are_still_grounded():
    from dataclasses import replace
    T2 = 260
    arm1, obj1 = pick_place(T=T2, start=0)
    arm2, obj2 = pick_place(T=T2, start=130, x0=0.5)
    obj1, obj2 = replace(obj1, name="red"), replace(obj2, name="blue")
    arm = replace(arm1, ee_pos=np.where(np.arange(T2)[:, None] < 125, arm1.ee_pos, arm2.ee_pos),
                  aperture=np.minimum(arm1.aperture, arm2.aperture), distance=None, contact=None)
    per_obj = {"red": (obj1, arm1.distance, arm1.contact), "blue": (obj2, arm2.distance, arm2.contact)}
    res = {"left": es.label_arm_multi(arm, per_obj)}
    # the instruction says blue first, the demo does red first; Stage 1 follows the instruction
    plan = sd.validate_plan({"skills": [{"skill": "pick_up", "object": "blue"}, {"skill": "place", "object": "blue"},
                                        {"skill": "pick_up", "object": "red"}, {"skill": "place", "object": "red"}]})[0]
    per = {"left": {"skills": {"S1": _claim(0, 60), "S2": _claim(61, 125), "S3": _claim(126, 190),
                               "S4": _claim(191, 259)}}}
    out = sd.refine_skills(sd.merge_arms(plan, per, T2), res, {"left": arm},
                           actor_of={"S1": "blue", "S2": "blue", "S3": "red", "S4": "red"})
    got = {s["id"]: (s["status"], s.get("object_actor")) for s in out["skills"]}
    assert all(st != "no_physical_event" for st, _ in got.values()), got
    assert got["S1"][1] == got["S2"][1] == "blue" and got["S3"][1] == got["S4"][1] == "red"
    assert any(s.get("out_of_plan_order") or s.get("order_inversion_with") for s in out["skills"])


def test_unplanned_handover_is_detected_and_timed():
    res, sig = _two_arm(170, 0, 50, y_r=0.15)  # left picks, hands the mug to the right (grasp 80), right places it
    plan = sd.validate_plan({"skills": [{"skill": "pick_up", "object": "mug"}, {"skill": "place", "object": "mug"}]})[0]
    per = {"left": {"skills": {"S1": _claim(0, 45), "S2": _claim(46, 120)}},
           "right": {"skills": {"S1": {"performed": False}, "S2": {"performed": False}}}}
    out = sd.refine_skills(sd.merge_arms(plan, per, 170), res, sig)
    ids = {s["id"]: s for s in out["skills"]}
    assert ids["S1"]["arm"] == "left" and ids["S2"]["arm"] == "right"  # the place is the receiver's, not the giver's
    assert ids["H1.left"]["role"] == "giver" and ids["H1.right"]["role"] == "receiver"
    assert out["bimanual_skills"][0]["id"] == "H1" and out["bimanual_skills"][0]["source"] == "physical"
    giver_vla = next(p for p in ids["H1.left"]["phases"] if p["executor"] == "vla")
    recv_vla = next(p for p in ids["H1.right"]["phases"] if p["executor"] == "vla")
    assert giver_vla["start_frame"] >= 80 - 15  # waits (hold) until the receiver arrives, then hands over
    assert recv_vla["end_frame"] <= ids["H1.left"]["event"]["e"] + 1  # receiver's VLA ends at the release
    assert ids["H1.right"]["coordination"] == "dual_same_object"


def test_one_arm_robot_runs_stage2_with_a_single_arm():
    from dataclasses import replace
    res, sig = _results()
    arm = replace(sig["left"], arm="right")  # LIBERO: the only arm is recorded as 'right'
    _, obj = pick_place()
    res1 = {"right": es.label_arm(arm, obj)}
    plan = sd.validate_plan({"skills": [{"skill": "pick_up", "arm": "right", "object": "mug"},
                                        {"skill": "place", "arm": "right", "object": "mug"}]})[0]
    per = {"right": {"skills": {"S1": _claim(0, 50), "S2": _claim(51, 119)}}}
    out = sd.refine_skills(sd.merge_arms(plan, per, 120), res1, {"right": arm})
    assert [(s["arm"], s["status"]) for s in out["skills"]] == [("right", "grounded"), ("right", "grounded")]
    assert set(out["arm_timelines"]) == {"right"}
    assert all(p["coordination"] in ("single", "none") for s in out["skills"] for p in s["phases"])


def test_release_still_cap_ends_a_still_demo_in_rest():
    # place event 40..60, arm still from frame 61 to the end (teleop demo that stops after the release)
    still = np.zeros(100, bool)
    still[61:] = True
    holding = np.zeros(100, bool)
    holding[:61] = True
    ev = {"s": 40, "e": 60}
    ph, _ = sd.skill_phases({"kind": "place"}, ev, 0, 99, still, holding, lead=10, min_rest=8)
    assert ph[-1]["phase"] == "place" and ph[-1]["end_frame"] == 99          # default: stillness absorbed
    ph, _ = sd.skill_phases({"kind": "place"}, ev, 0, 99, still, holding, lead=10, min_rest=8, release_still_max=5)
    names = [(p["phase"], p["start_frame"], p["end_frame"]) for p in ph]
    assert ("place", 30, 65) in names and names[-1] == ("rest", 66, 99)


def test_contact_radius_entry_is_last_entry_into_the_sphere():
    # TCP moves 1 cm / frame along x towards the object, contact at frame 40 (first True of the contact mask)
    pos = np.c_[np.arange(60) * 0.01, np.zeros(60), np.zeros(60)]
    contact = np.zeros(60, bool)
    contact[40:50] = True
    ev = {"s": 38, "e": 55}
    ent, rule, c = sd.contact_radius_entry(ev, 0, pos, "grasp", contact, radius_m=0.20)
    assert c == 40 and ent == 20 and rule.startswith("contact_radius")  # 20 frames x 1 cm = 0.20 m
    # an earlier pass through the sphere does not count: only the last uninterrupted stretch
    pos2 = pos.copy()
    pos2[25] = [1.0, 0, 0]
    assert sd.contact_radius_entry(ev, 0, pos2, "grasp", contact, 0.20)[0] == 26
    # place: contact frame = last contact (release); entry never after the event start
    ent_p, rule_p, c_p = sd.contact_radius_entry({"s": 45, "e": 55}, 0, pos, "place", contact, 0.20)
    assert c_p == 49 and ent_p == 29
    ent_q, rule_q, _ = sd.contact_radius_entry({"s": 45, "e": 55}, 0, pos, "place", contact, 0.01)
    assert ent_q == 45 and rule_q.endswith("+event_start")

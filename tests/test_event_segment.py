"""Stage 2 event-based fine decomposition: the acceptance tests of docs/event_base_segment.md on synthetic,
fully known signals (no simulator). Frame layout of the reference pick-and-place (10 Hz):
idle 0-9 | approach 10-29 | grasp 30-39 (closing 30-35) | lift-off 40, rise to 49 | carry x 50-79 |
descend 80-94 (touchdown 92) | open 95-99 | contact ends 100 | retreat 100-119."""

import numpy as np
import pytest

from entry_vla.perception import event_segment as es

pytest.importorskip("scipy")
T = 120


def pick_place(T=T, x0=0.0, dx=0.3, y=0.0, start=0, measured=True):
    t = np.arange(T) / 10.0
    obj = np.tile([x0, y, 0.02], (T, 1)).astype(float)
    ee = np.zeros((T, 3))
    ee[:] = [x0, y, 0.02]
    s = start
    for k in range(T):
        f = k - s
        if f < 10:
            ee[k] = [x0 - 0.3, y, 0.25]
        elif f < 30:
            a = (f - 10) / 20
            ee[k] = [x0 - 0.3 * (1 - a), y, 0.25 - 0.23 * a]
        elif f < 40:
            ee[k] = [x0, y, 0.02]
        elif f < 50:
            ee[k] = [x0, y, 0.02 + 0.10 * (f - 39) / 10]
        elif f < 80:
            ee[k] = [x0 + dx * (f - 49) / 30, y, 0.12]
        elif f < 95:
            ee[k] = [x0 + dx, y, 0.12 - 0.10 * min(1, (f - 79) / 13)]
        elif f < 100:
            ee[k] = [x0 + dx, y, 0.02]
        else:
            ee[k] = [x0 + dx, y, 0.02 + 0.01 * (f - 99)]
        if 40 <= f < 100:
            obj[k] = ee[k]
        elif f >= 100:
            obj[k] = [x0 + dx, y, 0.02]
    ap = np.ones(T)
    for k in range(T):
        f = k - s
        if 30 <= f < 95:
            ap[k] = 1 - 0.8 * min(1, (f - 30) / 5)
        elif 95 <= f < 100:
            ap[k] = 0.2 + 0.8 * (f - 94) / 5
    contact = np.array([1.0 if 30 <= k - s < 100 else 0.0 for k in range(T)])
    dist = np.where(contact > 0, 0.0, np.linalg.norm(ee - obj, axis=1))
    support = np.array([1.0 if (k - s < 40 or k - s >= 92) else 0.0 for k in range(T)])
    R = np.tile(np.eye(3), (T, 1, 1))
    arm = es.ArmSignals("left", t, ee, ap, "measured" if measured else "commanded", 0.0 if measured else None,
                        dist, contact, "sim_contact", R)
    return arm, es.ObjectSignals("mug", obj, R, support, None)


def seq(res):
    return [g["label"] for g in res.segments]


def test_1_pick_place_ordered_nonempty_segments():
    arm, obj = pick_place()
    res = es.label_arm(arm, obj)
    labels = [l for l in seq(res) if l != "idle"]
    assert labels == ["approach", "grasp", "lift", "transport", "place", "release", "retreat"], seq(res)
    assert all(g["end_frame"] >= g["start_frame"] for g in res.segments)
    g = {x["label"]: x for x in res.segments}
    assert g["grasp"]["start_frame"] == 30 and g["lift"]["start_frame"] == 40 and g["retreat"]["start_frame"] == 100
    assert all(x["confidence"] >= 0.8 for x in res.segments)
    assert [x["phase"] for x in res.segments if x["label"] in ("approach", "retreat")] == ["transit", "transit"]
    assert res.entries[0]["manipulation_start_frame"] == 30 and res.entries[0]["entry_frame"] == 25


def test_2_transport_distinct_while_contact_stays_on():
    arm, obj = pick_place()
    res = es.label_arm(arm, obj)
    tr = next(g for g in res.segments if g["label"] == "transport")
    assert res.masks["contact"][tr["start_frame"]:tr["end_frame"] + 1].all()
    assert tr["start_frame"] > next(g for g in res.segments if g["label"] == "grasp")["end_frame"]
    assert tr["evidence"]["rigid_fraction"] > 0.9


def test_3_push_without_closure_is_not_grasp():
    arm, obj = pick_place()
    arm.aperture = np.ones(T)                       # gripper never closes
    obj.pos = obj.pos.copy()
    obj.pos[40:100, 2] = 0.02                       # object slides on the table with the hand
    obj.support_contact = np.ones(T)
    res = es.label_arm(arm, obj)
    labs = set(seq(res))
    assert "push" in labs and not labs & {"grasp", "lift", "transport", "place", "release"}, seq(res)


def test_4_noisy_or_missing_contact_is_not_certain():
    arm, obj = pick_place()
    rng = np.random.default_rng(0)
    arm.contact = np.clip(0.5 + rng.uniform(-0.12, 0.12, T), 0, 1)  # real estimate hovering at chance
    arm.contact_source, arm.distance = "estimated_contact", None
    res = es.label_arm(arm, obj)
    assert all(g["label"] in ("unknown", "idle") or g["confidence"] < 0.5 for g in res.segments), res.segments
    arm.contact = np.full(T, np.nan)                                   # no contact evidence at all
    res = es.label_arm(arm, obj)
    assert {g["label"] for g in res.segments} <= {"unknown", "idle"}
    assert not any(g["label"] == "grasp" for g in res.segments)


def test_5_shifted_coarse_times_snap_to_events_and_stay_coherent():
    arm, obj = pick_place()
    res = es.label_arm(arm, obj)
    coarse = [{"id": "A1", "action": "pick_up", "active_arm": "left", "manipulated_object": "mug",
               "approx_start_frame": 36, "approx_end_frame": 52},
              {"id": "A2", "action": "place", "active_arm": "left", "manipulated_object": "mug",
               "approx_start_frame": 58, "approx_end_frame": 106}]
    out = es.refine_coarse(coarse, {"left": res})
    a1, a2 = out["actions"]
    lift_end = next(g for g in res.segments if g["label"] == "lift")["end_frame"]
    assert (a1["status"], a1["start_frame"], a1["end_frame"]) == ("refined", 30, lift_end)
    assert a1["start_shift_frames"] == -6
    assert a2["start_frame"] == lift_end + 1 and a2["end_frame"] == 99  # adjacent, no gap, no overlap
    assert a2["end_object_state"] == "supported" and "type_mismatch" not in a2
    assert out["unexplained"] == []


def test_6_two_arms_concurrent_keep_independent_segments_and_overlap():
    la, lo = pick_place()
    ra, ro = pick_place(x0=0.5, dx=-0.2, y=0.3, start=15)
    ra.arm, ro.name = "right", "block"
    left, right = es.label_arm(la, lo), es.label_arm(ra, ro)
    assert [l for l in seq(left) if l != "idle"][1] == "grasp" and next(
        g for g in right.segments if g["label"] == "grasp")["start_frame"] == 45
    coop = es.cooperative_overlaps({"left": left, "right": right})
    assert len(coop) == 1 and coop[0]["start_frame"] == 45 and coop[0]["end_frame"] == 99
    assert coop[0]["same_object"] is False
    out = es.refine_coarse([{"id": "A1", "action": "pick_up", "active_arm": "left", "approx_start_frame": 30,
                             "approx_end_frame": 45},
                            {"id": "A2", "action": "pick_up", "active_arm": "right", "approx_start_frame": 45,
                             "approx_end_frame": 60}], {"left": left, "right": right})
    assert [(a["arm"], a["start_frame"]) for a in out["actions"]] == [("left", 30), ("right", 45)]


def test_wrong_coarse_arm_is_corrected_and_missing_action_reported():
    la, lo = pick_place()
    ra, ro = pick_place(start=0)
    ra.arm = "right"
    ra.contact = np.zeros(T)                           # right arm never touches anything
    ra.distance = np.full(T, 0.3)
    left, right = es.label_arm(la, lo), es.label_arm(ra, ro)
    out = es.refine_coarse([{"id": "A1", "action": "place", "active_arm": "right", "approx_start_frame": 50,
                             "approx_end_frame": 99}], {"left": left, "right": right})
    a = out["actions"][0]
    assert a["status"] == "arm_corrected" and a["arm"] == "left"
    assert any(u["label"] == "grasp" for u in out["unexplained"])  # pick-up nobody asked about


def test_hysteresis_persistence_and_nan():
    p = np.array([0, 0.7, 0, 0.7, 0.7, 0.5, 0.3, 0.7, 0.3, 0.3, np.nan, 0.9])
    assert es.hysteresis(p, 0.6, 0.4, 2, 2).astype(int).tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0]


def test_commanded_gripper_lowers_confidence():
    arm, obj = pick_place(measured=False)
    res = es.label_arm(arm, obj)
    g = next(x for x in res.segments if x["label"] == "grasp")
    assert g["evidence"]["gripper_source"] == "commanded_gripper" and g["confidence"] <= 0.7 + 1e-9


def test_gripper_object_distance_uses_geometry_not_origins():
    # finger plate 2 cm in front of the link origin; object surface 1 cm further
    finger = {"f": np.array([[0.02, y, z] for y in (-0.01, 0, 0.01) for z in (-0.01, 0, 0.01)])}
    link_T = {"f": np.tile(np.eye(4), (1, 1, 1))}
    obj_pts = np.array([[0.0, y, z] for y in (-0.05, 0, 0.05) for z in (-0.05, 0, 0.05)])
    obj_T = np.eye(4)[None].copy()
    obj_T[0, :3, 3] = [0.03, 0, 0]
    d = es.gripper_object_distance(finger, link_T, obj_pts, obj_T)
    assert d[0] == pytest.approx(0.01)


def test_closing_before_contact_and_opening_after_belong_to_grasp_and_release():
    # as in the RoboTwin hanging_mug replay: fingers close 25-29 and touch at 30; contact ends at 100, open 98-104
    arm, obj = pick_place()
    ap = np.ones(T)
    ap[25:30] = np.linspace(0.9, 0.3, 5)
    ap[30:98] = 0.2
    ap[98:105] = np.linspace(0.25, 1.0, 7)
    arm.aperture = ap
    arm.distance = np.where(arm.contact > 0, 0.0, 0.01)  # within the grasp zone when closing starts
    res = es.label_arm(arm, obj)
    g = {x["label"]: x for x in res.segments}
    assert g["grasp"]["start_frame"] == 25 and g["grasp"]["confidence"] >= 0.8
    assert g["release"]["start_frame"] == 98 and g["release"]["end_frame"] == 104
    assert g["retreat"]["start_frame"] == 105
    arm.distance = np.where(arm.contact > 0, 0.0, 0.2)  # closing far from the object is not part of the grasp:
    labs = {x["label"] for x in es.label_arm(arm, obj).segments}  # a gripper closed beforehand presses / pushes
    assert "grasp" not in labs and labs & {"push", "touch"}


def test_order_alignment_left_only_coarse_on_handover_demo():
    # left picks and places on the table (0-119), right then picks it up and hangs it (120-239); Stage 1 claims the
    # left arm did everything, adds a rotation that never happens and places the left 'place' too late.
    n = 250
    la, lo = pick_place(T=n)
    ra, ro = pick_place(T=n, start=120)
    ra.arm = "right"
    ro.target_contact = np.where(ro.support_contact[:] * (np.arange(n) >= 212), 1.0, 0.0)
    ro.support_contact = np.where(np.arange(n) >= 212, 0.0, ro.support_contact)
    left, right = es.label_arm(la, lo), es.label_arm(ra, ro)
    coarse = [{"id": "A1", "action": "pick_up", "active_arm": "left", "approx_start_frame": 0, "approx_end_frame": 40},
              {"id": "A2", "action": "rotate", "active_arm": "left", "approx_start_frame": 40, "approx_end_frame": 80},
              {"id": "A3", "action": "place", "active_arm": "left", "approx_start_frame": 110, "approx_end_frame": 170},
              {"id": "A4", "action": "hang", "active_arm": "left", "approx_start_frame": 170, "approx_end_frame": 249}]
    out = es.refine_coarse(coarse, {"left": left, "right": right})
    st = {a["id"]: (a["status"], a["arm"], a.get("start_frame")) for a in out["actions"]}
    assert st["A1"] == ("refined", "left", 30)
    assert st["A2"][0] == "unverified"                          # no net object rotation anywhere
    assert st["A3"][:2] == ("refined", "left") and out["actions"][2]["end_object_state"] == "supported"
    assert st["A4"][:2] == ("arm_corrected", "right") and out["actions"][3]["end_object_state"] == "on_target"
    assert {(u["arm"], u["label"]) for u in out["unexplained"]} >= {("right", "grasp")}  # the pick Stage 1 missed


def test_moving_arm_without_contact_evidence_is_not_idle():
    arm, obj = pick_place()
    arm.contact, arm.distance = None, None                 # e.g. demo HDF5 only: TCP + gripper, nothing else
    res = es.label_arm(arm, None)
    moving = [g for g in res.segments if g["end_frame"] >= 10 and g["start_frame"] <= 99]
    assert moving and all(g["label"] == "unknown" for g in moving)
    assert res.segments[0]["label"] == "idle" and res.segments[0]["end_frame"] <= 9


def test_one_arm_two_objects_in_sequence():
    # like blocks_ranking: the right arm moves block A (frames 0-119) and then block B (120-239)
    n = 250
    a_arm, a_obj = pick_place(T=n)
    b_arm, b_obj = pick_place(T=n, x0=0.4, start=120)
    arm = es.ArmSignals("right", a_arm.t, np.where((np.arange(n) < 120)[:, None], a_arm.ee_pos, b_arm.ee_pos),
                        np.minimum(a_arm.aperture, b_arm.aperture), "measured", 0.0, None, None, "sim_contact",
                        a_arm.ee_rot)
    a_obj.name, b_obj.name = "block1", "block2"
    res = es.label_arm_multi(arm, {"block1": (a_obj, a_arm.distance, a_arm.contact),
                                   "block2": (b_obj, b_arm.distance, b_arm.contact)})
    grasps = [(g["object"], g["start_frame"]) for g in res.segments if g["label"] == "grasp"]
    assert grasps == [("block1", 30), ("block2", 150)]
    assert [e["object"] for e in res.entries] == ["block1", "block2"]
    toks = {"block1": {"block", "red"}, "block2": {"block", "green"}}
    assert es.match_object("the red block", toks) == "block1" and es.match_object("block", toks) is None
    coarse = [{"id": "A1", "action": "pick_up", "active_arm": "right", "manipulated_object": "green block",
               "approx_start_frame": 140, "approx_end_frame": 170}]
    out = es.refine_coarse(coarse, {"right": res}, actor_tokens=toks)
    a = out["actions"][0]
    assert a["matched_object"] == "block2" and a["start_frame"] == 150 and not a["object_mismatch"]
    un = {(u["object"], u["label"]) for u in out["unexplained"]}
    assert ("block1", "grasp") in un and ("block2", "transport") in un and ("block2", "grasp") not in un


def test_wide_object_grasp_counts_as_closed():
    # a block or shoe stops the fingers at 60 % opening: never below the absolute closed threshold
    arm, obj = pick_place()
    arm.aperture = np.where((np.arange(T) >= 30) & (np.arange(T) < 95), np.maximum(arm.aperture, 0.6), arm.aperture)
    res = es.label_arm(arm, obj)
    labs = [l for l in seq(res) if l != "idle"]
    assert labs == ["approach", "grasp", "lift", "transport", "place", "release", "retreat"], seq(res)
    assert next(g for g in res.segments if g["label"] == "transport")["confidence"] >= 0.7


def test_simultaneous_two_arm_actions_keep_their_arms():
    # both arms pick up their own object at the same time (place_dual_shoes): spans 30-49 on each arm
    la, lo = pick_place()
    ra, ro = pick_place(x0=0.4, start=1)
    ra.arm, ro.name, lo.name = "right", "shoe_b", "shoe_a"
    res = {"left": es.label_arm(la, lo), "right": es.label_arm(ra, ro)}
    coarse = [{"id": "A1", "action": "pick_up", "active_arm": "right", "approx_start_frame": 25, "approx_end_frame": 50},
              {"id": "A2", "action": "pick_up", "active_arm": "left", "approx_start_frame": 33, "approx_end_frame": 47}]
    out = es.refine_coarse(coarse, res)
    assert [(a["id"], a["status"], a["arm"]) for a in out["actions"]] == [("A1", "refined", "right"),
                                                                        ("A2", "refined", "left")]


def test_held_until_the_end_is_not_placed_and_lone_motion_is_move():
    # pick_up_cup: the demo ends with the cup lifted and held (no opening); the other arm only moves
    arm, obj = pick_place()
    k = 60
    for f in (arm.ee_pos, obj.pos):
        f[k:] = f[k - 1] + np.linspace(0, 0.1, T - k)[:, None] * np.array([0, 0, 1])
    arm.aperture[k:] = 0.2
    arm.contact[k:] = 1.0
    arm.distance[k:] = 0.0
    obj.support_contact[k:] = 0.0
    labs = [g["label"] for g in es.label_arm(arm, obj).segments]
    assert "place" not in labs and "release" not in labs and labs[-1] in ("transport", "lift"), labs
    other, _ = pick_place()
    other.contact, other.distance = np.zeros(T), np.full(T, 0.3)
    labs = {g["label"] for g in es.label_arm(other, None).segments}
    assert labs <= {"move", "idle"} and "move" in labs


def test_size_tokens_rank_same_kind_objects():
    import importlib.util
    import os
    p = os.path.join(os.path.dirname(__file__), "..", "scripts", "phase_split", "event_phase_split.py")
    spec = importlib.util.spec_from_file_location("event_phase_split", p)
    eps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eps)
    cube = lambda h: np.array([[-h, -h, -h], [h, h, h]])  # noqa: E731
    tok = {"block1": {"block"}, "block2": {"block"}, "block3": {"block"}, "bowl1": {"bowl"}, "bowl2": {"bowl"}}
    eps.add_size_tokens(tok, {"block1": cube(0.03), "block2": cube(0.025), "block3": cube(0.02),
                              "bowl1": cube(0.05), "bowl2": cube(0.0505)},
                        {"block1": "box", "block2": "box", "block3": "box", "bowl1": "bowl", "bowl2": "bowl"})
    assert es.match_object("large block", tok) == "block1" and es.match_object("medium block", tok) == "block2"
    assert es.match_object("smallest block", tok) == "block3"
    assert tok["bowl1"] == {"bowl"} and tok["bowl2"] == {"bowl"}  # equal sizes: no size words

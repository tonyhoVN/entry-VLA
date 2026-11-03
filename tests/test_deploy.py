"""Deployment composition (task graph, arm allocation, monitor, scheduler) on mocked model answers and the MOCK
kinematic backend (no simulator, no model server). Mock end-to-end runs use oracle entry poses and an oracle monitor:
they test the pipeline, not any policy."""

import json

import numpy as np
import pytest

from entry_vla.deploy import task_graph as tg
from entry_vla.deploy.components import (BimanualPolicyArm, HoldArmPolicy, LinearCartesianPlanner,
                                         OracleEntryPredictor, entry_gripper)
from entry_vla.deploy.monitor import MonitorDecision, OracleMonitor, SkillMonitor, VideoMonitor
from entry_vla.deploy.runtime import ExecConfig, Scheduler
from entry_vla.perception.video_segment import CallableBackend
from entry_vla.policies.base import MockOraclePolicy
from entry_vla.sim.contracts import ARMS
from entry_vla.sim.mock import MockBackend

HANG = {"skills": [
    {"id": "A", "skill": "pick_up", "arm": "any", "object": "mug", "depends_on": [],
     "success_condition": "the mug is in the gripper above the table"},
    {"id": "B", "skill": "handover", "arm": "both", "object": "mug", "depends_on": ["A"]},
    {"id": "C", "skill": "hang", "arm": "any", "object": "mug", "target": "rack", "depends_on": ["B", "Z"]},
    {"id": "D", "skill": "press", "arm": "any", "object": "bell", "depends_on": []},
    {"id": "E", "skill": "place", "arm": "any", "object": "cup", "target": "plate", "depends_on": ["D"]}]}


def _graph(obj=HANG, side_of=None, arms=ARMS):
    nodes, errs, warns = tg.validate_graph(obj)
    assert not errs, errs
    return tg.TaskGraph("hand the mug over and hang it", tg.allocate_arms(nodes, side_of, arms), arms), warns


def test_graph_ids_dependencies_and_conditions():
    g, warns = _graph()
    ids = [(n["id"], n["skill"], n.get("llm_id")) for n in g.nodes]
    # a pick_up is inserted before the cup place: ids shift, the model's ids are remapped
    assert ids == [("S1", "pick_up", "A"), ("S2", "handover", "B"), ("S3", "hang", "C"), ("S4", "press", "D"),
                   ("S5", "pick_up", None), ("S6", "place", "E")]
    by = g.by_id
    assert by["S3"]["depends_on"] == ["S2"] and any("'Z' dropped" in w for w in warns)
    assert by["S2"]["depends_source"] == {"S1": "llm"}
    assert by["S6"]["depends_on"] == ["S4", "S5"] and by["S6"]["depends_source"]["S5"] == "object"
    assert by["S1"]["success_condition_source"] == "llm"
    assert by["S3"]["success_condition_source"] == "template" and "rack" in by["S3"]["success_condition"]


def test_arm_allocation_follows_the_held_object():
    g, _ = _graph()
    by = g.by_id
    giver = by["S1"]["arms"][0]
    taker = "left" if giver == "right" else "right"
    assert by["S2"]["arms"] == ["left", "right"] and by["S2"]["roles"] == {giver: "giver", taker: "taker"}
    assert by["S3"]["arms"] == [taker] and by["S3"]["arm_source"] == "holding"
    assert by["S6"]["arms"] == by["S5"]["arms"] and by["S6"]["arm_source"] == "holding"
    g2, _ = _graph(side_of=lambda n: "left" if n["object"] == "mug" else None)
    assert g2.by_id["S1"]["arms"] == ["left"] and g2.by_id["S1"]["arm_source"] == "object_side"
    with pytest.raises(ValueError, match="two arms"):
        _graph(arms=("right",))
    shoes = {"skills": [{"skill": "pick_up", "object": "left shoe on the table"},
                        {"skill": "pick_up", "object": "right shoe on the table"},
                        {"skill": "place", "object": "left shoe", "target": "box"},
                        {"skill": "place", "object": "right shoe", "target": "box"}]}
    nodes, _, _ = tg.validate_graph(shoes)
    tg.allocate_arms(nodes, name_side=True)
    assert [(n["arms"][0], n["arm_source"]) for n in nodes] == [("left", "object_name"), ("right", "object_name"),
                                                                ("left", "holding"), ("right", "holding")]


def test_fsm_and_mermaid():
    g, _ = _graph()
    fsm = g.fsm()
    taker = next(a for a, r in g.by_id["S2"]["roles"].items() if r == "taker")
    st = {s["state"]: s for s in fsm[taker]}
    assert st["S2"]["sync_with"] and st["S3"]["after"] == "S2" and st["S3"]["on_success"] in ("done", "S4", "S5")
    assert all(s["on_failure"] == "failed" for a in fsm for s in fsm[a])
    m = g.to_mermaid()
    assert m.startswith("flowchart LR") and "sync" in m
    d = json.loads(json.dumps(g.to_dict()))
    assert tg.TaskGraph.from_dict(d).arm_sequence(taker) == g.arm_sequence(taker)


def test_plan_graph_retries_and_rejects_bad_dependencies():
    bad = {"skills": [{"skill": "handover", "arm": "both", "object": "cube"}]}   # nobody holds the cube
    answers = iter(["no json", json.dumps(bad), json.dumps(HANG)])
    g = tg.plan_graph("x", CallableBackend(lambda t: next(answers)), retries=2)
    errs = [a["errors"] for a in g.metadata["attempts"]]
    assert errs[0] == ["no JSON object found"] and "no arm holds" in errs[1][0] and errs[2] == []
    with pytest.raises(ValueError, match="not an earlier node"):
        n = _graph()[0].nodes
        n[0]["depends_on"] = ["S3"]
        tg.TaskGraph("x", n)


def test_library_selection_and_support():
    recs = [{"source": "lib.json", "id": f"S{i}", "skill": "pick_up", "kind": "grasp", "object": o,
             "object_actor": o, "label": "accepted", "vla_duration_s": d}
            for i, (o, d) in enumerate([("mug", 2.0), ("mug", 4.0), ("block", 9.0)])]
    idx = tg.SkillLibraryIndex(recs)
    g, _ = _graph()
    s = idx.select(g.by_id["S1"], timeout_factor=2.0, min_s=1.0, max_s=60.0)
    assert s["n_same_skill"] == 3 and s["n_object_match"] == 2 and s["vla_timeout_s"] == pytest.approx(2 * 3.8)
    with pytest.raises(ValueError, match="absent from the library"):
        tg.attach_library(g, idx)
    tg.attach_library(g, idx, require_support=False)
    assert any("handover" in w for w in g.metadata["warnings"])


SHOE_LIB = [{"source": f"lib/place_dual_shoes/episode_{e}/tag/skill_library.json", "task": "place_dual_shoes",
             "id": f"S{k}", "skill": sk, "kind": tg.sd.SKILLS[sk]["kind"], "arm": arm, "object": f"{arm} {desc} shoe",
             "object_actor": f"{arm}_shoe", "target": tgt, "label": lab, "vla_duration_s": 3.0,
             "vla_instruction": f"{sk.replace('_', ' ')} the {arm} {desc} shoe" + (f" in the {tgt}" if tgt else "")}
            for e, desc in enumerate(["dark", "red"]) for k, (sk, arm, tgt, lab) in enumerate(
                [("pick_up", "left", None, "accepted"), ("place", "left", "orange box", "accepted"),
                 ("pick_up", "right", None, "accepted"), ("place", "right", "orange box", "accepted"),
                 ("open", "right", None, "needs_review")])]


def test_library_catalog_plan_takes_skill_and_vla_instruction_from_the_library():
    idx = tg.SkillLibraryIndex(SHOE_LIB + [{**SHOE_LIB[0], "task": "other_task", "object_actor": "mug"}])
    cat = tg.library_catalog(idx, task="place_dual_shoes")
    assert [(c["skill"], c["object_actor"]) for c in cat] == [("pick_up", "left_shoe"), ("pick_up", "right_shoe"),
                                                              ("place", "left_shoe"), ("place", "right_shoe")]
    assert cat[0]["n"] == 2 and cat[0]["vla_instruction"] == "pick up the left dark shoe"   # "open": no accepted record
    step = lambda i, lib, o, t=None, dep=(): {"id": i, "library_skill": lib, "arm": "any", "object": o, "target": t,
                                              "depends_on": list(dep)}
    bad = {"skills": [step("S1", "L9", "left shoe")]}
    good = {"skills": [step("S1", "L1", "left shoe"), step("S2", "L2", "right shoe"),
                       step("S3", "L3", "left shoe", "box", ["S1"]),
                       step("S4", "L4", "right shoe", "box", ["S2"])]}
    answers = iter([json.dumps(bad), json.dumps(good)])
    g = tg.plan_graph("put both shoes in the box", CallableBackend(lambda t: next(answers)), retries=1,
                      name_side=True, catalog=cat)
    assert "SKILL LIBRARY" in g.metadata["prompt"] and "L1: pick_up | left shoe" in g.metadata["prompt"]
    assert "not a library id" in g.metadata["attempts"][0]["errors"][0] and g.metadata["skill_source"] == "library"
    n = g.by_id
    assert [n[k]["skill"] for k in ("S1", "S2", "S3", "S4")] == ["pick_up", "pick_up", "place", "place"]
    assert n["S3"]["vla_instruction"] == "place the left dark shoe in the orange box"
    assert n["S3"]["vla_instruction_source"] == "library" and n["S3"]["library_object"] == "left_shoe"
    assert n["S3"]["arms"] == ["left"] and n["S4"]["arms"] == ["right"]
    # a place without its pick: plan validation inserts the pick, which is bound to the library by skill and object
    only_place = {"skills": [step("S1", "L4", "right shoe", "box")]}
    g = tg.plan_graph("x", CallableBackend(lambda t: json.dumps(only_place)), catalog=cat)
    assert [x["library_skill"] for x in g.nodes] == ["L2", "L4"]
    assert any("inserted pick_up bound to L2" in w for w in g.metadata["warnings"])


def test_vla_runs_on_the_per_arm_instruction():
    seen = []

    class Recorder(HoldArmPolicy):
        def act(self, obs, arm, instruction, entry):
            seen.append((arm, instruction))
            return super().act(obs, arm, instruction, entry)

    g, _ = _graph({"skills": [{"skill": "press", "arm": "left", "object": "bell"}]})
    g.nodes[0]["vla_instruction_by_arm"] = {"left": "press the small silver bell"}
    be = MockBackend({"dt": 0.1})
    be.make("mock_bimanual_reach")
    out = Scheduler(g, _offset_entry(), LinearCartesianPlanner(0.02), Recorder(), lambda: _AfterSteps(3),
                    ExecConfig(max_total_steps=200)).run(be, be.reset(seed=0))
    assert seen and set(seen) == {("left", "press the small silver bell")}
    assert out["skills"][0]["manipulation"]["vla_instruction"] == {"left": "press the small silver bell"}


def test_motion_phase_keeps_the_gripper_command():
    """The motion phase carries the last VLA gripper command over, whatever the next skill is."""
    assert entry_gripper({"kind": "grasp"}, "left", 0.0) == 0.0
    assert entry_gripper({"kind": "place"}, "left", 0.0) == 0.0
    assert entry_gripper({"kind": "grasp"}, "left", 1.0) == 1.0
    assert entry_gripper({"kind": "handover", "roles": {"left": "taker", "right": "giver"}}, "left", 0.0) == 0.0


def _obs_with(t, cams=("head", "wrist_left")):
    from entry_vla.sim.contracts import CameraFrame, Observation
    return Observation(step=int(t * 10), time=t, arms={}, cameras={
        c: CameraFrame(c, np.eye(3), np.eye(4), 8, 6, rgb=np.zeros((6, 8, 3), np.uint8)) for c in cams})


def test_video_monitor_needs_consecutive_answers():
    answers = iter(["success", "in_progress", "success", "success"])
    seen = []

    def fn(turns):
        seen.append(turns)
        return json.dumps({"status": next(answers), "evidence": "x"})
    m = VideoMonitor(CallableBackend(fn), {"ego": ["head"], "wrist": {"left": "wrist_left"}}, period_s=1.0,
                     window_s=2.0, frames_per_view=2, confirm_success=2)
    node = {"id": "S1", "arms": ["left"], "vla_instruction": "pick up the mug", "success_condition": "held",
            "failure_condition": "dropped"}
    m.start(node, _obs_with(0.0))
    out = [m.update(_obs_with(t)).status for t in np.arange(0.5, 4.51, 0.5)]
    assert out == ["in_progress"] * 7 + ["success", "success"]          # queries at 1, 2, 3, 4 s
    images = [p for p in seen[-1][0]["parts"] if p[0] == "image"]
    assert len(images) == 4                                              # 2 frames x (head + left wrist)
    assert len(m.log()) == 4 and m.log()[-1]["decided"] == "success"
    with pytest.raises(KeyError):
        m.start({**node, "arms": ["right"]}, _obs_with(0.0))             # wrist_right missing: no silent skip


class _AfterSteps(SkillMonitor):
    """Test stub: success after ``n`` VLA steps."""
    name = "after_steps"

    def __init__(self, n):
        self.n = n

    def start(self, node, obs):
        self.k = 0

    def update(self, obs):
        self.k += 1
        return MonitorDecision("success" if self.k >= self.n else "in_progress")


def _offset_entry(dz=0.05):
    def fn(obs, node):
        out = {}
        for a in node["arms"]:
            T = obs.arms[a].T_WE.copy()
            T[2, 3] += dz
            out[a] = T
        return out, {}
    return OracleEntryPredictor(fn, "offset_test")


def test_scheduler_runs_independent_arms_in_parallel_and_orders_dependencies():
    obj = {"skills": [{"id": "S1", "skill": "press", "arm": "left", "object": "bell"},
                      {"id": "S2", "skill": "press", "arm": "right", "object": "button"},
                      {"id": "S3", "skill": "push", "arm": "left", "object": "box", "depends_on": ["S2"]}]}
    g, _ = _graph(obj)
    be = MockBackend({"dt": 0.1})
    be.make("mock_bimanual_reach")
    obs = be.reset(seed=0)
    out = Scheduler(g, _offset_entry(), LinearCartesianPlanner(0.02), HoldArmPolicy(), lambda: _AfterSteps(3),
                    ExecConfig(max_total_steps=400)).run(be, obs)
    assert out["all_skills_succeeded"] and out["terminated_by"] == "all_skills_succeeded", out["terminated_by"]
    rec = {r["id"]: r for r in out["skills"]}
    assert rec["S1"]["start_step"] == rec["S2"]["start_step"] == 0                       # parallel
    assert rec["S3"]["start_step"] >= max(rec["S1"]["end_step"], rec["S2"]["end_step"])   # arm order + dependency
    assert [s["stage"] for s in rec["S1"]["stages"]] == ["entry", "transit", "settle", "flush", "vla", "done"]
    assert [s["phase"] for s in rec["S1"]["stages"]] == ["motion"] * 4 + ["manipulation", "end"]
    m, v = rec["S1"]["motion"], rec["S1"]["manipulation"]
    assert all(x["pos_err_m"] < 0.01 for x in m["arrival"].values())
    assert m["start_step"] == rec["S1"]["start_step"] and m["end_step"] == v["start_step"] < v["end_step"]
    assert v["end_step"] == rec["S1"]["end_step"] and set(v["gripper_at_end"]) == {"left"}
    assert out["task_success_predicate"]["use"] == "labelling only"


def test_scheduler_stops_on_vla_timeout_and_keeps_the_rest_unstarted():
    obj = {"skills": [{"skill": "press", "arm": "left", "object": "bell"},
                      {"skill": "press", "arm": "left", "object": "bell"}]}
    g, _ = _graph(obj)
    g.nodes[0]["library"] = {"vla_timeout_s": 0.5}
    be = MockBackend({"dt": 0.1})
    be.make("mock_bimanual_reach")
    out = Scheduler(g, _offset_entry(), LinearCartesianPlanner(0.02), HoldArmPolicy(), lambda: _AfterSteps(10 ** 6),
                    ExecConfig(max_total_steps=400)).run(be, be.reset(seed=0))
    assert out["terminated_by"] == "skill_failed:S1:vla:timeout" and out["not_started"] == ["S2"]


def test_mock_bimanual_lift_end_to_end():
    """MOCK backend + oracle entry + oracle monitor: the dual pick_up (arm both) hands over to the mock policy at the
    same step for both arms and the bar ends up lifted."""
    g = tg.plan_graph("lift the bar with both hands", CallableBackend(lambda t: json.dumps({"skills": [
        {"skill": "pick_up", "arm": "both", "object": "bar", "success_condition": "the bar is lifted"}]})))
    be = MockBackend({"dt": 0.1})
    be.make("mock_bimanual_reach")
    obs = be.reset(seed=3)

    def above_handles(o, node):
        return {a: MockBackend.downward_pose(o.oracle["handles"][a] + [0, 0, 0.12]) for a in node["arms"]}, {}
    out = Scheduler(g, OracleEntryPredictor(above_handles, "above_handle"), LinearCartesianPlanner(0.02),
                    BimanualPolicyArm(MockOraclePolicy()), lambda: OracleMonitor("success"),
                    ExecConfig(n_action_steps=4, max_total_steps=400)).run(be, obs)
    assert out["all_skills_succeeded"], out["terminated_by"]
    r = out["skills"][0]
    assert r["arms"] == ["left", "right"] and r["motion"]["entry"]["source"] == "oracle:above_handle"
    assert out["task_success_predicate"]["value"] is True
    assert ("acquire" in [e["event"] for e in out["arbiter_log"]])


def test_scheduler_parks_an_arm_with_no_skills_left():
    """park_finished_arms: once the left arm's only skill is done it lifts and returns to its start pose while the
    right arm's dependent skill runs."""
    obj = {"skills": [{"id": "S1", "skill": "press", "arm": "left", "object": "bell"},
                      {"id": "S2", "skill": "press", "arm": "right", "object": "button", "depends_on": ["S1"]}]}
    g, _ = _graph(obj)
    be = MockBackend({"dt": 0.1})
    be.make("mock_bimanual_reach")
    obs = be.reset(seed=0)
    home = obs.arms["left"].T_WE.copy()
    out = Scheduler(g, _offset_entry(0.08), LinearCartesianPlanner(0.02), HoldArmPolicy(), lambda: _AfterSteps(40),
                    ExecConfig(max_total_steps=400, park_finished_arms=True, park_lift_m=0.05)).run(be, obs)
    assert out["all_skills_succeeded"], out["terminated_by"]
    (park,) = out["parks"]
    assert park["arm"] == "left" and [(l["leg"], l["arrived"]) for l in park["legs"]] == [("lift", True), ("home", True)]
    rec = {r["id"]: r for r in out["skills"]}
    assert park["start_step"] == rec["S2"]["start_step"]                 # parks while the right arm starts
    assert park["end_step"] < rec["S2"]["end_step"]
    assert np.linalg.norm(be._observe().arms["left"].T_WE[:3, 3] - home[:3, 3]) < 0.01


def test_second_arm_on_the_same_object_waits_for_the_first_to_park():
    """wait_for_retract_same_object: the right arm's skill on the mug starts only after the left arm, whose last skill
    handled the mug, has finished parking; a skill on another object would not wait."""
    obj = {"skills": [{"id": "S1", "skill": "press", "arm": "left", "object": "mug"},
                      {"id": "S2", "skill": "press", "arm": "right", "object": "mug", "depends_on": ["S1"]}]}
    g, _ = _graph(obj)
    be = MockBackend({"dt": 0.1})
    be.make("mock_bimanual_reach")
    out = Scheduler(g, _offset_entry(0.08), LinearCartesianPlanner(0.02), HoldArmPolicy(), lambda: _AfterSteps(40),
                    ExecConfig(max_total_steps=400, park_finished_arms=True, park_lift_m=0.05,
                               wait_for_retract_same_object=True)).run(be, be.reset(seed=0))
    assert out["all_skills_succeeded"], out["terminated_by"]
    (park,) = out["parks"]
    rec = {r["id"]: r for r in out["skills"]}
    assert rec["S2"]["start_step"] == park["end_step"] > park["start_step"]
    assert out["retract_waits"] == [{"node": "S2", "for_arms": ["left"], "from_step": park["start_step"],
                                     "to_step": park["end_step"]}]


def test_places_into_the_same_box_run_one_after_the_other():
    """Both arms pick in parallel; the right place shares the target 'box' with the left place, which is earlier in the
    plan, so it starts only after the left place is done and the left arm has parked, even when the right pick ends
    first."""
    obj = {"skills": [{"id": "S1", "skill": "pick_up", "arm": "left", "object": "left shoe on the table"},
                      {"id": "S2", "skill": "pick_up", "arm": "right", "object": "right shoe on the table"},
                      {"id": "S3", "skill": "place", "arm": "left", "object": "left shoe", "target": "box"},
                      {"id": "S4", "skill": "place", "arm": "right", "object": "right shoe", "target": "box"}]}
    g, warns = _graph(obj)
    assert len(g.nodes) == 4 and g.by_id["S3"]["object"] == "left shoe on the table"     # no pick inserted
    be = MockBackend({"dt": 0.1})
    be.make("mock_bimanual_reach")

    class Monitor(_AfterSteps):                           # the left pick takes longer than the right pick
        def start(self, node, obs):
            self.k = -10 if node["id"] == "S1" else 0
    out = Scheduler(g, _offset_entry(0.08), LinearCartesianPlanner(0.02), HoldArmPolicy(), lambda: Monitor(20),
                    ExecConfig(max_total_steps=600, park_finished_arms=True, park_lift_m=0.05,
                               wait_for_retract_same_object=True)).run(be, be.reset(seed=0))
    assert out["all_skills_succeeded"], out["terminated_by"]
    rec = {r["id"]: r for r in out["skills"]}
    (park,) = out["parks"]
    assert rec["S1"]["start_step"] == rec["S2"]["start_step"] == 0
    assert park["arm"] == "left" and rec["S4"]["start_step"] == park["end_step"] > rec["S3"]["end_step"]
    assert out["retract_waits"][0]["node"] == "S4"


def test_transit_waits_for_the_backend_path():
    """A backend that runs a stored planner path over several control steps (RoboTwin chunked transit) reports
    backend_info['path_remaining']; the skill stays in transit until it is 0, then settles."""
    from entry_vla.deploy.monitor import NoMonitor

    class ChunkedMock(MockBackend):
        def _observe(self):
            o = super()._observe()
            o.backend_info["path_remaining"] = {"left": {1: 30, 2: 15}.get(o.step, 0)}   # path runs steps 0-2
            return o
    g, _ = _graph({"skills": [{"id": "S1", "skill": "press", "arm": "left", "object": "bell"}]})
    be = ChunkedMock({"dt": 0.1})
    be.make("mock_bimanual_reach")
    out = Scheduler(g, _offset_entry(0.01), LinearCartesianPlanner(0.02), HoldArmPolicy(), NoMonitor,
                    ExecConfig(max_total_steps=100, vla_open_loop_steps=2)).run(be, be.reset(seed=0))
    st = {s["stage"]: s["step"] for s in out["skills"][0]["stages"]}
    assert st["transit"] == 0 and st["settle"] == 3                     # steps 1 and 2 still report path_remaining


def test_lift_after_grasp_and_retreat_at_end():
    """lift_after_grasp_m: a pick is followed by a lift of its arm before that arm's next skill; retreat_at_end: the
    arm of the last skill also parks before the episode ends."""
    from entry_vla.deploy.monitor import NoMonitor
    g, _ = _graph({"skills": [{"id": "S1", "skill": "pick_up", "arm": "left", "object": "bar"},
                              {"id": "S2", "skill": "place", "arm": "left", "object": "bar", "target": "tray",
                               "depends_on": ["S1"]}]})
    be = MockBackend({"dt": 0.1})
    be.make("mock_bimanual_reach")
    out = Scheduler(g, _offset_entry(0.01), LinearCartesianPlanner(0.02), HoldArmPolicy(), NoMonitor,
                    ExecConfig(max_total_steps=400, vla_open_loop_steps=3, park_finished_arms=True,
                               retreat_at_end=True, lift_after_grasp_m=0.05)).run(be, be.reset(seed=0))
    rec = {r["id"]: r for r in out["skills"]}
    kinds = [(p["kind"], p["arm"]) for p in out["parks"]]
    assert kinds == [("lift_after_grasp", "left"), ("park", "left")]
    lift, park = out["parks"]
    assert [l["leg"] for l in lift["legs"]] == ["lift"] and lift["legs"][0]["arrived"]
    assert rec["S1"]["end_step"] == lift["start_step"] and rec["S2"]["start_step"] >= lift["end_step"]
    assert [l["leg"] for l in park["legs"]] == ["lift", "home"] and out["steps"] >= park["end_step"]


def test_ready_joint_path_ends_at_ready_within_speed_limit():
    from entry_vla.sim.robotwin.deploy_backend import RoboTwinDeployBackend
    be = RoboTwinDeployBackend.__new__(RoboTwinDeployBackend)            # no simulator: only the interpolation
    be.dt, be.steps_per_action, be.ready_joint_speed = 0.004, 15, 0.6
    q0, q1 = np.zeros(7), np.array([0, -0.785398, 0, -2.35619, 0, 1.5708, 0.785398])
    be._q = lambda arm: q0
    res = be.joint_path("left", q1)
    pos, vel = res["position"], res["velocity"]
    assert np.allclose(pos[-1], q1) and np.abs(vel).max() <= 0.6 + 1e-9
    assert np.allclose(np.diff(np.vstack([q0, pos]), axis=0) / be.dt, vel, atol=0.01)


def test_open_loop_runs_fixed_vla_steps_and_continues_after_failures():
    """vla_open_loop_steps: no monitor, every VLA phase lasts exactly N steps and is unjudged; continue_on_failure: a
    skill that fails to plan does not stop the plan."""
    from entry_vla.deploy.monitor import NoMonitor
    obj = {"skills": [{"id": "S1", "skill": "press", "arm": "left", "object": "bell"},
                      {"id": "S2", "skill": "press", "arm": "left", "object": "bell", "depends_on": ["S1"]},
                      {"id": "S3", "skill": "press", "arm": "right", "object": "box", "depends_on": ["S2"]}]}
    g, _ = _graph(obj)
    base = _offset_entry()

    class FailS2(OracleEntryPredictor):
        def __init__(self):
            pass

        def predict(self, obs, node, gripper_now):
            if node["id"] == "S2":
                raise RuntimeError("no entry")
            return base.predict(obs, node, gripper_now)
    be = MockBackend({"dt": 0.1})
    be.make("mock_bimanual_reach")
    out = Scheduler(g, FailS2(), LinearCartesianPlanner(0.02), HoldArmPolicy(), NoMonitor,
                    ExecConfig(max_total_steps=400, vla_open_loop_steps=7, continue_on_failure=True)).run(
        be, be.reset(seed=0))
    rec = {r["id"]: r for r in out["skills"]}
    assert [rec[k]["terminated_by"] for k in ("S1", "S2", "S3")] == ["vla:open_loop_steps", "entry:error",
                                                                      "vla:open_loop_steps"]
    assert rec["S1"]["success"] is None and rec["S2"]["success"] is False and rec["S1"]["manipulation"]["vla"]["steps"] == 7
    vla_start = next(s["step"] for s in rec["S1"]["stages"] if s["stage"] == "vla")
    assert rec["S1"]["end_step"] - vla_start == 7
    assert out["all_skills_succeeded"] is False and out["terminated_by"] == "plan_finished"


def test_dataset_entry_matches_by_arm_kind_and_order(tmp_path):
    """Demo whose curation named the hang 'place' and the set-down 'insert' (hanging_mug episode 5) and has a rotate
    the plan leaves out: entries still come from the same physical events."""
    from entry_vla.deploy.dataset_entry import DatasetEntryPredictor
    lib = {"skills": [
        {"id": "S1", "skill": "pick_up", "arm": "right", "phases": [{"executor": "vla", "start_frame": 166, "end_frame": 228}]},
        {"id": "S2", "skill": "rotate", "arm": "right", "phases": [{"executor": "vla", "start_frame": 290, "end_frame": 300}]},
        {"id": "S3", "skill": "place", "arm": "right", "phases": [{"executor": "motion_planner", "start_frame": 229, "end_frame": 304},
                                                                 {"executor": "vla", "start_frame": 305, "end_frame": 367}]},
        {"id": "S4", "skill": "pick_up", "arm": "left", "phases": [{"executor": "vla", "start_frame": 21, "end_frame": 69}]},
        {"id": "S5", "skill": "insert", "arm": "left", "phases": [{"executor": "vla", "start_frame": 77, "end_frame": 130}]},
        {"id": "S6", "skill": "rotate", "arm": None, "label": "no_physical_event", "phases": []}]}
    tcp = {a: np.tile([0, 0, 0, 1.0, 0, 0, 0], (400, 1)) for a in ARMS}
    for a in ARMS:
        tcp[a][:, 0] = np.arange(400)                 # x = frame index, to read back which frame was used
    (tmp_path / "lib.json").write_text(json.dumps(lib))
    np.savez(tmp_path / "states.npz", **{f"tcp_pose/{a}": tcp[a] for a in ARMS})
    g, _ = _graph({"skills": [{"skill": "pick_up", "arm": "left", "object": "mug"},
                              {"skill": "place", "arm": "left", "object": "mug"},
                              {"skill": "pick_up", "arm": "right", "object": "mug"},
                              {"skill": "hang", "arm": "right", "object": "mug", "target": "rack"}]})
    pred = DatasetEntryPredictor(g, str(tmp_path / "lib.json"), str(tmp_path / "states.npz"))
    frames = {n["id"]: pred.predict(None, n, {a: 1.0 for a in ARMS}) for n in g.nodes}
    assert {k: int(v.T_WE[g.by_id[k]["arms"][0]][0, 3]) for k, v in frames.items()} == \
        {"S1": 21, "S2": 77, "S3": 166, "S4": 305}
    assert frames["S1"].source == "oracle:dataset_entry" and frames["S1"].gripper == {"left": 1.0}
    assert frames["S4"].info["library_skill"]["right"]["skill"] == "place"
    lib["skills"][0]["vla_instruction"] = "pick up the white mug"      # the demo's command for this scene
    (tmp_path / "lib.json").write_text(json.dumps(lib))
    pred = DatasetEntryPredictor(g, str(tmp_path / "lib.json"), str(tmp_path / "states.npz"))
    assert pred.instructions(g.by_id["S3"]) == {"right": "pick up the white mug"}
    with pytest.raises(ValueError, match="no VLA instruction"):
        pred.instructions(g.by_id["S1"])


def test_pre_contact_stop_is_the_stop_before_the_approach():
    """Scripted demo: move, stop above the object, descend, stop, close. A place adds a lift stop and a hold."""
    from entry_vla.deploy.dataset_entry import library_entries, pre_contact_stop

    def seg(a, b, n):
        return np.linspace(a, b, n, endpoint=False)
    z = np.r_[seg(1.0, 0.8, 20), [0.8] * 6, seg(0.8, 0.7, 10), [0.7] * 10,                 # 0-45: pick
              seg(0.7, 0.85, 10), [0.85] * 5, seg(0.85, 0.82, 10), [0.82] * 5,             # 46-75: lift, carry to stop
              seg(0.82, 0.78, 5), [0.78] * 15]                                              # 76-95: lower, open
    pos = np.c_[np.zeros_like(z), np.zeros_like(z), z]
    grip = np.r_[np.ones(40), np.zeros(44), np.ones(len(z) - 84)]     # close at 40, open at 84 (after a stop)
    pick = {"phases": [{"executor": "motion_planner", "start_frame": 0, "end_frame": 19},
                       {"executor": "vla", "start_frame": 20, "end_frame": 45}]}
    place = {"phases": [{"executor": "motion_planner", "start_frame": 46, "end_frame": 60},
                        {"executor": "vla", "start_frame": 61, "end_frame": 95}]}
    assert pre_contact_stop(pos, grip, pick) == 26                     # last frame of the stop at z = 0.8
    assert pre_contact_stop(pos, grip, place) == 76                    # the stop at 0.82, not the lift stop at 0.85
    lib = {"skills": [{"id": "S1", "skill": "pick_up", "arm": "left", **pick},
                      {"id": "S2", "skill": "place", "arm": "left", **place},
                      {"id": "S3", "skill": "place", "arm": "left",    # no gripper change: falls back
                       "phases": [{"executor": "vla", "start_frame": 50, "end_frame": 60}]}]}
    tcp = np.c_[pos, np.tile([1.0, 0, 0, 0], (len(z), 1))]
    E = library_entries(lib, {"left": tcp}, {"left": grip}, "pre_contact_stop")["left"]
    assert [(e["id"], e["frame"], e["frame_rule"], e["vla_frame"]) for e in E] == [
        ("S1", 26, "pre_contact_stop", 20), ("S3", 50, "first_vla_frame:fallback", 50), ("S2", 76, "pre_contact_stop", 61)]
    with pytest.raises(ValueError, match="gripper command"):
        library_entries(lib, {"left": tcp}, None, "pre_contact_stop")


def test_annotated_video_labels_skill_phase_and_entry(tmp_path):
    import importlib.util
    import os
    cv2 = pytest.importorskip("cv2")
    spec = importlib.util.spec_from_file_location(
        "annotate_deploy_video", os.path.join(os.path.dirname(__file__), "..", "scripts", "deploy",
                                              "annotate_deploy_video.py"))
    av = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(av)
    T = np.eye(4)
    T[:3, 3] = [0, 0, 1.0]
    rec = {"skills": [{"id": "S1", "skill": "pick_up", "object": "shoe", "arms": ["left"], "library_skill": "L1",
                       "motion": {"entry": {"T_WE": {"left": T.tolist()},
                                            "info": {"library_skill": {"left": {"id": "S1", "frame": 29}}}}},
                       "stages": [{"stage": "entry", "step": 0}, {"stage": "transit", "step": 0},
                                  {"stage": "settle", "step": 1}, {"stage": "flush", "step": 3},
                                  {"stage": "vla", "step": 4}, {"stage": "done", "step": 6}]}],
           "retract_waits": [{"node": "S2", "for_arms": ["left"], "from_step": 0, "to_step": 5}],
           "parks": [{"arm": "left", "start_step": 6, "end_step": 7}]}
    rec["skills"].append({"id": "S2", "skill": "place", "object": "shoe", "arms": ["right"], "stages": []})
    got = [(av.arm_status(rec, "left", k)["phase"], av.arm_status(rec, "left", k)["stage"]) for k in range(1, 9)]
    assert got == [("MOTION", "transit"), ("MOTION", "settle"), ("MOTION", "settle"), ("MOTION", "flush"),
                   ("MANIPULATION", "vla"), ("MANIPULATION", "vla"), ("PARK", "lift + ready pose"), ("IDLE", "")]
    assert av.arm_status(rec, "right", 2)["phase"] == "WAIT"
    assert "entry=demo S1 f29" in av.skill_text(rec["skills"][0], "left")
    cams = ["head", "wl", "wr"]
    K = np.array([[100.0, 0, 160], [0, 100.0, 120], [0, 0, 1]])
    n = 4
    w = cv2.VideoWriter(str(tmp_path / "ep.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, 240))
    for _ in range(n):
        w.write(np.full((240, 960, 3), 40, np.uint8))
    w.release()
    np.savez(tmp_path / "ep_cams.npz", cameras=np.array(cams), step=np.arange(n),
             **{f"K/{c}": np.tile(K, (n, 1, 1)) for c in cams}, **{f"T_WC/{c}": np.tile(np.eye(4), (n, 1, 1)) for c in cams})
    assert av.annotate(rec, str(tmp_path / "ep.mp4"), str(tmp_path / "ep_cams.npz"), str(tmp_path / "out.mp4")) == n
    cap = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    ok, img = cap.read()
    assert ok and img.shape == (240 + av.HEADER, 960, 3)
    ok, img = cap.read()                                                 # frame 1: transit, entry drawn at the centre
    assert ok and img[av.HEADER + 120, 160].max() > 120


def test_pi05_skill_state_layout_matches_the_export():
    import importlib.util
    import os
    from entry_vla.deploy.pi05_skill_client import T_from10, tcp10
    from entry_vla.geometry.rotations import random_rotation
    spec = importlib.util.spec_from_file_location(
        "pi05_rlbench", os.path.join(os.path.dirname(__file__), "..", "scripts", "pi05", "pi05_rlbench.py"))
    pr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pr)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = random_rotation(np.random.default_rng(0)), [0.1, -0.2, 0.9]
    v = tcp10(T, 0.3)
    assert np.allclose(v[3:9], pr.rot6d_xvla(T[:3, :3])) and v[9] == np.float32(0.3)
    assert np.allclose(T_from10(v), T, atol=1e-6)


def test_robotwin_tcp_end_pose_and_resampling():
    from entry_vla.sim.robotwin.deploy_backend import pose7_to_T, resample_path, tcp_to_end7
    T = pose7_to_T([0.3, 0.1, 0.9, 0.5, 0.5, 0.5, 0.5])
    e = tcp_to_end7(T)
    assert np.allclose(np.asarray(e[:3]) + 0.12 * T[:3, 0], T[:3, 3]) and np.allclose(pose7_to_T(e)[:3, :3], T[:3, :3])
    pos, vel = resample_path(np.linspace([0.0, 0.0], [1.0, 2.0], 50), 15, 0.004)
    assert pos.shape == (15, 2) and np.allclose(pos[-1], [1.0, 2.0]) and np.allclose(vel[1:], vel[1])


def test_scene_demo_arm_allocation_moves_free_arm_skills(tmp_path):
    """The plan put the cup on the right arm; this scene's demo used the left arm (cup on the left)."""
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        "run_robotwin_deploy", os.path.join(os.path.dirname(__file__), "..", "scripts", "deploy", "run_robotwin_deploy.py"))
    rd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd)
    lib = {"skills": [
        {"id": "S1", "skill": "pick_up", "arm": "left", "phases": [{"executor": "vla", "start_frame": 40, "end_frame": 80}]},
        {"id": "S2", "skill": "place", "arm": "left", "phases": [{"executor": "vla", "start_frame": 120, "end_frame": 160}]}]}
    d = tmp_path / "libs" / "cup" / "episode_0000000" / "t"
    d.mkdir(parents=True)
    (d / "skill_library.json").write_text(json.dumps(lib))
    s = tmp_path / "states" / "cup" / "episode_0000000"
    s.mkdir(parents=True)
    np.savez(s / "states.npz", **{f"tcp_pose/{a}": np.tile([0, 0, 0, 1.0, 0, 0, 0], (200, 1)) for a in ARMS})
    rt = {"task": "cup", "entry": {"libraries": str(tmp_path / "libs"), "states": str(tmp_path / "states"), "tag": "t"}}
    g, _ = _graph({"skills": [{"skill": "pick_up", "arm": "any", "object": "cup"},
                              {"skill": "place", "arm": "any", "object": "cup", "target": "coaster"}]},
                  side_of=lambda n: "right")
    assert [n["arms"] for n in g.nodes] == [["right"], ["right"]]
    _, _, missing = rd.scene_entries(g, rt, 0)
    assert missing == [("S1", "right"), ("S2", "right")]
    g2 = rd.swap_free_arms(g)
    _, m, missing = rd.scene_entries(g2, rt, 0)
    assert not missing and m == {"S1": {"left": "S1 pick_up f40"}, "S2": {"left": "S2 place f120"}}
    assert [x["state"] for x in g2.fsm()["left"]] == ["S1", "S2"] and g.nodes[0]["arms"] == ["right"]

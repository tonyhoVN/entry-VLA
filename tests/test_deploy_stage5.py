"""Stage 5 deployment pieces (place_mug_cardbox): live frame-0 RGB-D arrays, the SmolVLA skill client, ranked entry
candidates with planner validation, the learned / nearest-demo selectors, perceived-side arms, the gripper-event
termination, trial metrics and the run script's config checks. Synthetic fixtures and the MOCK backend only: no
simulator, no model, no server."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from entry_vla.deploy import task_graph as tg
from entry_vla.deploy.components import HoldArmPolicy, LinearCartesianPlanner, OracleEntryPredictor, CANDIDATES_KEY
from entry_vla.deploy.entry_selectors import (NearestDemoEntryPredictor, PredictedEntryPredictor, SubprocessEntryModel,
                                              candidate_T, entry_object_of, load_train_demos, nearest_demo_ranked,
                                              perceived_side, side_of_point)
from entry_vla.deploy.monitor import GripperEventMonitor, MonitorDecision, SkillMonitor
from entry_vla.deploy.runtime import ExecConfig, Scheduler
from entry_vla.deploy.smolvla_io import check_frame, resolve_checkpoint_frame
from entry_vla.deploy.smolvla_skill_client import (SmolVLASkillArmPolicy, actions_to_world, entry_state10,
                                                   policy_actions_to_world, policy_state10)
from entry_vla.evaluation.deploy_metrics import failure_category, summarize, wilson
from entry_vla.geometry.rotations import matrix_to_quat, random_rotation
from entry_vla.sim.contracts import ARMS, ArmState, CameraFrame, Observation
from entry_vla.sim.mock import MockBackend

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MUG = {"skills": [{"id": "S1", "skill": "pick_up", "arm": "any", "object": "mug", "depends_on": []},
                  {"id": "S2", "skill": "place", "arm": "any", "object": "mug", "target": "box", "depends_on": ["S1"]}]}


def _mug_graph():
    nodes, errs, _ = tg.validate_graph(json.loads(json.dumps(MUG)))
    assert not errs
    g = tg.TaskGraph("put the mug in the box", tg.allocate_arms(nodes, None, ARMS), ARMS)
    for n in g.nodes:
        n["vla_instruction"] = {"grasp": "pick up the mug", "place": "place the mug into the box"}[n["kind"]]
    return g


def _T(rng, scale=0.3):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = random_rotation(rng), rng.normal(0, scale, 3)
    return T


# ---------------------------------------------------------------------------------------------- frame-0 RGB-D

def test_live_rgbd_arrays_load_as_entry_model_frame0(tmp_path):
    from entry_vla.data.robotwin_entry import load_frame0
    from entry_vla.sim.robotwin.deploy_backend import GL_TO_CV, depth_mm_to_m, rgbd_arrays
    rng = np.random.default_rng(0)
    obs, depth = {}, {}
    for name in ("head_camera", "left_camera", "right_camera"):
        gl = np.eye(4)
        gl[:3, 3] = rng.normal(size=3)
        obs[name] = {"rgb": rng.integers(0, 255, (24, 32, 3), dtype=np.uint8),
                     "intrinsic_cv": np.array([[30.0, 0, 16], [0, 30.0, 12], [0, 0, 1]]), "cam2world_gl": gl}
        d = rng.uniform(200, 1500, (24, 32))
        d[0, :5] = 0.0                                       # no surface
        depth[name] = {"depth": d}
    arr = rgbd_arrays(obs, depth, ("head_camera", "left_camera", "right_camera"))
    np.savez_compressed(tmp_path / "f0.npz", **arr)
    views = load_frame0(str(tmp_path / "f0.npz"))
    assert sorted(views) == ["head", "left_wrist", "right_wrist"]
    v = views["head"]
    assert v.depth_m.dtype == np.float32 and np.allclose(v.depth_m[5:], depth["head_camera"]["depth"][5:] / 1000, atol=1e-6)
    assert not v.valid[0, :5].any() and v.valid[1:].all()
    assert np.allclose(v.T_WC, obs["head_camera"]["cam2world_gl"] @ GL_TO_CV)
    d, ok = depth_mm_to_m(np.array([np.nan, 0.0, 1234.0]))
    assert ok.tolist() == [False, False, True] and d.tolist()[:2] == [0.0, 0.0]
    with pytest.raises(ValueError, match="no rgb or depth"):
        rgbd_arrays(obs, {"head_camera": depth["head_camera"]}, ("head_camera", "left_camera"))


# ---------------------------------------------------------------------------------------------- SmolVLA client

def test_smolvla_state_and_actions_follow_the_entry_frame_contract():
    sys.path.insert(0, os.path.join(REPO, "scripts", "pi05"))
    import pi05_rlbench
    from entry_vla.deploy.pi05_skill_client import tcp10
    rng = np.random.default_rng(1)
    Te, Tn = _T(rng), _T(rng)
    s0 = entry_state10(Te, Te, 0.3)
    assert np.allclose(s0, [0, 0, 0, 1, 0, 0, 1, 0, 0, 0.3], atol=1e-6)             # identity at the handoff
    assert np.allclose(entry_state10(Te, Tn, 0.0), pi05_rlbench.to_entry_frame(tcp10(Te, 0), tcp10(Tn, 0)), atol=1e-5)
    rel = np.stack([entry_state10(Te, _T(rng), 0.0) for _ in range(4)])
    rel[:, 9] = [0.1, 0.4, 0.6, 0.9]
    T, g = actions_to_world(Te, rel)
    ref = pi05_rlbench.from_entry_frame(tcp10(Te, 0), rel)
    assert np.allclose(T[:, :3, 3], ref[:, :3], atol=1e-5) and np.allclose(T[:, :3, :2].reshape(4, 6), ref[:, 3:9], atol=1e-5)
    assert g.tolist() == [1.0, 1.0, 0.0, 0.0]                                          # 1 = open (contracts)


def _obs(T, width=0.08, step=0):
    cam = lambda n: CameraFrame(n, np.eye(3), np.eye(4), 32, 24, rgb=np.zeros((24, 32, 3), np.uint8))  # noqa: E731
    return Observation(step=step, time=0.06 * step,
                       arms={a: ArmState(T_WE=T, q=np.zeros(7), dq=np.zeros(7), gripper_width=width) for a in ARMS},
                       cameras={n: cam(n) for n in ("head_camera", "left_camera", "right_camera")})


def test_smolvla_client_resets_with_the_trial_seed_and_returns_world_targets():
    rng = np.random.default_rng(2)
    Te = _T(rng)
    sent = []

    def transport(req, timeout=None):
        sent.append(req)
        if req["cmd"] == "reset":
            return {"ok": True}
        A = np.tile(entry_state10(np.eye(4), np.eye(4), 0.0), (16, 1))
        A[:, 0] = 0.01 * np.arange(16)                       # move along the entry x axis
        A[8:, 9] = 1.0                                       # close in the second half
        return {"actions": A, "latency_s": 0.01}

    pol = SmolVLASkillArmPolicy(transport, "ckpt", frame="entry")
    pol.trial_seed = 7
    pol.reset("left")
    T, g = pol.act(_obs(Te, width=0.08), "left", "pick up the mug", Te)
    assert sent[0] == {"cmd": "reset", "arm": "left", "seed": 7}
    assert sent[1]["task"] == "left arm: pick up the mug" and set(sent[1]["images"]) == {"wrist", "head"}
    assert np.allclose(sent[1]["state"][:9], [0, 0, 0, 1, 0, 0, 1, 0, 0], atol=1e-6)
    assert np.allclose(T[5, :3, 3], Te[:3, 3] + 0.05 * Te[:3, 0]) and g[:8].all() and not g[8:].any()
    pol.act(_obs(Te), "left", "x", Te)
    assert pol.log[0]["state0_pos_m"] < 1e-6 and "state0_pos_m" not in pol.log[1]   # checked once per handoff


def test_smolvla_world_frame_contract_uses_absolute_poses():
    from entry_vla.deploy.pi05_skill_client import tcp10
    rng = np.random.default_rng(3)
    Te, Tn = _T(rng), _T(rng)
    assert np.allclose(policy_state10("world", Te, Tn, 0.2), tcp10(Tn, 0.2))         # entry pose not used
    assert np.allclose(policy_state10("entry", Te, Tn, 0.2), entry_state10(Te, Tn, 0.2))
    A = np.stack([tcp10(_T(rng), g) for g in (0.1, 0.9)])
    T, g = policy_actions_to_world("world", Te, A)
    assert np.allclose(T[:, :3, 3], A[:, :3], atol=1e-6) and np.allclose(T[:, :3, :2].reshape(2, 6), A[:, 3:9], atol=1e-6)
    assert g.tolist() == [1.0, 0.0]
    with pytest.raises(ValueError):
        policy_state10("base", Te, Tn, 0.0)


def test_smolvla_client_world_frame_from_server_metadata():
    rng = np.random.default_rng(4)
    Te, Tn = _T(rng), _T(rng)
    from entry_vla.deploy.pi05_skill_client import tcp10
    sent = []

    def transport(req, timeout=None):
        sent.append(req)
        if req["cmd"] == "reset":
            return {"ok": True}
        return {"actions": np.tile(tcp10(Tn, 1.0), (16, 1)), "latency_s": 0.01}

    pol = SmolVLASkillArmPolicy(transport, "ckpt", server_info={"frame": "world"})
    assert pol.frame == "world" and pol.describe()["frame"] == "world"
    pol.reset("right")
    T, g = pol.act(_obs(Te), "right", "pick up the mug", Te)
    assert np.allclose(sent[1]["state"][:9], tcp10(Te, 0)[:9], atol=1e-6)            # absolute state
    assert np.allclose(T[0], Tn, atol=1e-6) and not g.any()                            # absolute targets, close
    assert pol.log[0]["state0_pos_m"] < 1e-6                                           # still at the entry pose
    with pytest.raises(ValueError):                                                    # config vs metadata conflict
        SmolVLASkillArmPolicy(transport, "ckpt", server_info={"frame": "world"}, frame="entry")
    with pytest.raises(ValueError):                                                    # nothing states the frame
        SmolVLASkillArmPolicy(transport, "ckpt", server_info={"frame": None})
    legacy = SmolVLASkillArmPolicy(transport, "ckpt", server_info={"checkpoint": "old"})   # server predates metadata
    assert legacy.frame == "entry" and "legacy" in legacy.frame_source


def test_resolve_checkpoint_frame_sources(tmp_path):
    run = tmp_path / "run"
    ck = run / "checkpoint_001000"
    ck.mkdir(parents=True)
    assert resolve_checkpoint_frame(str(ck))[0] is None
    (tmp_path / "data_train_segments.json").write_text(json.dumps({"frame": "entry", "segments": []}))
    (run / "train_config.json").write_text(json.dumps({"train_root": "data_train"}))   # old run: frame via its export
    f, src = resolve_checkpoint_frame(str(ck), str(tmp_path))
    assert f == "entry" and "segments.json" in src
    (run / "train_config.json").write_text(json.dumps({"train_root": "data_train", "frame": "world"}))
    assert resolve_checkpoint_frame(str(ck), str(tmp_path))[0] == "world"
    (ck / "entry_vla_contract.json").write_text(json.dumps({"frame": "entry"}))
    assert resolve_checkpoint_frame(str(ck), str(tmp_path)) == ("entry", "entry_vla_contract.json")
    assert check_frame("world", None) == "world" and check_frame(None, "entry") == "entry"
    for bad in (("world", "entry"), (None, None), ("base", None)):
        with pytest.raises(ValueError):
            check_frame(*bad)


# ---------------------------------------------------------------------------------------------- ranked candidates

class _RejectFirst(LinearCartesianPlanner):
    """Rejects goals above z_max (stand-in for an unreachable candidate)."""

    def __init__(self, z_max):
        super().__init__(0.02)
        self.z_max = z_max

    def plan(self, obs, arm, T_goal):
        if T_goal[2, 3] > self.z_max:
            return None, {"reason": "ik_failed"}
        return super().plan(obs, arm, T_goal)


class _After(SkillMonitor):
    def start(self, node, obs):
        self.k = 0

    def update(self, obs):
        self.k += 1
        return MonitorDecision("success" if self.k >= 2 else "in_progress")


def _ranked_entry(dzs):
    def fn(obs, node):
        c = {}
        for a in node["arms"]:
            c[a] = []
            for dz in dzs:
                T = obs.arms[a].T_WE.copy()
                T[2, 3] += dz
                c[a].append(T)
        return {a: v[0] for a, v in c.items()}, {CANDIDATES_KEY: c}
    return OracleEntryPredictor(fn, "ranked_test")


def test_runtime_takes_the_first_candidate_the_planner_accepts_and_records_rejections():
    g, _ = tg.TaskGraph("press", tg.allocate_arms(tg.validate_graph({"skills": [
        {"skill": "press", "arm": "left", "object": "bell"}]})[0], None, ARMS), ARMS), None
    be = MockBackend({"dt": 0.1})
    be.make("mock_bimanual_reach")
    obs = be.reset(seed=0)
    z0 = obs.arms["left"].T_WE[2, 3]
    out = Scheduler(g, _ranked_entry([0.5, 0.3, 0.04]), _RejectFirst(z0 + 0.1), HoldArmPolicy(), _After,
                    ExecConfig(max_total_steps=300)).run(be, obs)
    m = out["skills"][0]["motion"]
    assert out["all_skills_succeeded"]
    assert [t["ok"] for t in m["candidates_tried"]["left"]] == [False, False, True]
    assert m["entry"]["selected_rank"] == {"left": 2}
    assert abs(m["entry"]["T_WE_selected"]["left"][2][3] - (z0 + 0.04)) < 1e-9
    out = Scheduler(g, _ranked_entry([0.5, 0.3]), _RejectFirst(z0 + 0.1), HoldArmPolicy(), _After,
                    ExecConfig(max_total_steps=300)).run(be, be.reset(seed=0))
    assert out["terminated_by"] == "skill_failed:S1:planning:left:all_2_candidates_rejected"
    assert failure_category(out) == "planning:all_candidates_rejected"


# ---------------------------------------------------------------------------------------------- selectors

def _prediction(centroid, poses):
    return {"format": "entry_vla.entry_prediction/1", "quaternion_order": "xyzw", "centroid_world": list(centroid),
            "object": "x", "candidates": [{"rank": i, "pos_world": T[:3, 3].tolist(),
                                           "quat_xyzw": matrix_to_quat(T[:3, :3], "xyzw").tolist()}
                                          for i, T in enumerate(poses)]}


def test_predicted_entry_uses_ranked_candidates_object_or_target_and_caches_per_trial():
    rng = np.random.default_rng(3)
    poses = [_T(rng) for _ in range(3)]
    calls = []

    def predict(frame0, arm, skill, instruction, obj, tag):
        calls.append((frame0, arm, skill, instruction, obj))
        return _prediction([0.1, 0, 0.8], poses)

    g = _mug_graph()
    pred = PredictedEntryPredictor(predict, lambda: "/x/ep_frame0_rgbd.npz", max_candidates=2)
    S1, S2 = g.by_id["S1"], g.by_id["S2"]
    arm = S1["arms"][0]
    p = pred.predict(None, S1, {a: 1.0 for a in ARMS})
    assert p.source == "entry_diffusion" and np.allclose(p.T_WE[arm], poses[0]) and len(p.candidates[arm]) == 2
    assert CANDIDATES_KEY not in p.info and not pred.is_oracle
    pred.predict(None, S1, {a: 1.0 for a in ARMS})
    pred.predict(None, S2, {a: 1.0 for a in ARMS})
    assert [c[4] for c in calls] == ["mug", "box"] and calls[0][3] == "pick up the mug"       # cached, then target
    pred.new_trial()
    pred.predict(None, S1, {a: 1.0 for a in ARMS})
    assert len(calls) == 3
    assert entry_object_of(S2) == ("box", "target") and np.allclose(candidate_T(_prediction([0, 0, 0], poses)["candidates"][1]), poses[1])


def test_subprocess_entry_model_builds_the_predictor_command_and_reads_its_json(tmp_path):
    rng = np.random.default_rng(4)
    seen = {}

    def runner(cmd, **kw):
        seen["cmd"], seen["env"] = cmd, kw["env"]
        out = cmd[cmd.index("--out") + 1]
        json.dump(_prediction([0, 0, 0], [_T(rng)]), open(out, "w"))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    m = SubprocessEntryModel("py", "predict.py", "cfg.yaml", "best.pt", str(tmp_path), "cuda:0", samples=16, top=4,
                             seed=3, cuda_visible_devices="1", runner=runner)
    p = m("f0.npz", "left", "pick_up", "pick up the mug", "mug", "ep_S1_left")
    c = seen["cmd"]
    assert c[:2] == ["py", "predict.py"] and c[c.index("--object") + 1] == "mug" and c[c.index("--ckpt") + 1] == "best.pt"
    assert c[c.index("--seed") + 1] == "3" and seen["env"]["CUDA_VISIBLE_DEVICES"] == "1" and "wall_s" in p
    bad = SubprocessEntryModel("py", "p.py", "c", None, str(tmp_path), "cpu",
                               runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "boom"))
    with pytest.raises(RuntimeError, match="boom"):
        bad("f0.npz", "left", "pick_up", "i", "mug", "t")


def test_nearest_demo_reapplies_the_nearest_train_entry_to_the_query_object(tmp_path):
    rng = np.random.default_rng(5)
    rows = []
    for i, (split, c) in enumerate([("train", [0.2, 0, 0.8]), ("train", [0.3, 0, 0.8]), ("test", [0.21, 0, 0.8])]):
        f = f"s{i}.npz"
        np.savez(tmp_path / f, centroid=np.array(c), tgt_pos_C=np.array([0, 0, 0.1 * (i + 1)]), tgt_rot=random_rotation(rng))
        rows.append({"split": split, "group": "place_mug_cardbox/grasp/right", "episode": f"episode_{i}", "file": f})
    (tmp_path / "index.json").write_text(json.dumps({"episodes": rows}))
    train = load_train_demos(str(tmp_path))
    assert len(train["group"]) == 2                                               # test row never used
    r = nearest_demo_ranked(train, np.array([0.31, 0, 0.8]), "place_mug_cardbox/grasp/right", 2)
    assert [x["demo_episode"] for x in r] == ["episode_1", "episode_0"]
    assert np.allclose(r[0]["T_WE"][:3, 3], [0.31, 0, 1.0])
    g = _mug_graph()
    S1 = g.by_id["S1"]
    S1["arms"] = ["right"]
    nd = NearestDemoEntryPredictor(lambda *a: _prediction([0.31, 0, 0.8], [np.eye(4)]), lambda: "f0", train,
                                   "place_mug_cardbox")
    p = nd.predict(None, S1, {a: 1.0 for a in ARMS})
    assert len(p.candidates["right"]) == 2 and p.info["nearest_demo"]["right"]["demos"][0]["demo_episode"] == "episode_1"


def test_perceived_side_moves_free_skills_to_the_mug_side():
    sys.path.insert(0, os.path.join(REPO, "scripts", "deploy"))
    from run_robotwin_deploy import arm_swap_for_side
    g = _mug_graph()
    plan_arm = g.nodes[0]["arms"][0]
    x = -0.2 if plan_arm == "right" else 0.2                  # the mug is on the other side
    side = perceived_side(lambda node, arm: {"centroid_world": [x, -0.1, 0.78]}, g)
    assert side["side"] != plan_arm and side_of_point([0.1, 0, 0]) == "right" and side_of_point([-0.1, 0, 0]) == "left"
    g2, swapped = arm_swap_for_side(g, side)
    assert swapped and all(n["arms"] == [side["side"]] for n in g2.nodes)
    assert arm_swap_for_side(g, dict(side, side=plan_arm)) == (g, False)


# ---------------------------------------------------------------------------------------------- termination

def _run_monitor(kind, widths):
    m = GripperEventMonitor(still_steps=3, post_event_steps=1)
    m.start({"id": "S", "arms": ["left"], "kind": kind}, _obs(np.eye(4), widths[0]))
    out = [m.update(_obs(np.eye(4), w, step=i + 1)).status for i, w in enumerate(widths[1:])]
    return out, m


def test_gripper_event_monitor_needs_a_settled_close_or_open():
    closing = [0.053, 0.053, 0.04, 0.025, 0.012, 0.0101, 0.0100, 0.0100, 0.0100, 0.0100]
    s, _ = _run_monitor("grasp", closing)
    assert s.index("success") == 8 and "failure" not in s                # settled on step 7, + 1 post-event step
    s, m = _run_monitor("grasp", [0.053, 0.03, 0.01, 0.001, 0.001, 0.001, 0.001, 0.001])
    assert "failure" in s and "nothing" in m.log()[0]["info"]["reason"]
    s, _ = _run_monitor("place", [0.010, 0.010, 0.03, 0.06, 0.08, 0.08, 0.08, 0.08, 0.08])
    assert "success" in s
    s, _ = _run_monitor("place", [0.010] * 12)                           # never opened: the time budget decides
    assert set(s) == {"in_progress"}


# ---------------------------------------------------------------------------------------------- metrics

def test_wilson_interval_and_failure_categories():
    w = wilson(0, 3)
    assert w["rate"] == 0 and w["lo"] == 0 and abs(w["hi"] - 0.5615) < 1e-3
    w = wilson(5, 10)
    assert abs(w["lo"] - 0.2366) < 1e-3 and abs(w["hi"] - 0.7634) < 1e-3
    recs = [{"task_success_predicate": {"value": True}, "sim_time_s": 10, "wall_time_s": 60, "scene": "episode_11",
             "skills": [{"motion": {"entry": {"wall_s": 30.0, "selected_rank": {"right": 1}},
                                    "candidates_tried": {"right": [{"ok": False}, {"ok": True}]}}}],
             "policy_queries": [{"server_latency_s": 0.1}]},
            {"terminated_by": "error", "error": "Traceback"},
            {"terminated_by": "skill_failed:S1:transit:not_arrived", "task_success_predicate": {"value": False}},
            {"terminated_by": "plan_finished", "task_success_predicate": {"value": False}}]
    s = summarize(recs)
    assert s["trials"] == 4 and s["success"]["k"] == 1                    # errors stay in the denominator
    assert s["failure_categories"] == {"error": 1, "transit_not_arrived": 1, "task_predicate_false": 1}
    assert s["entry_candidates"] == {"selected_rank": {1: 1}, "rejected_by_planner": 1}
    assert s["time_per_trial_incl_failures"]["sim_s"]["n"] == 4


# ---------------------------------------------------------------------------------------------- dataset entry, CLI

def test_dataset_entry_library_entry_rule_reads_the_stage2_entry_frame(tmp_path):
    from entry_vla.deploy.dataset_entry import DatasetEntryPredictor
    tcp = np.tile([0, 0, 0, 1.0, 0, 0, 0], (200, 1))
    tcp[:, 0] = np.arange(200) * 1e-3
    lib = {"skills": [
        {"id": "S1", "skill": "pick_up", "arm": "right", "entry": {"frame": 36, "tcp": {"pos": [0.036, 0, 0]}},
         "phases": [{"executor": "vla", "start_frame": 36, "end_frame": 81}], "vla_instruction": "pick up the mug"},
        {"id": "S2", "skill": "insert", "arm": "right", "entry": {"frame": 113, "tcp": {"pos": [0.113, 0, 0]}},
         "phases": [{"executor": "vla", "start_frame": 113, "end_frame": 148}]}]}
    (tmp_path / "lib.json").write_text(json.dumps(lib))
    np.savez(tmp_path / "states.npz", **{f"tcp_pose/{a}": tcp for a in ARMS})
    g = _mug_graph()
    for n in g.nodes:
        n["arms"] = ["right"]
    pred = DatasetEntryPredictor(g, str(tmp_path / "lib.json"), str(tmp_path / "states.npz"), "library_entry")
    p = [pred.predict(None, n, {a: 1.0 for a in ARMS}) for n in g.nodes]
    assert [round(x.T_WE["right"][0, 3] * 1000) for x in p] == [36, 113]           # insert counts as a place
    assert p[0].info["library_skill"]["right"]["frame_rule"] == "library_entry"
    lib["skills"][0]["entry"]["tcp"]["pos"] = [0.5, 0, 0]
    (tmp_path / "lib.json").write_text(json.dumps(lib))
    with pytest.raises(ValueError, match="disagree"):
        DatasetEntryPredictor(g, str(tmp_path / "lib.json"), str(tmp_path / "states.npz"), "library_entry")


def _write_graph(tmp_path):
    g = _mug_graph()
    p = tmp_path / "task_graph.json"
    p.write_text(json.dumps(g.to_dict()))
    return str(p)


def _run_cli(args):
    return subprocess.run([sys.executable, os.path.join(REPO, "scripts", "deploy", "run_robotwin_deploy.py")] + args,
                          capture_output=True, text=True, cwd=REPO, timeout=60)


def test_run_script_dry_run_of_the_place_mug_cardbox_config(tmp_path):
    graph = _write_graph(tmp_path)
    cfg = os.path.join(REPO, "configs", "deploy_place_mug_cardbox.yaml")
    r = _run_cli(["--graph", graph, "--out", str(tmp_path / "o"), "--config", cfg, "--dry-run"])
    assert r.returncode == 0, r.stderr[-2000:]
    assert "entry source: predicted" in r.stdout and "policy: smolvla" in r.stdout and "termination: gripper_event" in r.stdout
    assert "PREDICTED" in r.stdout and "dry run" in r.stdout
    r = _run_cli(["--graph", graph, "--out", str(tmp_path / "o"), "--config", cfg, "--seeds", "20-21", "--dry-run"])
    assert r.returncode != 0 and "collection seeds" in (r.stdout + r.stderr)
    r = _run_cli(["--graph", graph, "--out", str(tmp_path / "o"), "--config", cfg, "--seeds", "100-101", "--dry-run",
                  "robotwin.entry.source=nearest_demo"])
    assert r.returncode == 0 and "seed_100" in r.stdout and "BASELINE nearest" in r.stdout, r.stderr[-2000:]
    r = _run_cli(["--graph", graph, "--out", str(tmp_path / "o"), "--config", cfg, "--seeds", "100", "--dry-run",
                  "robotwin.entry.source=dataset"])
    assert r.returncode != 0 and "fresh seeds have no demo" in (r.stdout + r.stderr)


def test_summary_finds_trial_records_in_scene_order(tmp_path):
    sys.path.insert(0, os.path.join(REPO, "scripts", "deploy"))
    from summarize_deploy import record_files
    for n in ("episode_13.json", "episode_11_t1.json", "episode_11_t0.json", "seed_100_t0.json", "episode_11_cams.json",
              "summary.json", "episode_2.json"):
        (tmp_path / n).write_text("{}")
    assert [os.path.basename(p) for p in record_files(str(tmp_path))] == [
        "episode_2.json", "episode_11_t0.json", "episode_11_t1.json", "episode_13.json", "seed_100_t0.json"]


def test_smolvla_image_preprocessing_and_catalog_without_accepted_records():
    from entry_vla.deploy.smolvla_io import prepare_image
    img = np.full((480, 640, 3), 128, np.uint8)
    x = prepare_image(img)
    assert x.shape == (3, 240, 320) and x.dtype == np.float32 and abs(float(x.mean()) - 128 / 255) < 0.01
    assert np.allclose(prepare_image(img[:240, :320], jpeg_quality=0), 128 / 255)
    idx = tg.SkillLibraryIndex([{"source": "/l/place_mug_cardbox/episode_0000000/t/skill_library.json", "task":
                                 "place_mug_cardbox", "id": "S1", "skill": "pick_up", "kind": "grasp", "arm": "right",
                                 "object": "mug", "object_actor": "cup", "target": None, "label": "grounded",
                                 "vla_instruction": "pick up the mug", "vla_duration_s": 2.7}])
    cat = tg.library_catalog(idx, "place_mug_cardbox", min_accepted=0)        # s2gt labels are "grounded"
    assert cat[0]["vla_instruction"] == "pick up the mug" and tg.library_catalog(idx, "place_mug_cardbox", 1) == []


def test_latency_is_split_into_local_and_server():
    rec = {"task_success_predicate": {"value": False}, "terminated_by": "plan_finished",
           "policy_queries": [{"server_latency_s": 0.2}],
           "skills": [{"motion": {"entry": {"wall_s": 40.0, "info": {"predicted": {"right": {"predictor_server_s": 3.5}}}}}},
                      {"motion": {"entry": {"wall_s": 30.0, "info": {"nearest_demo": {"left": {"predictor_server_s": None}}}}}}]}
    lat = summarize([rec])["latency"]
    assert lat["local"]["vla_query_s"]["n"] == 1 and lat["local"]["entry_selection_wall_s"]["n"] == 2
    assert lat["server"]["entry_detector_http_s"] == {"mean": 3.5, "median": 3.5, "p95": 3.5, "n": 1}


def test_smolvla_client_binary_gripper_state():
    rng = np.random.default_rng(5)
    Te = _T(rng)
    sent = []

    def transport(req, timeout=None):
        sent.append(req)
        if req["cmd"] == "reset":
            return {"ok": True}
        return {"actions": np.tile(entry_state10(np.eye(4), np.eye(4), 0.0), (16, 1)), "latency_s": 0.01}

    pol = SmolVLASkillArmPolicy(transport, "ckpt", frame="entry",
                                server_info={"frame": "entry", "gripper_state": "binary", "closed_margin_m": 0.0005})
    assert pol.gripper_state == "binary" and pol.describe()["gripper_state"] == "binary"
    pol.reset("left")
    for width, want in ((0.08, 0.0), (0.0796, 0.0), (0.0794, 1.0), (0.02, 1.0)):
        pol.act(_obs(Te, width=width), "left", "pick up the mug", Te)
        assert sent[-1]["state"][9] == want
    legacy = SmolVLASkillArmPolicy(transport, "ckpt", frame="entry", server_info={"frame": "entry"})
    assert legacy.gripper_state == "continuous" and legacy.closedness(_obs(Te, width=0.04), "left") == pytest.approx(0.5)
    with pytest.raises(ValueError):                              # config and checkpoint disagree
        SmolVLASkillArmPolicy(transport, "ckpt", frame="entry", gripper_state="continuous",
                              server_info={"frame": "entry", "gripper_state": "binary"})


def test_smolvla_client_prompt_follows_server_arm_prompt():
    rng = np.random.default_rng(6)
    Te = _T(rng)
    sent = []

    def transport(req, timeout=None):
        sent.append(req)
        return {"ok": True} if req["cmd"] == "reset" else \
            {"actions": np.tile(entry_state10(np.eye(4), np.eye(4), 0.0), (16, 1)), "latency_s": 0.01}

    for info, want in (({"frame": "entry"}, "left arm: pick up the mug"),                  # legacy server
                       ({"frame": "entry", "arm_prompt": True}, "left arm: pick up the mug"),
                       ({"frame": "entry", "arm_prompt": False}, "pick up the mug")):
        pol = SmolVLASkillArmPolicy(transport, "ckpt", frame="entry", server_info=info)
        pol.reset("left")
        pol.act(_obs(Te, width=0.08), "left", "pick up the mug", Te)
        assert sent[-1]["task"] == want and pol.describe()["arm_prompt"] == ("arm_prompt" not in info or info["arm_prompt"])

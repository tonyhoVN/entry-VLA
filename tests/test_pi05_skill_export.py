import importlib.util
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "pi05"))
import export_pi05_skill_lerobot as ex  # noqa: E402
import pi05_rlbench  # noqa: E402


def _quat_wxyz_z(theta):
    return np.array([np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)])


def _states(T=6):
    tcp = np.stack([np.r_[[0.1 * k, 0.2, 1.0], _quat_wxyz_z(0.1 * k)] for k in range(T)])
    return {"tcp_pose/right": tcp,
            "finger_qpos/right": np.stack([[0.04, 0.04]] * 3 + [[0.01, 0.01]] * (T - 3)),
            "gripper_cmd/right": np.r_[[1.0] * 2, [0.0] * (T - 2)]}


def test_vla_runs_merges_consecutive_vla_phases_only():
    sk = {"phases": [{"executor": "motion_planner", "start_frame": 0, "end_frame": 9},
                     {"executor": "vla", "start_frame": 10, "end_frame": 20},
                     {"executor": "vla", "start_frame": 21, "end_frame": 30},
                     {"executor": "motion_planner", "start_frame": 31, "end_frame": 40},
                     {"executor": "vla", "start_frame": 41, "end_frame": 50}]}
    assert ex.vla_runs(sk) == [(10, 30), (41, 50)]
    assert ex.vla_runs({"phases": []}) == [] and ex.vla_runs({}) == []


def test_tcp10_rotation_matches_quaternion():
    v = ex.tcp10(np.r_[[1.0, 2.0, 3.0], _quat_wxyz_z(0.5)][None], [0.25])[0]
    c, s = np.cos(0.5), np.sin(0.5)
    np.testing.assert_allclose(v[:3], [1, 2, 3])
    np.testing.assert_allclose(v[3:9], np.array([[c, -s], [s, c], [0, 0]]).reshape(6), atol=1e-6)
    assert v[9] == pytest.approx(0.25)


def test_segment_world_frame_targets_and_gripper():
    state, act = ex.segment_arrays(_states(), "right", 1, 4, 0.04, frame="world")
    assert state.shape == act.shape == (4, 10)
    np.testing.assert_allclose(act[:-1, :9], state[1:, :9], atol=1e-6)    # target = next measured pose
    np.testing.assert_allclose(act[-1, :9], state[-1, :9], atol=1e-6)     # last step holds
    np.testing.assert_allclose(state[:, 9], [0, 0, 0.75, 0.75])           # measured closedness
    np.testing.assert_allclose(act[:, 9], [1, 1, 1, 1])                   # commanded close at frames 2..5


def test_segment_entry_frame_starts_at_identity_and_round_trips():
    S = _states()
    w_state, w_act = ex.segment_arrays(S, "right", 1, 4, 0.04, frame="world")
    state, act = ex.segment_arrays(S, "right", 1, 4, 0.04, frame="entry")
    np.testing.assert_allclose(state[0, :9], [0, 0, 0, 1, 0, 0, 1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(pi05_rlbench.from_entry_frame(w_state[0], act), w_act, atol=1e-5)
    np.testing.assert_allclose(state[:, 9], w_state[:, 9])


def test_eps_range():
    assert ex.eps_range("18-19") == {18, 19}
    assert ex.eps_range("0,3-4") == {0, 3, 4}


@pytest.mark.skipif(importlib.util.find_spec("openpi") is None, reason="openpi not installed")
def test_wrist_only_inputs_mask_other_slots():
    from openpi.models import model as _model
    tf = pi05_rlbench.RLBenchInputs(model_type=_model.ModelType.PI05, cameras=("wrist",))
    img = np.full((240, 320, 3), 7, np.uint8)
    out = tf({"wrist": img, "state": np.zeros(10), "actions": np.zeros((4, 10)), "prompt": "pick up the cup"})
    assert list(out["image"]) == ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]
    assert out["image_mask"]["left_wrist_0_rgb"] and not out["image_mask"]["base_0_rgb"]
    assert not out["image_mask"]["right_wrist_0_rgb"] and out["image"]["base_0_rgb"].max() == 0


@pytest.mark.skipif(importlib.util.find_spec("openpi") is None, reason="openpi not installed")
def test_wrist_head_inputs_fill_two_slots():
    from openpi.models import model as _model
    tf = pi05_rlbench.RLBenchInputs(model_type=_model.ModelType.PI05, cameras=("wrist", "head"))
    w, h = np.full((240, 320, 3), 7, np.uint8), np.full((240, 320, 3), 9, np.uint8)
    out = tf({"wrist": w, "head": h, "state": np.zeros(10), "prompt": "right arm: pick up the cup"})
    assert out["image"]["base_0_rgb"].max() == 9 and out["image"]["left_wrist_0_rgb"].max() == 7
    assert out["image_mask"]["base_0_rgb"] and out["image_mask"]["left_wrist_0_rgb"]
    assert not out["image_mask"]["right_wrist_0_rgb"]


def test_cameras_must_map_to_distinct_slots():
    if not pi05_rlbench.HAVE_OPENPI:
        pytest.skip("openpi not installed")
    with pytest.raises(ValueError):
        pi05_rlbench.make_train_config(cameras=("front", "head"))


def test_offline_eval_chunks_and_metrics():
    import eval_pi05_skill_offline as ev
    acts = np.arange(5, dtype=np.float32)[:, None].repeat(10, 1)
    np.testing.assert_array_equal(ev.chunk_targets(acts, 3, 4)[:, 0], [3, 4, 4, 4])
    assert ev.sample_steps(11, 5) == [0, 5, 10]
    G = np.zeros((2, 3, 10), np.float32)
    G[..., 3], G[..., 6] = 1, 1                             # identity rotation
    P = G.copy()
    P[0, :, 0] = 0.02                                        # sample 0: 2 cm off, gripper wrong
    P[0, :, 9] = 1
    pos, rot, ok = ev.errors(P, G)
    np.testing.assert_allclose(pos[0], 0.02, atol=1e-6)
    np.testing.assert_allclose(rot, 0, atol=1e-6)
    r = ev.summarize(pos, rot, ok, [{"task": "a", "skill": "pick_up", "arm": "left", "coordination": "single"},
                                    {"task": "b", "skill": "pick_up", "arm": "right", "coordination": "single"}])
    assert r["n"] == 2 and r["pos_m_mean"] == pytest.approx(0.01) and r["grip_acc"] == pytest.approx(0.5)
    assert r["per_task"]["a"]["pos_m_mean"] == pytest.approx(0.02) and r["per_arm"]["right"]["grip_acc"] == 1.0


def test_split_of_and_overlap():
    assert [ex.split_of(i, {14, 16, 18}, {11, 13, 17}) for i in (14, 11, 0)] == ["val", "test", "train"]
    with pytest.raises(ValueError):
        ex.split_of(0, {1, 2}, {2})


def test_collect_test_split_alias_and_grounded_label(tmp_path):
    import argparse
    import json
    lib, st = tmp_path / "lib", tmp_path / "states"
    for i, sk2 in ((11, "insert"), (12, "place")):
        ep = f"episode_{i:07d}"
        d = lib / "place_mug_cardbox" / ep / "tag"
        d.mkdir(parents=True)
        skills = [{"id": "S1", "skill": "pick_up", "arm": "left", "label": "grounded", "coordination": "single",
                   "vla_instruction": "pick up the mug",
                   "phases": [{"executor": "motion_planner", "start_frame": 0, "end_frame": 9},
                              {"executor": "vla", "start_frame": 10, "end_frame": 30}]},
                  {"id": "S2", "skill": sk2, "arm": "left", "label": "grounded", "coordination": "single",
                   "vla_instruction": "put the mug in the box",
                   "phases": [{"executor": "vla", "start_frame": 40, "end_frame": 60}]}]
        (d / "skill_library.json").write_text(json.dumps({"skills": skills}))
        (st / "place_mug_cardbox" / ep).mkdir(parents=True)
        (st / "place_mug_cardbox" / ep / "states.npz").write_bytes(b"")
    a = argparse.Namespace(val_eps="14,16,18", test_eps="11,13,17", skill_alias="insert=place", labels="grounded",
                           coordination="single", libraries=str(lib), states=str(st), tag="tag", tasks="",
                           split="test")
    segs, _ = ex.collect(a)
    assert [(s["episode_index"], s["skill"], s["start_frame"], s["end_frame"]) for s in segs] == \
        [(11, "pick_up", 10, 30), (11, "place", 40, 60)]
    a.split = "train"
    assert {s["episode_index"] for s in ex.collect(a)[0]} == {12}
    a.labels = "accepted"
    assert ex.collect(a)[0] == []


def test_segment_entry_frame_with_pre_entry_rows_keeps_the_entry_reference():
    S = _states()
    w_state, w_act = ex.segment_arrays(S, "right", 0, 4, 0.04, frame="world")
    state, act = ex.segment_arrays(S, "right", 0, 4, 0.04, frame="entry", entry_k=2)
    np.testing.assert_allclose(state[2, :9], [0, 0, 0, 1, 0, 0, 1, 0, 0], atol=1e-6)    # identity at the handoff row
    np.testing.assert_allclose(pi05_rlbench.from_entry_frame(w_state[2], act), w_act, atol=1e-5)
    np.testing.assert_allclose(act[:2, 9], w_act[:2, 9])                                 # recorded gripper command
    with pytest.raises(ValueError):
        ex.segment_arrays(S, "right", 0, 4, 0.04, frame="entry", entry_k=5)
    with pytest.raises(ValueError):
        ex.segment_arrays(S, "right", 0, 4, 0.04, frame="base")


def test_pre_entry_start_clamps_at_transit_previous_run_and_zero():
    pick = {"phases": [{"name": "wait", "executor": "none", "start_frame": 0, "end_frame": 23},
                       {"name": "travel", "executor": "motion_planner", "start_frame": 24, "end_frame": 36},
                       {"name": "grasp", "executor": "vla", "start_frame": 37, "end_frame": 87}]}
    place = {"phases": [{"name": "carry", "executor": "motion_planner", "start_frame": 88, "end_frame": 125},
                        {"name": "place", "executor": "vla", "start_frame": 126, "end_frame": 161}]}
    runs = ex.arm_vla_runs({"skills": [dict(pick, arm="right"), dict(place, arm="right")]})
    assert runs == {"right": [(37, 87), (126, 161)]}
    assert ex.pre_entry_start(37, pick, runs["right"], 10) == (27, 24, "travel")
    assert ex.pre_entry_start(37, pick, runs["right"], 20) == (24, 24, "travel")       # transit shorter than K
    assert ex.pre_entry_start(126, place, runs["right"], 10) == (116, 88, "carry")
    bare = {"phases": [{"executor": "vla", "start_frame": 95, "end_frame": 120}]}      # no phase before the entry
    assert ex.pre_entry_start(95, bare, runs["right"], 10)[0] == 88                    # previous run end + 1
    early = {"phases": [{"executor": "vla", "start_frame": 3, "end_frame": 20}]}
    assert ex.pre_entry_start(3, early, [], 10) == (0, 0, None)
    assert ex.pre_entry_start(37, pick, runs["right"], 0)[0] == 37                    # K = 0: unchanged


def test_collect_records_pre_entry_frames(tmp_path):
    import argparse
    import json
    lib, st = tmp_path / "lib", tmp_path / "states"
    ep = "episode_0000000"
    d = lib / "place_mug_cardbox" / ep / "tag"
    d.mkdir(parents=True)
    skills = [{"id": "S1", "skill": "pick_up", "arm": "left", "label": "grounded", "coordination": "single",
               "phases": [{"name": "travel", "executor": "motion_planner", "start_frame": 4, "end_frame": 9},
                          {"executor": "vla", "start_frame": 10, "end_frame": 30}]},
              {"id": "S2", "skill": "place", "arm": "left", "label": "grounded", "coordination": "single",
               "phases": [{"name": "carry", "executor": "motion_planner", "start_frame": 31, "end_frame": 59},
                          {"executor": "vla", "start_frame": 60, "end_frame": 70}]}]
    (d / "skill_library.json").write_text(json.dumps({"skills": skills}))
    (st / "place_mug_cardbox" / ep).mkdir(parents=True)
    (st / "place_mug_cardbox" / ep / "states.npz").write_bytes(b"")
    a = argparse.Namespace(val_eps="14", test_eps="", skill_alias="", labels="grounded", coordination="single",
                           libraries=str(lib), states=str(st), tag="tag", tasks="", split="train", pre_entry_frames=10)
    segs, _ = ex.collect(a)
    assert [(s["start_frame"], s["entry_frame"], s["pre_entry_frames"], s["pre_entry_phase"]) for s in segs] == \
        [(4, 10, 6, "travel"), (50, 60, 10, "carry")]
    a.pre_entry_frames = 0
    assert [(s["start_frame"], s["pre_entry_frames"]) for s in ex.collect(a)[0]] == [(10, 0), (60, 0)]


def test_full_episode_segments_cover_the_whole_demo_per_acting_arm():
    # bare-VLA baseline: one segment per arm that has skills, frames 0..n-1, task instruction as prompt
    lib = {"instruction": "Pick up the mug and put it in the box.",
           "skills": [{"arm": "right", "skill": "pick_up", "phases": [{"executor": "vla", "start_frame": 17, "end_frame": 69}]},
                      {"arm": "right", "skill": "place", "phases": [{"executor": "vla", "start_frame": 105, "end_frame": 141}]}]}
    segs = ex.full_episode_segments(lib, "place_mug_cardbox", "episode_0000000", 0, "st", 155)
    assert len(segs) == 1
    s = segs[0]
    assert (s["arm"], s["start_frame"], s["end_frame"], s["entry_frame"], s["pre_entry_frames"]) == ("right", 0, 154, 0, 0)
    assert s["prompt"] == lib["instruction"] and s["skill"] == "full_episode"


def test_max_train_eps_keeps_the_first_train_episodes_and_leaves_held_out_splits(tmp_path):
    import argparse
    import json
    lib, st = tmp_path / "lib", tmp_path / "states"
    for i in (0, 1, 2, 11, 14, 20, 21):
        ep = f"episode_{i:07d}"
        d = lib / "place_mug_cardbox" / ep / "tag"
        d.mkdir(parents=True)
        skills = [{"id": "S1", "skill": "pick_up", "arm": "right", "label": "grounded", "coordination": "single",
                   "vla_instruction": "pick up the mug", "phases": [{"executor": "vla", "start_frame": 0, "end_frame": 9}]}]
        (d / "skill_library.json").write_text(json.dumps({"skills": skills}))
        (st / "place_mug_cardbox" / ep).mkdir(parents=True)
        (st / "place_mug_cardbox" / ep / "states.npz").write_bytes(b"")
    a = argparse.Namespace(val_eps="14", test_eps="11", skill_alias="", labels="grounded", coordination="single",
                           libraries=str(lib), states=str(st), tag="tag", tasks="", split="train", max_train_eps=3)
    eps = lambda: sorted({s["episode_index"] for s in ex.collect(a)[0]})  # noqa: E731
    assert eps() == [0, 1, 2]                      # held-out 11 and 14 are not counted
    a.max_train_eps = 4
    assert eps() == [0, 1, 2, 20]                  # nested: the 3-episode set plus the next one
    a.max_train_eps = 0
    assert eps() == [0, 1, 2, 20, 21]
    a.split, a.max_train_eps = "val", 1            # other splits ignore the cap
    assert eps() == [14]


def test_segment_arrays_continuous_gripper_command_is_closedness():
    # real teleop: the recorded command is a continuous open fraction (1 = open); continuous keeps 1 - command
    S = _states()
    S["gripper_cmd/right"] = np.array([1.0, 0.8, 0.4, 0.0, 0.0, 0.3])
    _, act = ex.segment_arrays(S, "right", 0, 5, 0.04, frame="world", gripper_cmd="continuous")
    np.testing.assert_allclose(act[:, 9], [0.2, 0.6, 1.0, 1.0, 0.7, 0.7], atol=1e-6)   # target = next frame's command
    _, act_b = ex.segment_arrays(S, "right", 0, 5, 0.04, frame="world")                 # default: thresholded
    np.testing.assert_array_equal(act_b[:, 9], [0, 1, 1, 1, 1, 1])
    with pytest.raises(ValueError):
        ex.segment_arrays(S, "right", 0, 5, 0.04, gripper_cmd="half")


def test_strip_arm_phrase_removes_arm_name_keeps_scene_side():
    assert ex.strip_arm_phrase("pick up the red block with the right arm") == "pick up the red block"
    assert ex.strip_arm_phrase("place the shoe into the box using the left arm") == "place the shoe into the box"
    assert ex.strip_arm_phrase("place the red block on the left") == "place the red block on the left"
    assert ex.strip_arm_phrase("pick up the left shoe") == "pick up the left shoe"
    with pytest.raises(ValueError):
        ex.strip_arm_phrase("left arm picks up the mug")

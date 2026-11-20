"""Offline tests for the single-arm SmolVLA skill trainer helpers (synthetic fixture, no lerobot / weights)."""
import io
import json
import os
import sys

import numpy as np
import pytest

from entry_vla.policies import smolvla_skill as sk

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "smolvla"))


def _rot6d(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])[:, :2].reshape(6)


def test_chunk_indices_stay_in_segment_and_pad():
    idx, pad = sk.chunk_indices(np.array([0, 0, 0, 1, 1]), 3)
    np.testing.assert_array_equal(idx, [[0, 1, 2], [1, 2, 2], [2, 2, 2], [3, 4, 4], [4, 4, 4]])
    np.testing.assert_array_equal(pad, [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 0, 1], [0, 1, 1]])
    with pytest.raises(ValueError):
        sk.chunk_indices(np.array([0, 1, 0]), 2)


def test_rot6d_and_chunk_errors():
    np.testing.assert_allclose(sk.rot6d_to_R(_rot6d(0.3)), np.array([[np.cos(.3), -np.sin(.3), 0],
                                                                       [np.sin(.3), np.cos(.3), 0], [0, 0, 1]]), atol=1e-9)
    gt = np.zeros((2, 3, 10), np.float32)
    gt[..., 3:9] = _rot6d(0.0)
    pred = gt.copy()
    pred[0, :, 0] = 0.02
    pred[1, :, 3:9] = _rot6d(np.radians(10))
    pred[1, :, 9] = 1.0
    pad = np.array([[0, 0, 1], [0, 0, 0]], bool)
    e = sk.chunk_errors(pred, gt, pad)
    assert e["n_steps"] == 5
    assert e["pos_m_mean"] == pytest.approx(0.02 * 2 / 5, abs=1e-6)
    assert e["rot_deg_mean"] == pytest.approx(10 * 3 / 5, abs=1e-3)
    assert e["grip_acc"] == pytest.approx(2 / 5)
    assert e["first_step_pos_m_mean"] == pytest.approx(0.01, abs=1e-6)


def test_fit_stats_floors_std():
    s = sk.fit_stats(np.array([[1.0, 2.0], [1.0, 4.0]]))
    np.testing.assert_allclose(s["mean"], [1, 3])
    np.testing.assert_allclose(s["std"], [1e-6, 1])


def _write_fixture(root, lens=(4, 3), hw=(6, 8), frame="entry", pre=(0, 0), binary_actions=True, arm_prompt=True):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from PIL import Image
    rows, k = [], 0
    for e, n in enumerate(lens):
        for f in range(n):
            imgs = {}
            for c, v in (("wrist", 10 * e + f), ("head", 100 + f)):
                buf = io.BytesIO()
                Image.fromarray(np.full((*hw, 3), v, np.uint8)).save(buf, format="PNG")
                imgs[c] = {"bytes": buf.getvalue(), "path": None}
            # export closedness 1 - opening / 0.08: 0, 0.05 (4 mm closed), 0.10 (8 mm), 0.15 (12 mm)
            st = np.r_[[0.01 * f, 0, 0], _rot6d(0), [0.05 * f]].astype(np.float32)
            act = st + np.float32(0.01)
            act[9] = float(f >= 2) if binary_actions else 0.3
            rows.append({**imgs, "state": st, "actions": act, "timestamp": f * 0.06,
                         "frame_index": f, "episode_index": e, "index": k, "task_index": e})
            k += 1
    os.makedirs(os.path.join(root, "data", "chunk-000"))
    os.makedirs(os.path.join(root, "meta"))
    pd.DataFrame(rows).to_parquet(os.path.join(root, "data", "chunk-000", "episode_000000.parquet"))
    with open(os.path.join(root, "meta", "tasks.jsonl"), "w") as fh:
        p0, p1 = ("right arm: ", "left arm: ") if arm_prompt else ("", "")    # export --no-arm-prompt drops them
        fh.write(json.dumps({"task_index": 0, "task": p0 + "pick up the mug"}) + "\n")
        fh.write(json.dumps({"task_index": 1, "task": p1 + "place the mug in the box"}) + "\n")
    with open(root + "_segments.json", "w") as fh:
        meta = {"frame": frame, "arm_prompt": arm_prompt, "pre_entry_frames": max(pre),
                "segments": [{"lerobot_episode": 0, "episode_index": 3, "arm": "right", "skill": "pick_up",
                              "pre_entry_frames": pre[0]},
                             {"lerobot_episode": 1, "episode_index": 5, "arm": "left", "skill": "place",
                              "pre_entry_frames": pre[1]}]}
        if frame is None:
            meta.pop("frame")
        json.dump(meta, fh)


def test_load_split_and_torch_dataset(tmp_path):
    root = str(tmp_path / "ds_train")
    _write_fixture(root)
    d = sk.load_split(root)
    assert d["state"].shape == (7, 10) and d["images"]["wrist"].shape == (7, 6, 8, 3)
    assert d["task"][4] == "left arm: place the mug in the box" and d["images"]["head"][5, 0, 0, 0] == 101
    torch = pytest.importorskip("torch")
    ds, idx, pad = sk.make_torch_dataset(d, 3, ["wrist", "head"])
    s = ds[2]
    assert s["action"].shape == (3, 10) and s["observation.images.wrist"].shape == (3, 6, 8)
    assert s["action_is_pad"].tolist() == [False, False, True]
    torch.testing.assert_close(s["action"][2], torch.from_numpy(d["actions"][3]))   # clamped to segment end
    assert float(s["observation.images.wrist"].max()) == pytest.approx(2 / 255)


def test_train_dry_run_and_lr(tmp_path, capsys):
    import train_smolvla_skill as tr
    root = str(tmp_path / "ds_train")
    _write_fixture(root)
    assert tr.main(["--train-root", root, "--run-dir", str(tmp_path / "run"), "--dry-run", "--device", "cpu"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["train"]["frames"] == 7 and rep["train"]["arms"] == {"left": 1, "right": 1}
    assert rep["effective_batch"] == 32 and not os.path.exists(tmp_path / "run")
    with pytest.raises(SystemExit):
        tr.main(["--train-root", root, "--run-dir", "x", "--steps", "0", "--dry-run"])
    a = tr.build_parser().parse_args(["--steps", "1000", "--warmup-steps", "100"])
    assert tr.lr_at(0, a) == pytest.approx(1e-6) and tr.lr_at(99, a) == pytest.approx(1e-4)
    assert tr.lr_at(999, a) == pytest.approx(2.5e-6, rel=1e-3)


def test_split_frame_and_pre_entry_mask(tmp_path):
    root = str(tmp_path / "ds_train")
    _write_fixture(root, frame="world", pre=(2, 1))
    d = sk.load_split(root, decode_images=False)
    assert sk.split_frame(d) == "world" and d["meta"]["pre_entry_frames"] == 2
    np.testing.assert_array_equal(sk.pre_entry_mask(d), [1, 1, 0, 0, 1, 0, 0])
    d["meta"].pop("frame")
    with pytest.raises(ValueError):                            # never guessed
        sk.split_frame(d)
    d["segments"] = d["segments"][:1]
    with pytest.raises(ValueError):                            # pre-entry export with a missing index record
        sk.pre_entry_mask(d)
    d["segments"] = []
    assert not sk.pre_entry_mask(d).any()                       # old exports: no pre-entry rows


def test_train_dry_run_records_frame_and_refuses_unknown_frame(tmp_path, capsys):
    import train_smolvla_skill as tr
    root, val = str(tmp_path / "w_train"), str(tmp_path / "e_val")
    _write_fixture(root, frame="world", pre=(2, 1))
    assert tr.main(["--train-root", root, "--run-dir", str(tmp_path / "run"), "--dry-run", "--device", "cpu"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["data_contract"]["frame"] == "world" and rep["data_contract"]["pre_entry_rows"] == 3
    _write_fixture(val, frame="entry")
    with pytest.raises(SystemExit):                            # val exported in another frame
        tr.main(["--train-root", root, "--val-root", val, "--run-dir", "r", "--dry-run", "--device", "cpu"])
    nof = str(tmp_path / "n_train")
    _write_fixture(nof, frame=None)
    with pytest.raises(SystemExit):
        tr.main(["--train-root", nof, "--run-dir", "r", "--dry-run", "--device", "cpu"])


def test_binary_gripper_state_threshold_is_half_mm_below_max_opening():
    from entry_vla.deploy.smolvla_io import binarize_closedness, gripper_state_value
    for opening, want in ((0.08, 0.0), (0.0796, 0.0), (0.0794, 1.0), (0.03, 1.0), (0.0, 1.0)):
        assert gripper_state_value(opening, "binary") == want
    assert gripper_state_value(0.04, "continuous") == pytest.approx(0.5)
    np.testing.assert_array_equal(binarize_closedness([0.0, 0.005, 0.0075, 1.0]), [0, 0, 1, 1])


def test_direction_gripper_command_follows_finger_motion():
    from entry_vla.deploy.smolvla_io import binarize_closedness, direction_gripper_command, gripper_state_value
    W = 0.08
    # episode 0: open & still, closes onto an object (stops at 50 mm), holds, then opens again
    op0 = np.array([0.080, 0.080, 0.070, 0.055, 0.050, 0.050, 0.050, 0.060, 0.075, 0.080])
    # episode 1: starts holding (shut, still), sensor jitter below eps, then opens
    op1 = np.array([0.040, 0.04005, 0.040, 0.050, 0.050])
    c = np.r_[1 - op0 / W, 1 - op1 / W]
    ep = np.r_[np.zeros(len(op0), int), np.ones(len(op1), int)]
    cmd = direction_gripper_command(c, ep, W)
    np.testing.assert_array_equal(cmd[:10], [0, 1, 1, 1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(cmd[10:], [1, 1, 0, 0, 0])
    with pytest.raises(ValueError):
        direction_gripper_command(c, np.r_[ep[1:], 0], W)          # episode rows not contiguous
    with pytest.raises(ValueError):
        gripper_state_value(0.04, "ternary")
    with pytest.raises(ValueError):
        binarize_closedness(0.5, 0.08, 0.1)                     # margin above the max opening


def test_apply_gripper_state_binarizes_state_and_checks_actions(tmp_path):
    root = str(tmp_path / "ds_train")
    _write_fixture(root)
    d = sk.apply_gripper_state(sk.load_split(root, decode_images=False), "binary", 0.08, 0.0005)
    np.testing.assert_array_equal(d["state"][:, 9], [0, 1, 1, 1, 0, 1, 1])
    np.testing.assert_array_equal(d["actions"][:, 9], [0, 0, 1, 1, 0, 0, 1])      # commanded kept
    c = sk.apply_gripper_state(sk.load_split(root, decode_images=False), "continuous", 0.08, 0.0005)
    np.testing.assert_allclose(c["state"][:, 9], [0, 0.05, 0.1, 0.15, 0, 0.05, 0.1], atol=1e-6)
    with pytest.raises(ValueError):                             # never converted twice
        sk.apply_gripper_state(c, "binary", 0.08, 0.0005)
    bad = str(tmp_path / "bad_train")
    _write_fixture(bad, binary_actions=False)
    with pytest.raises(ValueError):
        sk.apply_gripper_state(sk.load_split(bad, decode_images=False), "binary", 0.08, 0.0005)
    # direction: the fixture fingers close by 4 mm every step -> close on every row (last row holds)
    dr = sk.apply_gripper_state(sk.load_split(bad, decode_images=False), "binary", 0.08, 0.0005, "direction")
    np.testing.assert_array_equal(dr["actions"][:, 9], [1, 1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(dr["state"][:, 9], [0, 1, 1, 1, 0, 1, 1])


def test_train_dry_run_records_gripper_state(tmp_path, capsys):
    import train_smolvla_skill as tr
    root = str(tmp_path / "ds_train")
    _write_fixture(root)
    assert tr.main(["--train-root", root, "--run-dir", str(tmp_path / "run"), "--dry-run", "--device", "cpu"]) == 0
    rep = json.loads(capsys.readouterr().out)
    dc = rep["data_contract"]
    assert dc["gripper_state"] == "binary" and dc["closed_margin_m"] == 0.0005 and dc["gripper_action"] == "direction"
    assert rep["state_gripper_closed_fraction"] == pytest.approx(5 / 7, abs=1e-4)
    assert rep["action_gripper_close_fraction"] == 1.0                     # fixture fingers always move inward
    assert rep["stats_preview"]["observation.state"]["mean"][9] == pytest.approx(5 / 7, abs=1e-4)
    assert tr.main(["--train-root", root, "--run-dir", "r", "--dry-run", "--device", "cpu",
                    "--gripper-state", "continuous", "--gripper-action", "commanded"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["data_contract"]["gripper_state"] == "continuous"
    assert rep["stats_preview"]["observation.state"]["mean"][9] == pytest.approx(0.45 / 7, abs=1e-4)
    assert rep["action_gripper_close_fraction"] == pytest.approx(3 / 7, abs=1e-4)
    bad = str(tmp_path / "bad_train")
    _write_fixture(bad, binary_actions=False)
    with pytest.raises(SystemExit):                             # commanded gripper must be binary
        tr.main(["--train-root", bad, "--run-dir", "r", "--dry-run", "--device", "cpu", "--gripper-action", "commanded"])
    with pytest.raises(SystemExit):
        tr.main(["--train-root", root, "--run-dir", "r", "--dry-run", "--device", "cpu", "--closed-margin-m", "0.1"])


def test_train_dry_run_accepts_exports_without_arm_prompt(tmp_path, capsys):
    import train_smolvla_skill as tr
    root, val = str(tmp_path / "noarm_train"), str(tmp_path / "noarm_val")
    _write_fixture(root, arm_prompt=False)
    assert tr.main(["--train-root", root, "--run-dir", "r", "--dry-run", "--device", "cpu"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["data_contract"]["arm_prompt"] is False and rep["prompt_example"] == "pick up the mug"
    _write_fixture(val, arm_prompt=True)                          # val in the other prompt format is refused
    with pytest.raises(SystemExit):
        tr.main(["--train-root", root, "--val-root", val, "--run-dir", "r", "--dry-run", "--device", "cpu"])


def test_task_prompt_format_and_checkpoint_arm_prompt(tmp_path):
    from entry_vla.deploy.smolvla_io import (CONTRACT_FILE, format_task, normalize_task,
                                             resolve_checkpoint_arm_prompt)
    assert format_task("pick up the mug", "left", True) == "left arm: pick up the mug"
    assert format_task("pick up the mug", "left", False) == "pick up the mug"
    assert format_task("right arm: pick up the mug", "left", True) == "left arm: pick up the mug"   # never twice
    assert normalize_task("Right arm:  place the mug", False) == "place the mug"
    assert normalize_task("right arm: place the mug", True) == "right arm: place the mug"
    assert normalize_task("place the armchair: here", False) == "place the armchair: here"
    ck = tmp_path / "run" / "checkpoint_000010"
    ck.mkdir(parents=True)
    assert resolve_checkpoint_arm_prompt(str(ck))[0] is True                         # legacy: prefixed
    (tmp_path / "run" / "train_config.json").write_text(json.dumps({"arm_prompt": False}))
    assert resolve_checkpoint_arm_prompt(str(ck)) == (False, "train_config.json")
    (ck / CONTRACT_FILE).write_text(json.dumps({"arm_prompt": True}))
    assert resolve_checkpoint_arm_prompt(str(ck)) == (True, CONTRACT_FILE)          # contract first


def test_resolve_checkpoint_gripper_state(tmp_path):
    from entry_vla.deploy.smolvla_io import CONTRACT_FILE, check_gripper_state, resolve_checkpoint_gripper_state
    ck = tmp_path / "run" / "checkpoint_000010"
    ck.mkdir(parents=True)
    assert resolve_checkpoint_gripper_state(str(ck))[0] == "continuous"            # legacy
    (tmp_path / "run" / "train_config.json").write_text(json.dumps({"gripper_state": "binary", "closed_margin_m": 0.004}))
    assert resolve_checkpoint_gripper_state(str(ck))[:2] == ("binary", 0.004)
    (ck / CONTRACT_FILE).write_text(json.dumps({"gripper_state": "continuous"}))
    assert resolve_checkpoint_gripper_state(str(ck))[0] == "continuous"           # contract first
    assert check_gripper_state(None, "binary") == "binary" and check_gripper_state(None, None) == "continuous"
    with pytest.raises(ValueError):
        check_gripper_state("binary", "continuous")


def test_apply_gripper_state_continuous_action_keeps_values_in_range(tmp_path):
    # the non-binary fixture actions are kept as they are in "continuous" mode (only the [0, 1] range is checked)
    bad = str(tmp_path / "cont_train")
    _write_fixture(bad, binary_actions=False)
    raw = sk.load_split(bad, decode_images=False)["actions"][:, 9].copy()
    c = sk.apply_gripper_state(sk.load_split(bad, decode_images=False), "continuous", 0.08, 0.0005, "continuous")
    np.testing.assert_allclose(c["actions"][:, 9], raw)
    assert c["gripper_action"] == "continuous"
    out = sk.load_split(bad, decode_images=False)
    out["actions"] = np.asarray(out["actions"], np.float32).copy()
    out["actions"][0, 9] = 1.5
    with pytest.raises(ValueError):
        sk.apply_gripper_state(out, "continuous", 0.08, 0.0005, "continuous")

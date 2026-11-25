"""make_full_episode_library.py on a synthetic RoboTwin demo folder (offline, no sim)."""

import importlib.util
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "smolvla", "make_full_episode_library.py")


def _load():
    spec = importlib.util.spec_from_file_location("mfel", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fake_raw(d, arms):
    os.makedirs(os.path.join(d, "data"))
    os.makedirs(os.path.join(d, "instruction"))
    info = {}
    for i, arm in enumerate(arms):
        open(os.path.join(d, "data", f"episode_{i:07d}.hdf5"), "w").close()
        json.dump({"seed": i, "seen": [f"instr {i} a", f"instr {i} b"], "unseen": ["u"]},
                  open(os.path.join(d, "instruction", f"episode_{i:07d}.json"), "w"))
        info[f"episode_{i}"] = {"info": {"{A}": "039_mug/base0", "{a}": arm}}
    json.dump(info, open(os.path.join(d, "scene_info.json"), "w"))


def test_library_fields_and_files(tmp_path):
    raw, out = str(tmp_path / "raw"), str(tmp_path / "lib")
    _fake_raw(raw, ["right", "left"])
    lib = _load().episode_library(raw, 1)
    assert lib["instruction"] == "instr 1 a" and lib["skills"][0]["arm"] == "left" and lib["skills"][0]["phases"] == []
    subprocess.run([sys.executable, SCRIPT, "--raw", raw, "--task", "t", "--out", out], check=True)
    p = os.path.join(out, "t", "episode_0000000", "full_episode_v1", "skill_library.json")
    assert json.load(open(p))["skills"][0]["arm"] == "right"


def test_bad_arm_raises(tmp_path):
    raw = str(tmp_path / "raw")
    _fake_raw(raw, ["both"])
    try:
        _load().episode_library(raw, 0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_fixed_instruction_replaces_every_caption(tmp_path):
    raw, out = str(tmp_path / "raw"), str(tmp_path / "lib")
    _fake_raw(raw, ["left", "left"])
    fixed = "Pick up the mug and place inside the cardbox"
    lib = _load().episode_library(raw, 0, fixed)
    assert lib["instruction"] == fixed and lib["source"]["instruction"].startswith("fixed")
    subprocess.run([sys.executable, SCRIPT, "--raw", raw, "--task", "t", "--out", out, "--instruction", fixed,
                    "--tag", "fixed_v1"], check=True)
    for i in (0, 1):
        p = os.path.join(out, "t", f"episode_{i:07d}", "fixed_v1", "skill_library.json")
        assert json.load(open(p))["instruction"] == fixed

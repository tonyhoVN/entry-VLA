"""Persistent entry-model server: camera override, frame-0 subset and the client/server protocol (synthetic, no model)."""

import io
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "ros_deploy"), os.path.join(ROOT, "src")]

from entry_vla.data.robotwin_entry import FRAME0_FORMAT, load_frame0  # noqa: E402
from entry_vla.deploy.entry_runtime import PREDICTION_FORMAT, restrict_cameras  # noqa: E402
from rosdeploy.entry import EntryPredictor  # noqa: E402


def _frame0(path, cams=("head", "left_wrist", "right_wrist")):
    """Tiny frame0_rgbd npz in the deploy format (4 x 6 images)."""
    arr = {"cameras": np.array(cams), "format": np.array(FRAME0_FORMAT), "depth_units": np.array("m"),
           "meta_json": np.array("{}")}
    for c in cams:
        arr[f"rgb/{c}"] = np.zeros((4, 6, 3), np.uint8)
        arr[f"depth/{c}"] = np.ones((4, 6), np.float32)
        arr[f"valid/{c}"] = np.ones((4, 6), bool)
        arr[f"K/{c}"] = np.eye(3)
        arr[f"T_WC/{c}"] = np.eye(4)
    np.savez(path, **arr)
    return str(path)


def test_restrict_cameras_keeps_training_lists_or_intersects():
    assert restrict_cameras(["head", "left_wrist", "right_wrist"], "left", None) == ["head", "left_wrist", "right_wrist"]
    assert restrict_cameras(["head", "left_wrist", "right_wrist"], "left", ["head"]) == ["head"]
    # skill_wrist resolves with the arm but stays unresolved in the list (resolve_cameras checks it later)
    assert restrict_cameras(["head", "skill_wrist"], "left", ["head", "left_wrist"]) == ["head", "skill_wrist"]
    assert restrict_cameras(["head", "skill_wrist"], "right", ["head", "left_wrist"]) == ["head"]
    with pytest.raises(ValueError):
        restrict_cameras(["left_wrist"], "left", ["head"])


def _cfg(port, send=("head",)):
    return {"entry": {"mode": "server", "timeout_s": 10, "send_cameras": list(send) if send else None,
                      "server": {"host": "localhost", "port": port, "authkey": "test-key", "connect_timeout_s": 5},
                      "model": {"samples": 4, "top": 2, "seed": 0, "refine_pose": "auto", "ckpt": "x/best.pt"}}}


def test_subset_bytes_sends_only_the_configured_cameras(tmp_path):
    f0 = _frame0(tmp_path / "f0.npz")
    p = EntryPredictor(_cfg(0), str(tmp_path / "out"))
    views = load_frame0(io.BytesIO(p._subset_bytes(f0)))
    assert list(views) == ["head"]
    p_all = EntryPredictor(_cfg(0, send=None), str(tmp_path / "out"))
    assert sorted(load_frame0(io.BytesIO(p_all._subset_bytes(f0)))) == ["head", "left_wrist", "right_wrist"]
    bad = EntryPredictor({"entry": dict(_cfg(0)["entry"], send_cameras=["exo"])}, str(tmp_path / "out"))
    with pytest.raises(ValueError):
        bad._subset_bytes(f0)


def _fake_server(listener, seen):
    """Answers like entry_model_server.py: one predict request, with the cameras it received."""
    conn = listener.accept()
    req = conn.recv()
    seen.append(req)
    views = load_frame0(io.BytesIO(req["frame0_npz"]))
    import json
    pred = {"format": PREDICTION_FORMAT, "quaternion_order": "xyzw", "candidates": [
        {"rank": 0, "pos_world": [0.5, 0.3, 0.2], "quat_xyzw": [0, 0, 0, 1]}], "cams_received": sorted(views)}
    conn.send({"pred_json": json.dumps(pred), "server_s": 0.01})
    conn.close()


def test_server_mode_round_trip(tmp_path):
    from multiprocessing.connection import Listener
    listener = Listener(("localhost", 0), authkey=b"test-key")
    port = listener.address[1]
    seen = []
    th = threading.Thread(target=_fake_server, args=(listener, seen), daemon=True)
    th.start()
    f0 = _frame0(tmp_path / "f0.npz")
    skill = {"skill": "pick_up", "instruction": "pick up the mug", "entry_object": "mug"}
    pred = EntryPredictor(_cfg(port), str(tmp_path / "out"))(f0, "left", skill, "S1_left")
    th.join(5)
    listener.close()
    assert pred["cams_received"] == ["head"]
    assert seen[0]["cameras"] == ["head"] and seen[0]["ckpt"] == "x/best.pt" and seen[0]["samples"] == 4
    assert pred["source"].startswith("entry server localhost:") and pred["server_s"] == 0.01
    assert os.path.exists(tmp_path / "out" / "S1_left.json")


def test_server_mode_unreachable_raises(tmp_path):
    from multiprocessing.connection import Listener
    listener = Listener(("localhost", 0))
    port = listener.address[1]
    listener.close()                                   # nothing listens on this port now
    f0 = _frame0(tmp_path / "f0.npz")
    skill = {"skill": "pick_up", "instruction": "pick up the mug", "entry_object": "mug"}
    with pytest.raises(ConnectionError):
        EntryPredictor(_cfg(port), str(tmp_path / "out"))(f0, "left", skill, "S1_left")


def test_server_script_help_and_dry_run(tmp_path):
    script = os.path.join(ROOT, "scripts", "entry_model", "entry_model_server.py")
    r = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "--dry-run" in r.stdout
    r = subprocess.run([sys.executable, script, "--ckpt", str(tmp_path / "none.pt"), "--dry-run"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and '"ckpt_exists": false' in r.stdout

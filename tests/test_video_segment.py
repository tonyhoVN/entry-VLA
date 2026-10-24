"""Stage 1 coarse video-language segmentation: offline tests with a synthetic mp4 and mocked model answers
(no model, server or real demo video). The hang_mug example checks the pipeline only; the mocked actions
are not claimed to occur in any real video."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from entry_vla.perception import video_segment as vs

cv2 = pytest.importorskip("cv2")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# First "seen" instruction of RoboTwin hanging_mug episode_0000000 (demo_robodojo_fr3duo, seed 4)
HANG_MUG = ("Use your left arm to pick the mug with glossy beige finish, rotate it, set it down, "
            "and hang it onto the smooth rack.")


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """30 frames at 10 fps (3.0 s), 64x48; frame k's red channel encodes k."""
    path = str(tmp_path_factory.mktemp("vid") / "demo.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    if not w.isOpened():
        pytest.skip("OpenCV cannot write mp4v")
    for k in range(30):
        img = np.zeros((48, 64, 3), np.uint8)
        img[..., 2] = k * 8  # BGR: red
        w.write(img)
    w.release()
    return path


def action(i, name="pick_up", t0=0.0, t1=1.0, **kw):
    a = {"id": f"A{i}", "action": name, "description": f"{name} the mug", "active_arm": "left",
         "manipulated_object": "mug", "interacting_objects": ["mug", "table"], "approx_start_time": t0,
         "approx_end_time": t1, "expected_object_state_change": "mug pose changes", "observed_result": "unknown"}
    a.update(kw)
    return a


def answer(*acts, instruction=HANG_MUG):
    return {"task_instruction": instruction, "coarse_actions": list(acts)}


# ------------------------------------------------------------------------------------------ video timing

@pytest.mark.parametrize("reader", ["pyav", "opencv"])
def test_probe_uses_real_timestamps(video, reader):
    if reader == "pyav":
        pytest.importorskip("av")
    try:
        info = vs.probe_video(video, reader)
    except ValueError as e:  # e.g. OpenCV 4.5 reports POS_MSEC 0 for every frame: refused, not guessed
        assert reader == "opencv" and "not strictly increasing" in str(e)
        pytest.skip(str(e))
    assert info.num_frames == 30 and (info.width, info.height) == (64, 48)
    np.testing.assert_allclose(info.timestamps, np.arange(30) / 10.0, atol=1e-3)
    assert info.duration == pytest.approx(3.0, abs=1e-3)
    frames = vs.read_frames(info, [0, 29])
    assert frames[0].shape == (48, 64, 3) and frames[1][..., 0].mean() > frames[0][..., 0].mean() + 100


def test_sample_indices_nearest_real_time_keeps_last_and_thins():
    ts = np.array([0.0, 0.1, 0.25, 0.5, 0.52, 0.9, 1.3])  # irregular timebase
    idx = vs.sample_indices(ts, 2.0, 48)  # targets 0, 0.5, 1.0
    assert idx.tolist() == [0, 3, 5, 6]
    assert vs.sample_indices(ts, None, 3).tolist() == [0, 3, 6]
    assert len(vs.sample_indices(np.arange(100) / 30.0, 30.0, 10)) == 10


# ------------------------------------------------------------------------------------------ parsing

def test_extract_json_fences_think_and_prose():
    obj = answer(action(1))
    s = json.dumps(obj)
    assert vs.extract_json("```json\n" + s + "\n```") == obj
    assert vs.extract_json('<think>maybe {"a": 1} at t=2s</think>\n' + s) == obj
    assert vs.extract_json("Here is the result:\n" + s + "\nDone.") == obj
    assert vs.extract_json("<think>x</think><answer>" + s + "</answer>") == obj
    assert vs.extract_json("<think>truncated {\"a\": 1}") is None
    assert vs.extract_json("no json here") is None
    # chat template opened <think> in the prompt: only "</think>" appears in the answer
    assert vs.extract_json('reasoning {"a": 1} about t=2s\n</think>\n\n' + s) == obj


# ------------------------------------------------------------------------------------------ schema

def test_valid_answer_with_overlap_gap_and_unknown_times():
    obj = answer(action(1, "pick_up", 0.0, 1.0), action(2, "rotate", 0.8, 1.5),  # overlap kept
                 action(3, "Place", None, None), action(4, "hang", 2.5, 3.0))    # gap 1.5-2.5 not filled
    seg = vs.validate_segmentation(obj, HANG_MUG, duration=3.0)
    acts = seg.to_dict()["coarse_actions"]
    assert [a["action"] for a in acts] == ["pick_up", "rotate", "place", "hang"]
    assert acts[2]["approx_start_time"] is None and acts[1]["approx_start_time"] == 0.8
    assert seg.task_instruction == HANG_MUG


def test_time_tolerance_clips_and_wrong_instruction_is_replaced():
    seg = vs.validate_segmentation(answer(action(1, t0=-0.1, t1=3.1), instruction="other"), HANG_MUG, 3.0)
    a = seg.coarse_actions[0]
    assert (a.approx_start_time, a.approx_end_time) == (0.0, 3.0) and seg.task_instruction == HANG_MUG


@pytest.mark.parametrize("bad, msg", [
    (answer(action(1, "approach")), "not in"),                       # low-level primitive, not in vocabulary
    (answer(action(1, t0="0.5")), "number of seconds"),              # string time
    (answer(action(1, t0=True)), "number of seconds"),                # bool is not a time
    (answer(action(1, t0=0.0, t1=9.0)), "outside the video"),
    (answer(action(1, t0=2.0, t1=1.0)), "> approx_end_time"),
    (answer(action(1), action(1, "rotate", 1.0, 2.0)), "not unique"),
    (answer(action(1, t0=2.0, t1=2.5), action(2, "rotate", 1.0, 2.0)), "chronological"),
    (answer(action(1, active_arm="middle")), "active_arm"),
    (answer(action(1, interacting_objects="mug")), "interacting_objects"),
    (answer({k: v for k, v in action(1).items() if k != "description"}), "missing keys"),
    ({"coarse_actions": "A1"}, "must be a list"),
    ([action(1)], "top level"),
])
def test_invalid_answers_rejected(bad, msg):
    with pytest.raises(vs.SegmentationValidationError) as e:
        vs.validate_segmentation(bad, HANG_MUG, duration=3.0)
    assert any(msg in s for s in e.value.errors), e.value.errors


# ------------------------------------------------------------------------------------------ segment_video

def test_hang_mug_frames_mode_with_retry(video, tmp_path):
    seen = []
    replies = iter([
        "```json\n" + json.dumps(answer(action(1, "grab", 0.0, 1.0))) + "\n```",  # invalid name -> retry
        json.dumps(answer(action(1, "pick_up", 0.0, 1.0), action(2, "rotate", 0.9, 1.6),
                          action(3, "place", 1.6, 2.2), action(4, "hang", 2.2, None))),
    ])

    def fn(turns):
        seen.append(turns)
        return next(replies)

    res = vs.segment_video(video, HANG_MUG, vs.CallableBackend(fn), sample_fps=2.0, retries=1)
    first = seen[0][0]["parts"]
    stamps = [p[1] for p in first if p[0] == "text"][:-1]
    assert stamps == ["t=0.00s", "t=0.50s", "t=1.00s", "t=1.50s", "t=2.00s", "t=2.50s", "t=2.90s"]
    assert sum(p[0] == "image" for p in first) == 7 and HANG_MUG in first[-1][1]
    assert len(seen[1]) == 3 and seen[1][1]["role"] == "assistant" and "grab" in seen[1][2]["parts"][0][1]
    md = res["metadata"]
    assert md["prompt_version"] == vs.PROMPT_VERSION and md["backend"]["name"] == "mock"
    assert md["sampling"]["frame_indices"] == [0, 5, 10, 15, 20, 25, 29]
    assert [len(a["errors"]) > 0 for a in md["attempts"]] == [True, False]
    acts = res["coarse_actions"]
    assert [a["id"] for a in acts] == ["A1", "A2", "A3", "A4"]
    assert acts[1]["approx_start_frame"] == 9 and acts[3]["approx_end_frame"] is None
    out = vs.save_json(res, str(tmp_path / "x.json"))
    assert json.load(open(out))["task_instruction"] == HANG_MUG


def test_failure_after_retries_keeps_raw_answers(video):
    with pytest.raises(vs.SegmentationFailed) as e:
        vs.segment_video(video, HANG_MUG, vs.CallableBackend(lambda t: "I cannot tell."), retries=1)
    att = e.value.record["metadata"]["attempts"]
    assert len(att) == 2 and att[0]["raw_text"] == "I cannot tell." and e.value.record["coarse_actions"] is None


def test_video_mode_rejected_by_frames_only_backend(video):
    with pytest.raises(NotImplementedError):
        vs.segment_video(video, HANG_MUG, vs.make_backend("qwen3vl"), input_mode="video")  # nothing loaded


def test_openai_payload_frames_and_video(video):
    be = vs.make_backend("cosmos3", base_url="http://unused:1/v1")
    img = np.zeros((8, 8, 3), np.uint8)
    p = be.payload([vs.first_turn("go", "frames", [img], [0.5])])
    c = p["messages"][0]["content"]
    assert [x["type"] for x in c] == ["text", "image_url", "text"] and c[0]["text"] == "t=0.50s"
    assert c[1]["image_url"]["url"].startswith("data:image/jpeg;base64,") and p["temperature"] == 0.6
    q = vs.make_backend("qwen38", base_url="http://unused:1/v1").payload([vs.first_turn("go", "frames", [img], [0.5])])
    assert q["chat_template_kwargs"] == {"enable_thinking": False} and q["top_k"] == 20
    p = be.payload([vs.first_turn("go", "video", video_path=video)])
    assert p["messages"][0]["content"][0]["video_url"]["url"].startswith("data:video/mp4;base64,")


def test_cli_dry_run(tmp_path):
    instr = tmp_path / "episode_0000000.json"
    instr.write_text(json.dumps({"seed": 4, "seen": [HANG_MUG], "unseen": []}))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts/phase_split/video_language_segment.py"),
                        "--video", "missing.mp4", "--instruction-json", str(instr), "--backend", "qwen3vl",
                        "--dry-run"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert HANG_MUG in r.stdout and '"prompt_version": "coarse_v1"' in r.stdout


# ------------------------------------------------------------------------------------------ clips

@pytest.mark.parametrize("ffmpeg", ["auto", None])
def test_action_clips_cover_real_time_intervals(video, tmp_path, ffmpeg):
    if ffmpeg == "auto" and vs.shutil_which_ffmpeg() is None:
        pytest.skip("no ffmpeg on PATH")
    res = {"task_instruction": HANG_MUG, "coarse_actions": [
        action(1, "pick_up", 0.0, 1.0), action(2, "rotate", 0.8, 1.5),   # overlap: frames 8-10 in both
        action(3, "place", None, None), action(4, "hang", 2.5, 2.9)]}
    idx = vs.write_action_clips(res, video, str(tmp_path / "clips"), ffmpeg=ffmpeg)
    c = {e["id"]: e for e in idx["clips"]}
    assert (c["A1"]["first_frame"], c["A1"]["last_frame"]) == (0, 10)
    assert (c["A2"]["first_frame"], c["A2"]["last_frame"]) == (8, 15)
    assert c["A3"]["clip"] is None and "unknown" in c["A3"]["skipped"]
    assert idx["clip_fps"] == pytest.approx(10.0) and os.path.exists(tmp_path / "clips" / "index.json")
    if ffmpeg == "auto":
        assert idx["codec"] == ["h264"] and c["A1"]["clip"].endswith(".mp4")
    info = vs.probe_video(str(tmp_path / "clips" / c["A4"]["clip"]))
    assert info.num_frames == c["A4"]["num_frames"] == 5 and info.duration == pytest.approx(0.5, abs=1e-3)

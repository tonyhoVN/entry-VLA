"""Stage 3 VLM verification and the coarse_v2 Stage 1 schema, with mocked model answers (no model or server)."""

import json

import numpy as np
import pytest

from entry_vla.perception import segment_verify as sv
from entry_vla.perception import video_segment as vs

cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("vid") / "demo.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (96, 32))
    if not w.isOpened():
        pytest.skip("OpenCV cannot write mp4v")
    for k in range(40):
        w.write(np.full((32, 96, 3), k * 5, np.uint8))
    w.release()
    return path


def item(**kw):
    return {"id": "A1", "source": "refined", "arm": "right", "action": "pick_up", "object": "red block",
            "start_frame": 10, "end_frame": 20, "other_arm_busy": False, **kw}


def honest(turns):
    text = turns[-1]["parts"][-1][1]
    if "Describe only" in text:
        return json.dumps({"left": {"activity": "none", "object": None, "holding_at_end": False},
                           "right": {"activity": "pick_up", "object": "red block", "holding_at_end": True}})
    yes = 'Claim: "The right arm picks up the red block."' in text
    return "```json\n" + json.dumps({"verdict": "yes" if yes else "no", "reason": "..."}) + "\n```"


def test_true_claim_with_rejected_controls_is_verified(video):
    res = sv.verify_items([item()], video, vs.CallableBackend(honest), "ctx", pad_s=0.3, max_frames=6, max_side=None)
    r = res["items"][0]
    assert r["status"] == "verified" and r["describe_match"] is True and not r["describe_arm_swap"]
    assert set(r["queries"]) == {"describe", "claim", "control_action", "control_arm"}
    assert r["queries"]["control_action"]["claim"] == "The right arm places down the red block."
    assert r["queries"]["control_arm"]["claim"] == "The left arm picks up the red block."
    assert len(r["clip_frames"]) <= 6 and r["clip_frames"][0] == 7 and r["clip_frames"][-1] == 23
    assert res["summary"]["controls"] == 2 and res["summary"]["controls_rejected"] == 2


def test_yes_to_everything_is_inconclusive_and_busy_other_arm_has_no_arm_control(video):
    yes = vs.CallableBackend(lambda t: '{"verdict": "yes", "reason": "x"}' if "Claim" in t[-1]["parts"][-1][1]
                             else '{"left": {"activity": "none"}, "right": {"activity": "place"}}')
    r = sv.verify_items([item(other_arm_busy=True)], video, yes, "ctx", max_side=None)["items"][0]
    assert r["status"] == "inconclusive" and r["controls_accepted"] == ["control_action"]
    assert "control_arm" not in r["queries"] and r["describe_match"] is False


def test_claim_rejected_and_unparseable_answers(video):
    no = vs.CallableBackend(lambda t: '{"verdict": "no", "reason": "the left arm does it"}')
    assert sv.verify_items([item()], video, no, "ctx", max_side=None)["items"][0]["status"] == "rejected"
    junk = vs.CallableBackend(lambda t: "I am not sure.")
    r = sv.verify_items([item()], video, junk, "ctx", max_side=None, retries=1)["items"][0]
    assert r["status"] == "unclear" and len(r["queries"]["claim"]["attempts"]) == 2


def test_coarse_v2_prompt_and_schema_keep_timeline_and_evidence():
    p = vs.build_prompt("Put the cup on the tray.", 12.0, "frames", 24, version="coarse_v2", context="Two panels.")
    assert "Two panels." in p and "instruction_discrepancies" in p and "FIELD VALUES" in p and "12.00" in p
    a = {"id": "A1", "action": "pick_up", "description": "d", "active_arm": "left", "manipulated_object": "cup",
         "interacting_objects": [], "approx_start_time": 1.0, "approx_end_time": 2.0,
         "expected_object_state_change": "c", "observed_result": "success", "evidence": "t=1-2 left wrist"}
    obj = {"task_instruction": "x", "timeline": [{"t": 0.0, "left_arm": "empty"}], "coarse_actions": [a],
           "instruction_discrepancies": ["the tray step is not visible"]}
    seg = vs.validate_segmentation(obj, "x", 12.0)
    d = seg.to_dict()
    assert d["timeline"][0]["left_arm"] == "empty" and d["instruction_discrepancies"] == ["the tray step is not visible"]
    assert d["coarse_actions"][0]["evidence"] == "t=1-2 left wrist" and not seg.warnings


def test_per_arm_mode_asks_each_arm_on_its_own_video(video, tmp_path):
    import shutil
    right = str(tmp_path / "right.mp4")
    shutil.copy(video, right)
    seen = []

    def fn(turns):
        text = turns[-1]["parts"][-1][1]
        seen.append(text)
        if "Describe only what the arm carrying" in text:
            return '{"activity": "pick_up" , "object": "red block", "holding_at_end": true}' if "CTX-R" in text \
                else '{"activity": "none", "object": null, "holding_at_end": false}'
        ok = "CTX-R" in text and "picks up the red block" in text
        return json.dumps({"verdict": "yes" if ok else "no", "reason": "."})
    res = sv.verify_items([item()], {"left": video, "right": right}, vs.CallableBackend(fn),
                          {"left": "CTX-L", "right": "CTX-R"}, max_side=None)
    r = res["items"][0]
    assert r["status"] == "verified" and r["describe_activity"] == {"right": "pick_up", "left": "none"}
    assert r["queries"]["control_arm"]["video_arm"] == "left"
    assert r["queries"]["claim"]["claim"] == "The arm carrying the WRIST camera picks up the red block."
    assert all("left arm" not in t and "right arm" not in t for t in seen)


def test_per_arm_prompt_names_the_arm():
    p = vs.build_prompt("x", 5.0, "frames", 10, version="coarse_v2_arm", context="C", arm="right")
    assert '"active_arm": "right"' in p and "THIS arm" in p and "{arm}" not in p


def test_default_padding_by_action_group(video):
    res = sv.verify_items([item(action="close", start_frame=10, end_frame=20), item(id="A2", start_frame=10, end_frame=20)],
                          video, vs.CallableBackend(lambda t: '{"verdict": "no"}'), "ctx", max_side=None, max_frames=40)
    close, pick = res["items"]
    assert (close["clip_frames"][0], close["clip_frames"][-1]) == (5, 25)   # 0.5 s each side at 10 fps
    assert (pick["clip_frames"][0], pick["clip_frames"][-1]) == (0, 25)     # pick: 1.5 s before (clamped), 0.5 s after

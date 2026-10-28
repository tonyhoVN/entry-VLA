import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "phase_split"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import coarse_media as cm  # noqa: E402
from entry_vla.perception import video_segment as vs  # noqa: E402


def test_claims_keeps_performed_skills_in_frame_order():
    coarse = {"plan": {"skills": [{"id": "S1", "skill": "pick_up"}, {"id": "S2", "skill": "hang"}]},
              "per_arm": {"right": {"skills": {"S2": {"performed": True, "start_frame": 50, "end_frame": 90},
                                               "S1": {"performed": True, "start_frame": 0, "end_frame": 40}}},
                          "left": {"skills": {"S1": {"performed": False, "start_frame": None, "end_frame": None}}}}}
    assert [(f0, f1, s["id"]) for f0, f1, s, _ in cm.claims(coarse, "right")] == [(0, 40, "S1"), (50, 90, "S2")]
    assert cm.claims(coarse, "left") == [] and cm.claims(coarse, "missing") == []


def test_wrap_caps_lines():
    assert len(cm.wrap("word " * 100, 20, 3)) == 3 and cm.wrap(None) == []


def test_deepseek_backend_needs_key_from_env(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    be = vs.make_backend("deepseek")
    assert be.supports == ("frames",) and be.model == "deepseek-flash"
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        be.generate([{"role": "user", "parts": [("text", "hi")]}])

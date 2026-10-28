"""Standard-library client for VLMs served by vLLM's OpenAI-compatible API (Cosmos 3 Reasoner, Qwen3-VL),
plus a lenient JSON-answer extractor. Shared by scripts/phase_split/cosmos_phase_split.py and
perception/video_segment.py."""

from __future__ import annotations

import json
import re
import urllib.request


def post(base_url, payload, timeout, api_key=None):
    """api_key: hosted APIs (DeepSeek); local vLLM servers take any token."""
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {api_key or 'EMPTY'}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def served_model(base_url, timeout=10):
    with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=timeout) as r:
        return json.load(r)["data"][0]["id"]


def parse_answer(text):
    """JSON inside <answer>...</answer>, else the last parseable {...} block in the text."""
    m = re.search(r"<answer>(.*?)</answer>", text, re.S)
    cands = [m.group(1)] if m else []
    cands += [text[k.start():] for k in re.finditer(r"\{", text)]  # outermost object first
    dec = json.JSONDecoder()
    for c in cands:
        c = c.strip().strip("`").removeprefix("json").strip()
        try:
            return dec.raw_decode(c)[0]
        except json.JSONDecodeError:
            continue
    return None

"""Object grounding with a VLM served by vLLM's OpenAI-compatible API (e.g. Qwen3.8-27B, configs/video_segment.yaml
backends.qwen38), as a drop-in for ``grounding.Qwen3VLGrounder.locate``: same prompt, same ``bbox_2d`` JSON answer,
same ``Detection`` result in pixels of the queried image.

The box coordinate convention of the served model must be stated, not guessed: ``box_scale="norm1000"`` (Qwen3-VL
style, 0-1000 relative to the image) or ``"pixel"`` (absolute pixels of the image as sent). Images are sent as
lossless PNG at their native size, so pixel boxes need no rescaling.
"""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .grounding import GROUNDING_PROMPT, Detection, parse_boxes

BOX_SCALES = ("norm1000", "pixel")


def png_data_url(img: np.ndarray) -> str:
    import cv2
    ok, buf = cv2.imencode(".png", cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


class ServerGrounder:
    """``locate(image, instruction) -> Detection | None`` through a vLLM chat-completions server.

    Each call is timed (``latencies_s``, request round trip incl. encoding) and the last raw answer is kept
    (``last_text``) for format checks."""

    def __init__(self, base_url: str = "http://localhost:8000/v1", model: Optional[str] = None,
                 box_scale: str = "norm1000", max_tokens: int = 512, timeout: float = 120.0, seed: int = 0,
                 temperature: float = 0.0, extra_body: Optional[Dict[str, Any]] = None, post=None):
        if box_scale not in BOX_SCALES:
            raise ValueError(f"box_scale must be one of {BOX_SCALES}, got {box_scale!r}")
        from . import vlm_client
        self.base_url, self.box_scale, self.max_tokens, self.timeout = base_url, box_scale, max_tokens, timeout
        self.seed, self.temperature, self.extra_body = seed, temperature, dict(extra_body or {})
        self._post = post or vlm_client.post
        self.model = model or vlm_client.served_model(base_url)
        self.latencies_s: List[float] = []
        self.last_text = ""

    def payload(self, image: np.ndarray, instruction: str) -> Dict[str, Any]:
        return {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                "seed": self.seed, **self.extra_body,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": png_data_url(image)}},
                    {"type": "text", "text": GROUNDING_PROMPT.format(instruction=instruction)}]}]}

    def locate(self, image: np.ndarray, instruction: str) -> Optional[Detection]:
        t0 = time.perf_counter()
        r = self._post(self.base_url, self.payload(image, instruction), self.timeout)
        self.latencies_s.append(time.perf_counter() - t0)
        text = r["choices"][0]["message"].get("content") or ""
        self.last_text = text
        dets = parse_box_answer(text, *image.shape[1::-1], self.box_scale)
        return dets[0] if dets else None


def parse_box_answer(text: str, width: int, height: int, box_scale: str) -> List[Detection]:
    """``bbox_2d`` answer -> Detections in pixels of a width x height image, for either coordinate convention."""
    if box_scale == "norm1000":
        return parse_boxes(text, width, height, scale=1000.0)
    if box_scale != "pixel":
        raise ValueError(f"box_scale must be one of {BOX_SCALES}, got {box_scale!r}")
    big = 1e9                                  # identity mapping (x / big * big), clipped to the image below
    dets = parse_boxes(text, big, big, scale=big)
    for d in dets:
        d.bbox_xyxy[[0, 2]] = np.clip(d.bbox_xyxy[[0, 2]], 0, width - 1)
        d.bbox_xyxy[[1, 3]] = np.clip(d.bbox_xyxy[[1, 3]], 0, height - 1)
    return dets

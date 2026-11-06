"""Decode ROS camera messages to numpy (no cv_bridge).

* ``sensor_msgs/Image``: rgb8 / bgr8 / rgba8 / bgra8 / mono8 colour; depth 32FC1 (metres, Isaac Sim) or
  16UC1 (millimetres, RealSense) -> float32 metres with 0 where invalid, plus a valid mask.
* ``sensor_msgs/CompressedImage``: JPEG / PNG (cv2), or H.264 (Isaac Sim ``rgb_h264``; stateful PyAV decoder: the
  stream must be decoded in order, and frames before the first key frame cannot be decoded).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _rows(msg, channels: int, dtype) -> np.ndarray:
    # honour the row stride (step) of the message, which may include padding
    itemsize = np.dtype(dtype).itemsize
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)
    row = buf[:, : msg.width * channels * itemsize]
    out = row.copy().view(dtype).reshape(msg.height, msg.width, channels)
    if getattr(msg, "is_bigendian", 0) and itemsize > 1:
        out = out.byteswap()
    return out


def decode_color(msg) -> np.ndarray:
    """sensor_msgs/Image (colour) -> uint8 (H, W, 3) RGB."""
    enc = msg.encoding.lower()
    if enc in ("rgb8", "bgr8"):
        img = _rows(msg, 3, np.uint8)
        return img[..., ::-1].copy() if enc == "bgr8" else img
    if enc in ("rgba8", "bgra8"):
        img = _rows(msg, 4, np.uint8)[..., :3]
        return img[..., ::-1].copy() if enc == "bgra8" else img.copy()
    if enc == "mono8":
        return np.repeat(_rows(msg, 1, np.uint8), 3, axis=2)
    raise ValueError(f"unsupported colour encoding {msg.encoding!r}")


def decode_depth(msg) -> Tuple[np.ndarray, np.ndarray]:
    """sensor_msgs/Image (depth) -> (float32 metres, 0 where invalid; bool valid mask). 16UC1 is millimetres
    (converted); 32FC1 is already metres (not rescaled)."""
    enc = msg.encoding.lower()
    if enc in ("16uc1", "mono16"):
        d = _rows(msg, 1, np.uint16)[..., 0].astype(np.float32) / 1000.0
    elif enc == "32fc1":
        d = _rows(msg, 1, np.float32)[..., 0].astype(np.float32)
    else:
        raise ValueError(f"unsupported depth encoding {msg.encoding!r}")
    valid = np.isfinite(d) & (d > 0)
    return np.where(valid, d, 0.0).astype(np.float32), valid


class CompressedColorDecoder:
    """One decoder per camera topic: JPEG / PNG frames are independent; H.264 keeps codec state."""

    def __init__(self):
        self._h264 = None

    def __call__(self, msg) -> Optional[np.ndarray]:
        fmt = (msg.format or "").lower()
        data = bytes(msg.data)
        if "h264" in fmt or "h.264" in fmt:
            return self._decode_h264(data)
        import cv2
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"could not decode compressed image (format {msg.format!r})")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _decode_h264(self, data: bytes) -> Optional[np.ndarray]:
        import av
        if self._h264 is None:
            self._h264 = av.CodecContext.create("h264", "r")
        last = None
        # one message may hold several NAL units; keep the newest decoded picture
        for packet in self._h264.parse(data):
            for frame in self._h264.decode(packet):
                last = frame.to_ndarray(format="rgb24")
        return last

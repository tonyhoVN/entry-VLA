"""Image preprocessing shared by the SmolVLA skill client and server (numpy + OpenCV only, no scipy / torch, so the
server's ``smolvla`` env can import it)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

IMAGE_HW = (240, 320)                # export_pi05_skill_lerobot.py --image-hw (the SmolVLA training size)


def prepare_image(img: np.ndarray, hw: Tuple[int, int] = IMAGE_HW, jpeg_quality: Optional[int] = 95) -> np.ndarray:
    """uint8 (H, W, 3) RGB -> float32 (3, h, w) in [0, 1]: optional JPEG round trip (the demos' HDF5 codec), then
    INTER_AREA resize to the training size (export_pi05_skill_lerobot.py --image-hw)."""
    import cv2
    img = np.ascontiguousarray(np.asarray(img, np.uint8))
    if jpeg_quality:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        img = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if img.shape[:2] != tuple(hw):
        img = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    return (img.astype(np.float32) / 255.0).transpose(2, 0, 1)

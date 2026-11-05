"""Video writer: H.264 through an ffmpeg pipe (quality set by CRF), or OpenCV's mp4v when no CRF is given.

Frames are BGR uint8 (OpenCV order), all of the size given at construction. The ffmpeg binary is the system one, else
imageio-ffmpeg's bundled one; with neither, a CRF raises instead of silently falling back to mp4v.
"""

from __future__ import annotations

import shutil
import subprocess
from typing import Optional, Tuple

import numpy as np


def ffmpeg_exe() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class VideoWriter:
    def __init__(self, path: str, fps: float, size: Tuple[int, int], crf: Optional[int] = None,
                 preset: str = "slow"):
        self.path, self.size, self.crf = path, (int(size[0]), int(size[1])), crf
        w, h = self.size
        if crf is None:
            import cv2
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, self.size)
            self.proc = None
            return
        if not 0 <= int(crf) <= 51:
            raise ValueError("crf in [0, 51] (lower = better; 18 is visually lossless)")
        if w % 2 or h % 2:
            raise ValueError(f"H.264 with yuv420p needs even frame sizes, got {w}x{h}")
        exe = ffmpeg_exe()
        if exe is None:
            raise RuntimeError("crf given but no ffmpeg found (system or imageio-ffmpeg)")
        self.cv = None
        self.proc = subprocess.Popen(
            [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(int(crf)),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
            stdin=subprocess.PIPE)

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[:2] != (self.size[1], self.size[0]):
            raise ValueError(f"frame {frame_bgr.shape[1]}x{frame_bgr.shape[0]} != writer size {self.size}")
        if self.proc is None:
            self.cv.write(frame_bgr)
        else:
            self.proc.stdin.write(np.ascontiguousarray(frame_bgr, np.uint8).tobytes())

    def release(self) -> None:
        if self.proc is None:
            self.cv.release()
            return
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}")

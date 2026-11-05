"""Deployment video helpers: H.264 writer, annotation scaling, HD scene-camera geometry (synthetic, no simulator)."""

import json
import os
import shutil

import numpy as np
import pytest

from entry_vla.sim.robotwin.hd_camera import intrinsics, look_at, sapien_to_cv
from entry_vla.utils.video_writer import VideoWriter, ffmpeg_exe


def test_look_at_and_opencv_projection_put_the_target_at_the_image_centre():
    eye, target = np.array([0.1, 0.7, 1.2]), np.array([0.0, -0.1, 0.74])
    T_WC = sapien_to_cv(look_at(eye, target))
    assert np.allclose(T_WC[:3, :3].T @ T_WC[:3, :3], np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(T_WC[:3, :3]), 1.0)
    K = intrinsics(1920, 1080, np.deg2rad(55))
    p_C = np.linalg.inv(T_WC) @ np.r_[target, 1.0]
    assert p_C[2] > 0                                        # in front of the camera (OpenCV z forward)
    uv = K @ (p_C[:3] / p_C[2])
    assert np.allclose(uv[:2], [960, 540], atol=1e-6)
    up = np.linalg.inv(T_WC) @ np.r_[target + [0, 0, 0.1], 1.0]   # a point above the target is higher in the image
    assert (K @ (up[:3] / up[2]))[1] < 540


def test_video_writer_rejects_bad_settings(tmp_path):
    with pytest.raises(ValueError):
        VideoWriter(str(tmp_path / "a.mp4"), 16.0, (64, 64), crf=60)
    if ffmpeg_exe() is not None:
        with pytest.raises(ValueError):
            VideoWriter(str(tmp_path / "b.mp4"), 16.0, (65, 64), crf=18)


@pytest.mark.skipif(ffmpeg_exe() is None, reason="no ffmpeg")
def test_h264_writer_round_trip(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = str(tmp_path / "v.mp4")
    w = VideoWriter(path, 16.0, (128, 96), crf=18)
    for i in range(5):
        f = np.zeros((96, 128, 3), np.uint8)
        f[:, : 20 + 10 * i] = (0, 0, 255)
        w.write(f)
    with pytest.raises(ValueError):
        w.write(np.zeros((10, 10, 3), np.uint8))
    w.release()
    cap = cv2.VideoCapture(path)
    n, ok = 0, True
    while ok:
        ok, fr = cap.read()
        n += ok
    assert n == 5

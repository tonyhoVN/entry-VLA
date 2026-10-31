import numpy as np

from entry_vla.sim.robotwin.camera_pose import (camera_info, camera_info_to_xyz_rpy, forward_left_to_matrix,
                                                matrix_to_rpy, opencv_T_WC, rpy_to_matrix)

HEAD = {"name": "head_camera", "position": [-0.032, -0.45, 1.35], "forward": [0, 0.6, -0.8], "left": [-1, 0, 0]}


def test_head_camera_rpy_and_back():
    xyz, rpy = camera_info_to_xyz_rpy(HEAD)
    assert np.allclose(xyz, HEAD["position"])
    assert np.allclose(rpy, [0.0, np.rad2deg(np.arcsin(0.8)), 90.0], atol=1e-9)   # looks +y, tilted 53.13 deg down
    e = camera_info("head_camera", xyz, rpy)
    assert e["position"] == HEAD["position"] and e["forward"] == [0.0, 0.6, -0.8] and e["left"] == [-1.0, 0.0, 0.0]


def test_rpy_roundtrip_and_sapien_frame():
    rng = np.random.default_rng(0)
    for _ in range(200):
        rpy = rng.uniform([-179, -89, -179], [179, 89, 179])
        R = rpy_to_matrix(rpy)
        assert np.allclose(matrix_to_rpy(R), rpy, atol=1e-8)
        assert np.allclose(forward_left_to_matrix(R[:, 0], R[:, 1]), R, atol=1e-12)
    assert np.allclose(rpy_to_matrix([0, 30, 0])[:, 0], [np.cos(np.pi / 6), 0, -0.5])   # pitch > 0 looks down


def test_opencv_axes():
    T = opencv_T_WC(HEAD["position"], camera_info_to_xyz_rpy(HEAD)[1])
    assert np.allclose(T[:3, 2], HEAD["forward"])                  # z = forward
    assert np.allclose(T[:3, 0], [1, 0, 0])                        # x = right = -left
    assert np.allclose(T[:3, 1], np.cross(T[:3, 2], T[:3, 0]))     # right-handed, y down
    assert T[2, 1] < 0

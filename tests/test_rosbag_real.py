"""Real-rosbag helpers (src/entry_vla/data/rosbag_real.py) on synthetic streams; no ROS, no bag."""

import os

import numpy as np
import pytest

from entry_vla.data import rosbag_real as rr

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_reorder_and_resampling():
    assert rr.reorder(["j2", "j1"], [2.0, 1.0], ["j1", "j2"]).tolist() == [1.0, 2.0]
    with pytest.raises(KeyError):
        rr.reorder(["j1"], [1.0], ["j1", "j3"])
    t = np.array([0.0, 1.0, 2.0])
    assert np.allclose(rr.interp_rows(t, np.array([[0.0], [2.0], [4.0]]), np.array([0.5, 1.5, 3.0]))[:, 0], [1, 3, 4])
    z = rr.zoh(t, np.array([10.0, 20.0, 30.0]), np.array([-1.0, 0.0, 0.9, 2.5]), default=-1)
    assert z.tolist() == [-1, 10, 10, 30]
    assert rr.nearest_index(t, np.array([0.4, 0.6, 5.0])).tolist() == [0, 1, 2]


def test_debounce_drops_blips_only():
    t = np.arange(10) * 0.02                       # 50 Hz Bool stream
    f = np.array([0, 1, 0, 0, 1, 1, 1, 1, 1, 0], bool)
    out, dropped = rr.debounce(t, f, 0.05)
    assert out.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 0]     # 20 ms blip removed, 100 ms run kept
    assert len(dropped) == 1 and dropped[0][0] == pytest.approx(0.02)
    assert rr.true_runs(out) == [(4, 8)]


def test_quaternion_xyzw():
    s = np.sqrt(0.5)
    R = rr.quat_xyzw_matrix([0, 0, s, s])          # +90 deg about z, ROS order (x, y, z, w)
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])


def test_duo_fk_tcp_offset_from_flange():
    urdf = os.path.join(REPO, "configs", "robots", "prismatic_fr3_duo_soft.urdf")
    kin = rr.DuoKinematics(urdf)
    ready = [0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4]
    L = kin.fk({"left": ready, "right": ready}, {"left": [0.04, 0.04], "right": [0.04, 0.04]})
    for arm in rr.ARMS:
        # TCP = flange (link8) + 0.195 m along the flange z axis (soft pads)
        T8, Tt = L[f"{arm}_fr3_link8"], L[f"{arm}_fr3_hand_tcp"]
        assert np.allclose(Tt[:3, 3], T8[:3, 3] + 0.195 * T8[:3, 2], atol=1e-6)
    # mirrored mount: the two arms' TCPs differ in y (rail axis), not in x
    assert abs(L["left_fr3_hand_tcp"][1, 3] - L["right_fr3_hand_tcp"][1, 3]) > 0.1

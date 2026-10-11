"""Offline checks of the DualRLBench duo layout (URDF parsing, mounts, limits); no simulator."""

import numpy as np
import pytest

from entry_vla.geometry.rotations import rot_x
from entry_vla.sim.dual_rlbench.environment import RLBENCH_PANDA_Q_OFFSET, dh_to_sim, sim_to_dh
from entry_vla.sim.dual_rlbench.layout import DEFAULT_URDF, DuoFrankaLayout, base_box_and_rail


@pytest.fixture(scope="module")
def layout():
    return DuoFrankaLayout.from_urdf(DEFAULT_URDF, rail_xyz=(-0.4, 0.0, 0.767))


def test_mounts_match_urdf(layout):
    np.testing.assert_allclose(layout.T_W_base()[:3, 3], [-0.4, 0.0, 0.847])
    for arm, sign in (("right", 1.0), ("left", -1.0)):
        T = layout.T_W_link0(arm)
        np.testing.assert_allclose(T[:3, 3], [-0.4, -0.1 * sign, 0.847 + 0.0333333], atol=1e-7)
        np.testing.assert_allclose(T[:3, :3], rot_x(sign * np.pi / 4), atol=1e-9)
    # right base tilts its z-axis toward -y (outward), left toward +y
    assert layout.T_W_link0("right")[1, 2] < 0 < layout.T_W_link0("left")[1, 2]


def test_slider_moves_base_along_rail_y():
    lay = DuoFrankaLayout.from_urdf(DEFAULT_URDF, rail_xyz=(0, 0, 0), slider=0.2)
    np.testing.assert_allclose(lay.T_W_base()[:3, 3], [0, 0.2, 0.08])
    with pytest.raises(ValueError):
        DuoFrankaLayout.from_urdf(DEFAULT_URDF, slider=0.6)


def test_fr3_limits_and_tcp(layout):
    lo, hi = layout.q_limits("right")
    np.testing.assert_allclose(lo[[3, 5]], [-3.077, 0.4398])
    np.testing.assert_allclose(hi[[3, 5]], [-0.1169, 4.6216])
    T = layout.T_flange_tcp("right")
    np.testing.assert_allclose(T[:3, 3], [0, 0, 0.1034], atol=1e-9)


def test_home_ik_within_limits(layout):
    for arm, p in (("right", (-0.05, -0.25, 1.15)), ("left", (-0.05, 0.25, 1.15))):
        q = layout.home_q(arm, p)
        model = layout.arm_model(arm)
        assert model.within_limits(q)
        T = model.fk(q)
        np.testing.assert_allclose(T[:3, 3], p, atol=1e-3)
        assert T[2, 2] < -0.999   # gripper z points down


def test_unreachable_home_raises(layout):
    with pytest.raises(ValueError):
        layout.home_q("right", (1.5, -0.25, 1.15))


def test_sim_dh_offset_round_trip():
    q = np.linspace(-1, 1, 7)
    np.testing.assert_allclose(sim_to_dh(dh_to_sim(q)), q)
    assert np.count_nonzero(RLBENCH_PANDA_Q_OFFSET) == 1 and RLBENCH_PANDA_Q_OFFSET[3] > 0


def test_base_geometry(layout):
    g = {x["name"]: x for x in base_box_and_rail(layout)}
    np.testing.assert_allclose(g["duo_rail_link"]["T_W"][:3, 1], [0, 0, 1], atol=1e-9)  # cylinder z along rail y
    np.testing.assert_allclose(g["duo_rail_link"]["T_W"][:3, 2], [0, -1, 0], atol=1e-9)

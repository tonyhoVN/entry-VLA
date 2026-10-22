"""Offline checks of the DualRLBench duo layout (URDF parsing, mounts, limits); no simulator."""

import os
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


def test_wrist_camera_extrinsics(layout):
    from entry_vla.geometry.transforms import invert_T, make_T
    from entry_vla.geometry.rotations import rot_z
    from entry_vla.sim.dual_rlbench.layout import T_CV_COPPELIA, WristCameraSpec, origin_T

    spec = WristCameraSpec(xyz=[0.0005, 0.082615, -0.152760], rpy=[-0.785398, 0.0, 3.141593])
    T_tcp_cam = origin_T(spec.xyz, spec.rpy)
    # matches the user-supplied OpenCV matrix
    np.testing.assert_allclose(T_tcp_cam[:3, :3], [[-1, 0, 0], [0, -0.707107, -0.707107], [0, -0.707107, 0.707107]],
                               atol=1e-5)
    T_fc = spec.T_flange_cam(layout, "right")
    np.testing.assert_allclose(T_fc, layout.T_flange_tcp("right") @ T_tcp_cam)
    # flange -> tcp is 0.1034 m along z, so the camera sits 0.1034 - 0.15276 m along flange z
    np.testing.assert_allclose(T_fc[2, 3], 0.1034 - 0.15276, atol=1e-9)
    # sensor pose relative to a tip that coincides with the flange: OpenCV frame rotated pi about z
    T_ts = spec.T_tip_sensor(layout, "right", np.eye(4))
    np.testing.assert_allclose(T_ts, T_fc @ make_T(rot_z(np.pi)), atol=1e-12)
    np.testing.assert_allclose(T_ts @ invert_T(T_CV_COPPELIA), T_fc, atol=1e-12)
    for parent, T in (("flange", np.eye(4)), ("hand", layout.joints["right_fr3_hand_joint"].T_parent_child)):
        s = WristCameraSpec(xyz=spec.xyz, rpy=spec.rpy, parent=parent)
        np.testing.assert_allclose(s.T_flange_cam(layout, "right"), T @ T_tcp_cam)
    with pytest.raises(ValueError):
        WristCameraSpec(xyz=spec.xyz, rpy=spec.rpy, parent="elbow").T_flange_cam(layout, "right")
    axes = {"x": [0, 1, 0], "y": [0, 0, -1], "z": [-1, 0, 0]}
    ee = WristCameraSpec(xyz=spec.xyz, rpy=spec.rpy, ee_axes_in_parent=axes)
    off = invert_T(layout.T_flange_tcp("right")) @ ee.T_flange_cam(layout, "right")   # camera in TCP frame
    np.testing.assert_allclose(off[:3, 3], [0.152760, 0.0005, -0.082615], atol=1e-9)  # 8.3 cm toward flange
    np.testing.assert_allclose(off[:3, 2], [-0.707107, 0, 0.707107], atol=1e-6)          # looks toward fingertips
    with pytest.raises(ValueError):
        WristCameraSpec(xyz=spec.xyz, rpy=spec.rpy,
                        ee_axes_in_parent={"x": [0, 1, 0], "y": [1, 0, 0], "z": [0, 0, 1]}).R_parent_ee()
    rolled = WristCameraSpec(xyz=spec.xyz, rpy=spec.rpy, ee_axes_in_parent=axes, optical_roll_deg=90.0)
    Ta, Tb = ee.T_flange_cam(layout, "right"), rolled.T_flange_cam(layout, "right")
    np.testing.assert_allclose(Tb[:3, 3], Ta[:3, 3])                 # same optical centre
    np.testing.assert_allclose(Tb[:3, 2], Ta[:3, 2], atol=1e-12)     # same viewing direction
    np.testing.assert_allclose(Tb[:3, 0], Ta[:3, 1], atol=1e-12)     # image x <- old image y


def test_wrist_camera_intrinsics():
    from entry_vla.sim.dual_rlbench.layout import WristCameraSpec

    s = WristCameraSpec(xyz=[0, 0, 0], rpy=[0, 0, 0], resolution=(640, 480), fx=616.67)
    assert abs(s.perspective_angle_deg() - np.degrees(2 * np.arctan(320 / 616.67))) < 1e-9
    np.testing.assert_allclose(s.K(), [[616.67, 0, 320], [0, 616.67, 240], [0, 0, 1]])
    # PyRep's K for this angle/resolution (vision_sensor.get_intrinsic_matrix, sign flipped) recovers fx, fy
    pa = np.radians(s.perspective_angle_deg())
    pa_y = 2 * np.arctan(np.tan(pa / 2) / (640 / 480))
    np.testing.assert_allclose([640 / (2 * np.tan(pa / 2)), 480 / (2 * np.tan(pa_y / 2))], [616.67, 616.67])


def test_paint_background_by_mask_id():
    from entry_vla.sim.dual_rlbench.environment import paint_background

    rgb = np.full((2, 3, 3), 7, np.uint8)
    ids = np.array([[5, 66, 70000], [5, 1, 66]])
    mask = np.stack([ids % 256, (ids // 256) % 256, ids // 65536], -1)
    out = paint_background(rgb, mask.astype(np.float64) / 255.0, [5, 70000])   # float mask as RLBench returns
    assert (out[ids == 5] == 255).all() and (out[ids == 70000] == 255).all()
    assert (out[(ids != 5) & (ids != 70000)] == 7).all() and (rgb == 7).all()   # input untouched
    np.testing.assert_array_equal(paint_background(rgb, mask.astype(np.uint8), [5, 70000]), out)


def test_wrist_camera_tool0_mount(layout):
    """User mount (2026-10-22): tool0 -> camera_color_optical, tool0 = fr3_hand rotated -90 deg about z."""
    import yaml
    from entry_vla.geometry.rotations import rot_z
    from entry_vla.geometry.transforms import invert_T, make_T
    from entry_vla.sim.dual_rlbench.layout import WristCameraSpec, origin_T

    with open(os.path.join(os.path.dirname(__file__), "..", "configs", "scene", "dual_rlbench.yaml")) as f:
        spec = WristCameraSpec(**yaml.safe_load(f)["wrist_camera"])
    for arm in ("right", "left"):
        T_hand = layout.joints[f"{arm}_fr3_hand_joint"].T_parent_child
        T_fc = spec.T_flange_cam(layout, arm)
        np.testing.assert_allclose(T_fc, T_hand @ make_T(rot_z(-np.pi / 2))
                                   @ origin_T([0.0005, 0.109028, 0.063277], [-0.785398, 0, 3.141593]), atol=1e-12)
        off = invert_T(layout.T_flange_tcp(arm)) @ T_fc                       # camera in the TCP frame
        np.testing.assert_allclose(off[:3, 3], [0.109028, -0.0005, 0.063277 - 0.1034], atol=1e-9)
        np.testing.assert_allclose(off[:3, 2], [-0.707107, 0, 0.707107], atol=1e-6)   # looks toward the fingertips

"""Offline tests for URDF kinematics and per-arm mask rendering (synthetic URDFs with primitive geometry, no meshes)."""

import os
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from entry_vla.geometry.urdf import Urdf, primitive_mesh  # noqa: E402
from entry_vla.perception.arm_masks import (ArmMaskRenderer, ArmTint, opengl_to_opencv, overlay,  # noqa: E402
                                            scale_K, tcp_residual)

# two "arms": a box on each side of the root, each on a revolute joint about z, plus a mimic joint
URDF = """<?xml version="1.0"?>
<robot name="toy">
  <link name="base"/>
  <link name="left_link1"><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>
  <link name="left_tip"><collision><origin xyz="0.2 0 0"/><geometry><sphere radius="0.02"/></geometry></collision></link>
  <link name="right_link1"><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
  <link name="right_finger"><visual><geometry><cylinder radius="0.01" length="0.05"/></geometry></visual></link>
  <joint name="left_j1" type="revolute"><parent link="base"/><child link="left_link1"/>
    <origin xyz="0 {ly} 0" rpy="0 0 0"/><axis xyz="0 0 1"/></joint>
  <joint name="left_tip_joint" type="fixed"><parent link="left_link1"/><child link="left_tip"/></joint>
  <joint name="right_j1" type="revolute"><parent link="base"/><child link="right_link1"/>
    <origin xyz="0 {ry} {rz}" rpy="0 0 0"/><axis xyz="0 0 1"/></joint>
  <joint name="right_f1" type="prismatic"><parent link="right_link1"/><child link="right_finger"/>
    <origin xyz="0 0 0"/><axis xyz="1 0 0"/><mimic joint="left_j1" multiplier="2" offset="0.1"/></joint>
</robot>
"""


def write(tmp_path, ly=0.15, ry=-0.15, rz=0.0):
    p = tmp_path / "toy.urdf"
    p.write_text(URDF.format(ly=ly, ry=ry, rz=rz))
    return Urdf(str(p))


def look_down(height=1.0):
    """OpenCV camera at (0, 0, height) looking down -z (image x = world x, image y = world -y)."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0, 0, height]
    return T


K = np.array([[200.0, 0, 99.5], [0, 200.0, 99.5], [0, 0, 1]])


def test_fk_revolute_fixed_and_mimic(tmp_path):
    u = write(tmp_path)
    T = u.fk({"left_j1": np.pi / 2})
    assert np.allclose(T["left_link1"][:3, 3], [0, 0.15, 0])
    # tip geometry sits 0.2 m along the rotated link x axis -> world +y
    tip = T["left_tip"] @ u.geometry("collision")[1].T_link_geom
    assert np.allclose(tip[:3, 3], [0, 0.35, 0], atol=1e-9)
    assert np.isclose(u.joint_values({"left_j1": 0.3})["right_f1"], 0.7)
    assert np.allclose(T["right_finger"][:3, 3], [2 * np.pi / 2 + 0.1, -0.15, 0])
    root = np.eye(4)
    root[:3, 3] = [1, 2, 3]
    assert np.allclose(u.fk({}, root)["left_link1"][:3, 3], [1, 2.15, 3])


def test_geometry_prefers_and_falls_back(tmp_path):
    u = write(tmp_path)
    links = [g.link for g in u.geometry("collision")]
    assert links == ["left_link1", "left_tip", "right_link1", "right_finger"]  # visual where no collision
    for kind, p in (("box", {"size": [1, 2, 3]}), ("cylinder", {"radius": 1, "length": 2}), ("sphere", {"radius": 1})):
        V, F = primitive_mesh(kind, p)
        assert F.max() < len(V) and len(F) > 0


def test_masks_land_on_the_right_side_and_nearer_arm_wins(tmp_path):
    u = write(tmp_path)
    r = ArmMaskRenderer(u, {1: "left_", 2: "right_"})
    lab, z = r.render(u.fk({}), K, look_down(), 200, 200)
    left_px, right_px = np.argwhere(lab == 1), np.argwhere(lab == 2)
    assert len(left_px) > 100 and len(right_px) > 100
    # world +y = image up: left arm (y = +0.15) above the right arm (y = -0.15)
    assert left_px[:, 0].mean() < 100 < right_px[:, 0].mean()
    assert np.isfinite(z[lab > 0]).all() and np.isinf(z[lab == 0]).all()
    # overlapping arms: right box raised toward the camera covers the left one where they overlap
    u2 = write(tmp_path, ly=0.0, ry=0.0, rz=0.3)
    lab2, _ = ArmMaskRenderer(u2, {1: "left_", 2: "right_"}).render(u2.fk({}), K, look_down(), 200, 200)
    assert lab2[100, 100] == 2


def test_depth_occlusion_and_behind_camera(tmp_path):
    u = write(tmp_path)
    r = ArmMaskRenderer(u, {1: "left_", 2: "right_"})
    wall = np.full((200, 200), 0.5, np.float32)  # scene 0.5 m from the camera, arms at ~0.95 m
    lab, _ = r.render(u.fk({}), K, look_down(), 200, 200, depth=wall)
    assert (lab == 0).all()
    lab, _ = r.render(u.fk({}), K, look_down(), 200, 200, depth=np.full((200, 200), np.nan, np.float32))
    assert (lab > 0).any()
    up = look_down()
    up[:3, :3] = np.diag([1.0, 1.0, 1.0])  # looking up, robot behind the camera
    assert (r.render(u.fk({}), K, up, 200, 200)[0] == 0).all()


def test_overlay_blends_only_masked_pixels():
    rgb = np.full((10, 10, 3), 100, np.uint8)
    lab = np.zeros((10, 10), np.uint8)
    lab[2:8, 2:8] = 1
    out = overlay(rgb, lab, {1: (255, 0, 255)}, alpha=0.5, outline=0)
    assert (out[0, 0] == 100).all() and np.allclose(out[5, 5], [177, 50, 177], atol=1)
    assert (overlay(rgb, lab, {1: (255, 0, 255)}, alpha=0.5, outline=1)[2, 2] == [255, 0, 255]).all()


def test_scale_K_and_opengl_conversion():
    p_C = np.array([0.1, -0.05, 1.0])
    u0 = K @ p_C / p_C[2]
    u1 = scale_K(K, 0.5) @ p_C / p_C[2]
    assert np.allclose((u0[:2] + 0.5) * 0.5 - 0.5, u1[:2])  # pixel-centre convention
    T_gl = np.eye(4)
    T_cv = opengl_to_opencv(T_gl)
    p_W = np.array([0, 0, -1.0, 1])  # in front of an OpenGL camera at the origin
    assert (np.linalg.inv(T_cv) @ p_W)[2] > 0


def test_arm_tint_joint_mapping_and_tcp_check(tmp_path):
    u = write(tmp_path)
    cfg = {"colors": {"left": [255, 0, 255], "right": [255, 210, 0]}, "color_names": {"left": "magenta", "right": "yellow"},
           "alpha": 0.35, "geometry": "collision",
           "toy": {"urdf": u.path, "groups": {"left": "left_", "right": "right_"}, "arm_joint": "{arm}_j{k}",
                   "joint_offsets": {1: 0.5}, "finger_joints": [], "tcp_check": {"link": "{arm}_link1", "offset": [0, 0, 0]}}}
    tint = ArmTint(cfg, "toy", np.eye(4))
    q = tint.joints({"left": [0.1], "right": [0.2]}, {})
    assert q == pytest.approx({"left_j1": 0.6, "right_j1": 0.7})
    img, lab = tint.apply(np.zeros((200, 200, 3), np.uint8), tint.fk(q), K, look_down())
    assert set(np.unique(lab)) == {0, 1, 2} and img[lab == 1].mean() > 0
    chk = tint.check([q, q], {"left": np.array([[0, 0.15, 0]] * 2)})
    assert chk["left"]["max_m"] < 1e-9
    assert tcp_residual(u, np.eye(4), [q], "left_link1", np.array([[0, 0.25, 0]]))["median_m"] == pytest.approx(0.1)


def test_arm_context_names_the_tint():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "robotwin"))
    from make_multiview_video import arm_context
    c = arm_context("the arm you annotate is on the left side", False, tint=("yellow", "magenta"))
    assert "tinted yellow" in c and "other arm magenta" in c and "not their grippers" in c
    assert "tinted" not in arm_context(None, True)


def test_untinted_links_occlude_but_get_no_label(tmp_path):
    # right box raised above the left one (nearer the camera), declared untinted like a hand / gripper
    u = write(tmp_path, ly=0.0, ry=0.0, rz=0.3)
    tinted, _ = ArmMaskRenderer(u, {1: "left_", 2: "right_"}).render(u.fk({}), K, look_down(), 200, 200)
    lab, z = ArmMaskRenderer(u, {1: "left_", 2: "right_"}, untinted=("right_",)).render(
        u.fk({}), K, look_down(), 200, 200)
    assert tinted[100, 100] == 2 and lab[100, 100] == 0  # covered by the untinted box: no left tint shows through
    assert 2 not in np.unique(lab) and 255 not in np.unique(lab)
    assert (lab == 1).sum() < (ArmMaskRenderer(u, {1: "left_"}).render(u.fk({}), K, look_down(), 200, 200)[0] == 1).sum()

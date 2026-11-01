"""Offline checks of the RoboTwin fr3-duo embodiment export (no SAPIEN / cuRobo)."""

import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from entry_vla.geometry.transforms import invert_T, make_T
from entry_vla.sim.dual_rlbench.layout import DEFAULT_URDF, DuoFrankaLayout, WristCameraSpec, parse_urdf_joints
from entry_vla.sim.robotwin import fr3_duo as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SPEC = WristCameraSpec(xyz=[0.0005, 0.109028, 0.063277], rpy=[-0.785398, 0.0, 3.141593], parent="hand",
                       ee_axes_in_parent={"x": [0, -1, 0], "y": [1, 0, 0], "z": [0, 0, 1]})   # tool0 mount


@pytest.fixture(scope="module")
def layout():
    return DuoFrankaLayout.from_urdf(DEFAULT_URDF, rail_xyz=(0.0, 0.0, 0.0))


@pytest.fixture(scope="module")
def built(layout, tmp_path_factory):
    text, meshes, _ = F.build_urdf(DEFAULT_URDF, layout, SPEC, slider=0.0)
    p = tmp_path_factory.mktemp("rt") / "fr3_duo.urdf"
    p.write_text(text)
    return text, meshes, parse_urdf_joints(str(p))


def chain(joints, child):
    """Root -> ``child`` transform by walking parents in the parsed URDF."""
    by_child = {j.child: j for j in joints.values()}
    T = np.eye(4)
    while child in by_child:
        j = by_child[child]
        T = j.T_parent_child @ T
        child = j.parent
    assert child == F.ROOT_LINK
    return T


def test_urdf_rewrite(built):
    text, meshes, joints = built
    r = ET.fromstring(text)
    assert joints["base_slider_joint"].type == "fixed"
    np.testing.assert_allclose(joints["base_slider_joint"].T_parent_child[:3, 3], [0, 0, 0.08])
    assert not list(r.iter("mimic"))
    names = [m.get("filename") for m in r.iter("mesh")]
    assert names and all(n.startswith(F.MESH_DIR + "/") for n in names)
    assert all(not n.startswith("package://") for n in names)
    assert len(meshes) == len(set(meshes))


def test_slider_value_is_baked(layout):
    text, _, _ = F.build_urdf(DEFAULT_URDF, layout, None, slider=0.1)
    j = next(j for j in ET.fromstring(text).findall("joint") if j.get("name") == "base_slider_joint")
    np.testing.assert_allclose([float(v) for v in j.find("origin").get("xyz").split()], [0, 0.1, 0.08])


def test_fixed_chain_matches_layout(built, layout):
    _, _, joints = built
    for arm in ("left", "right"):
        np.testing.assert_allclose(chain(joints, f"{arm}_fr3_link0"), layout.T_W_link0(arm), atol=1e-9)


def test_camera_link_reproduces_opencv_extrinsics(built, layout):
    _, _, joints = built
    for arm in ("left", "right"):
        T_tcp_cam = joints[f"{arm}_hand_tcp_to_camera"].T_parent_child
        np.testing.assert_allclose(T_tcp_cam, F.T_tcp_camera_sapien(layout, arm, SPEC), atol=1e-7)
        T_flange_cv = layout.T_flange_tcp(arm) @ T_tcp_cam @ make_T(F.R_CV_SAPIEN.T)
        np.testing.assert_allclose(T_flange_cv, SPEC.T_flange_cam(layout, arm), atol=1e-7)
        R = T_tcp_cam[:3, :3]   # SAPIEN x (forward) = OpenCV z: looks toward the fingertips (+TCP z)
        np.testing.assert_allclose(R[:, 0], SPEC.T_flange_cam(layout, arm)[:3, 2] @ layout.T_flange_tcp(arm)[:3, :3],
                                   atol=1e-7)
        assert R[2, 0] > 0.5


def test_home_and_configs(built, layout):
    text, _, _ = built
    targets = {"left": [0.35, 0.25, 0.383], "right": [0.35, -0.25, 0.383]}
    q = F.home_q(layout, targets)
    for arm in ("left", "right"):
        np.testing.assert_allclose(layout.arm_model(arm).fk(q[arm])[:3, 3], targets[arm], atol=1e-3)
    with open(os.path.join(REPO, "configs/robotwin/fr3_duo.yaml")) as f:
        cfg = yaml.safe_load(f)
    emb = F.embodiment_config(cfg, q)
    cur = {a: F.curobo_config(a, q[a], "s.yml", "u.urdf") for a in ("left", "right")}
    F.check_names(text, emb, cur)
    assert emb["dual_arm"] is True and len(emb["robot_pose"][0]) == 7
    for a in ("left", "right"):
        k = cur[a]["robot_cfg"]["kinematics"]
        assert k["base_link"] == F.ROOT_LINK and cur[a]["planner"]["frame_bias"] == [0.0, 0.0, 0.0]
        assert k["cspace"]["retract_config"][:7] == q[a] and len(k["cspace"]["joint_names"]) == 9
    bad = dict(emb, move_group=["left_fr3_hand", "nope"])
    with pytest.raises(ValueError):
        F.check_names(text, bad, cur)


def test_collision_spheres_rename_and_finger_flip():
    panda = {"collision_spheres": {"panda_link0": [{"center": [0, 0, 0.05], "radius": 0.08}],
                                   "panda_rightfinger": [{"center": [0.001, -0.01, 0.043], "radius": 0.011}]}}
    out = F.collision_spheres(panda, "right")["collision_spheres"]
    assert set(out) == {"right_fr3_link0", "right_fr3_rightfinger"}
    np.testing.assert_allclose(out["right_fr3_rightfinger"][0]["center"], [-0.001, 0.01, 0.043])
    np.testing.assert_allclose(out["right_fr3_link0"][0]["center"], [0, 0, 0.05])


def test_camera_type_and_assets_path():
    e = F.camera_type_entry(SPEC)
    assert (e["w"], e["h"]) == (640, 480)
    assert abs(e["fovy"] - np.degrees(2 * np.arctan(240 / 616.67))) < 1e-9
    assert F.substitute_assets_path("${ASSETS_PATH}/a $ASSETS_PATH/b", "/r") == "/r/a /r/b"


def test_srdf_keeps_only_existing_pairs(tmp_path):
    src = tmp_path / "x.srdf"
    src.write_text('<robot name="x"><group name="g"><joint name="base_slider_joint"/></group>'
                   '<disable_collisions link1="a" link2="b" reason="Adjacent"/>'
                   '<disable_collisions link1="a" link2="zz" reason="Never"/></robot>')
    r = ET.fromstring(F.clean_srdf(str(src), ["a", "b"]))
    assert [(d.get("link1"), d.get("link2")) for d in r] == [("a", "b")]
    assert not r.findall("group")


def test_xyz_rpy_round_trip():
    from entry_vla.sim.dual_rlbench.layout import origin_T
    from scipy.spatial.transform import Rotation
    T = make_T(Rotation.from_rotvec([0.3, -1.1, 0.7]).as_matrix(), [0.1, -0.2, 0.3])
    xyz, rpy = F.T_to_xyz_rpy(T)
    np.testing.assert_allclose(origin_T(xyz, rpy), T, atol=1e-12)
    np.testing.assert_allclose(invert_T(T) @ T, np.eye(4), atol=1e-12)


def test_soft_gripper_variant():
    """fr3-duo-soft: same hand home pose and camera as fr3-duo; red soft fingers; meshes of both packages."""
    with open(os.path.join(REPO, "configs/robotwin/fr3_duo_soft.yaml")) as f:
        cfg = yaml.safe_load(f)
    soft = DuoFrankaLayout.from_urdf(os.path.join(REPO, cfg["urdf"]), rail_xyz=(0.0, 0.0, 0.0))
    base = DuoFrankaLayout.from_urdf(DEFAULT_URDF, rail_xyz=(0.0, 0.0, 0.0))
    np.testing.assert_allclose(soft.T_flange_tcp("left")[:3, 3], [0, 0, 0.195], atol=1e-9)
    q_soft = F.home_q(soft, cfg["home_tcp_root"])
    q_base = F.home_q(base, {"left": [0.35, 0.25, 0.383], "right": [0.35, -0.25, 0.383]})
    for a in ("left", "right"):
        T_hand_s = soft.arm_model(a).fk(q_soft[a]) @ invert_T(soft.joints[f"{a}_fr3_hand_tcp_joint"].T_parent_child)
        T_hand_b = base.arm_model(a).fk(q_base[a]) @ invert_T(base.joints[f"{a}_fr3_hand_tcp_joint"].T_parent_child)
        np.testing.assert_allclose(T_hand_s, T_hand_b, atol=2e-3)
        np.testing.assert_allclose(soft.T_flange_tcp(a) @ F.T_tcp_camera_sapien(soft, a, SPEC),
                                   base.T_flange_tcp(a) @ F.T_tcp_camera_sapien(base, a, SPEC), atol=1e-9)
    text, meshes, rescaled = F.build_urdf(os.path.join(REPO, cfg["urdf"]), soft, SPEC, packages=list(cfg["mesh_roots"]) +
                                ["franka_description"], link_colors=cfg["link_colors"],
                                merge_collision_into_parent=cfg["merge_collision_into_parent"])
    r = ET.fromstring(text)
    assert {p for p, _ in meshes} == {"franka_description", "prismatic_fr3_duo_description"}
    assert F.mesh_dst("franka_description", "meshes/x.dae") == "meshes/meshes/x.dae"   # fr3-duo paths unchanged
    fingers = [l for l in r.findall("link") if l.get("name").endswith("_soft_finger")]
    assert len(fingers) == 4
    for l in fingers:
        assert l.find("visual/material/color").get("rgba").startswith("0.8 0.05 0.05")
        assert l.find("collision") is None                   # pad collision lives on the finger (hand contact)
    links = {l.get("name"): l for l in r.findall("link")}
    for f in ("left_fr3_leftfinger", "right_fr3_rightfinger"):
        pads = [c for c in links[f].findall("collision") if c.find("geometry/mesh") is not None]
        assert len(pads) == 1 and pads[0].find("origin").get("xyz").startswith("0.0129 0 0.0265")
    for c in r.iter("collision"):        # mplib needs unit-scale collision meshes
        for m in c.iter("mesh"):
            assert m.get("scale") in (None, "1 1 1"), m.get("filename")
    assert rescaled and all(src == ("prismatic_fr3_duo_description", "meshes/mount_gripper.stl")
                            and scale == (0.001,) * 3 for src, scale in rescaled.values())
    with pytest.raises(ValueError):
        F.build_urdf(os.path.join(REPO, cfg["urdf"]), soft, None)   # prismatic_fr3_duo_description not allowed
    with pytest.raises(ValueError):                                   # not a fixed child link
        F.build_urdf(os.path.join(REPO, cfg["urdf"]), soft, None, packages=list(cfg["mesh_roots"]) +
                     ["franka_description"], merge_collision_into_parent=["left_fr3_leftfinger"])
    emb = F.embodiment_config(cfg, q_soft)
    assert abs(emb["gripper_bias"] - (0.08 + 0.195 - 0.1034)) < 1e-9
    assert {l.get("name") for l in fingers} == set(emb["fix_gripper_name"])
    assert "fix_gripper_name" not in F.embodiment_config(dict(cfg, fix_gripper_name=None), q_soft)
    sph = F.collision_spheres({"collision_spheres": {"panda_hand": [], "panda_leftfinger": [],
                                                     "panda_rightfinger": []}}, "left", cfg["extra_spheres"])
    sph = sph["collision_spheres"]
    assert len(sph["left_fr3_leftfinger"]) == len(sph["left_fr3_rightfinger"]) == 5 and len(sph["left_fr3_hand"]) == 3
    tip = max(s["center"][2] + s["radius"] for s in sph["left_fr3_leftfinger"])
    assert 0.0584 + tip >= 0.0584 + 0.1499 - 1e-9   # spheres reach the pad tip (0.208 m below the hand)


def test_soft_gripper_head_camera_from_gui():
    """fr3-duo-soft head camera = the pose saved with scripts/robotwin/head_camera_gui.py: xyz, rpy (0, 64, 90) deg."""
    from entry_vla.sim.robotwin.camera_pose import camera_info_to_xyz_rpy
    with open(os.path.join(REPO, "configs/robotwin/fr3_duo_soft.yaml")) as f:
        head = yaml.safe_load(f)["static_camera_list"][0]
    xyz, rpy = camera_info_to_xyz_rpy(head)
    np.testing.assert_allclose(xyz, [-0.03, -0.45, 1.6])
    np.testing.assert_allclose(rpy, [0.0, 64.0, 90.0], atol=0.01)


def test_soft_gripper_camera_types():
    """fr3-duo-soft: head D435 and wrist D405, both 640 x 480; config types override the calibrated wrist spec."""
    with open(os.path.join(REPO, "configs/robotwin/fr3_duo_soft.yaml")) as f:
        cfg = yaml.safe_load(f)
    t = F.camera_types(cfg, SPEC)
    head, wrist = t[cfg["head_camera_type"]], t[cfg["wrist_camera_type"]]
    assert (head["w"], head["h"]) == (wrist["w"], wrist["h"]) == (640, 480)
    assert abs(head["fovy"] - np.degrees(2 * np.arctan(240 / 616.67))) < 1e-9
    assert abs(wrist["fovy"] - np.degrees(2 * np.arctan(240 / 390.0))) < 1e-9
    assert F.camera_types({"wrist_camera_type": "W"}, SPEC) == {"W": F.camera_type_entry(SPEC)}   # fr3-duo
    with pytest.raises(ValueError):
        F.camera_type_from_fx(640, 480, 0.0)


def test_write_scaled_stl(tmp_path):
    n = 2
    v = np.arange(n * 9, dtype=np.float32).reshape(n, 3, 3)
    rec = np.zeros(n, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"], rec["n"] = v, [0, 0, 1]
    src, dst = tmp_path / "a.stl", tmp_path / "b.stl"
    src.write_bytes(b"\0" * 80 + n.to_bytes(4, "little") + rec.tobytes())
    F.write_scaled_stl(str(src), str(dst), (0.001, 0.001, 0.001))
    out = np.frombuffer(dst.read_bytes()[84:], dtype=rec.dtype)
    np.testing.assert_allclose(out["v"], v * 0.001, rtol=1e-6)
    np.testing.assert_array_equal(out["n"], rec["n"])
    with pytest.raises(ValueError):
        F.write_scaled_stl(str(src), str(dst), (0.001, -0.001, 0.001))

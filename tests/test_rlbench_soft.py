"""Offline checks of the soft-gripper single-arm RLBench scene (no simulator)."""

import os
import struct

import numpy as np
import pytest
import yaml

from entry_vla.sim.dual_rlbench.layout import DuoFrankaLayout, WristCameraSpec
from entry_vla.sim.rlbench_soft import (REPO, SingleArmKinematics, T_flange_wrist_cam, hull, perspective_angle_deg,
                                        read_stl, single_arm_urdf, static_camera_T_W_sensor, wrist_spec)

SINGLE = os.path.join(REPO, "configs/robots/fr3_soft_single.urdf")
CFG = os.path.join(REPO, "configs/scene/rlbench_single_soft.yaml")


def test_single_arm_urdf_is_the_right_arm():
    root = single_arm_urdf(os.path.join(REPO, "configs/robots/prismatic_fr3_duo_soft.urdf")).getroot()
    links = {l.get("name") for l in root.findall("link")}
    assert {"fr3_link0", "fr3_hand", "fr3_hand_tcp", "d405", "camera_mount", "fr3_leftfinger_soft_finger"} <= links
    assert not any(n.startswith(("right_", "left_")) or "${" in n for n in links)
    assert "base_link" not in links and "rail_link" not in links


def test_checked_in_urdf_kinematics():
    kin = SingleArmKinematics(SINGLE)
    T = kin.T_flange("fr3_hand_tcp")
    assert np.allclose(T[:3, 3], [0, 0, 0.195])
    # finger frame: hand + 0.0584 m, opening along the hand's y
    a = kin.T_flange_finger("fr3_finger_joint1", 0.04)[:3, 3]
    b = kin.T_flange_finger("fr3_finger_joint2", 0.04)[:3, 3]
    assert np.isclose(a[2], 0.0584) and np.isclose(np.linalg.norm(a - b), 0.08)


def test_wrist_camera_matches_dual_rlbench_mount():
    cfg = yaml.safe_load(open(CFG))
    cfg["_urdf"] = SINGLE
    ours = T_flange_wrist_cam(wrist_spec(cfg), SingleArmKinematics(SINGLE))
    dual = yaml.safe_load(open(os.path.join(REPO, "configs/scene/dual_rlbench.yaml")))["wrist_camera"]
    ref = WristCameraSpec(**dual).T_flange_cam(DuoFrankaLayout.from_urdf(), "right")
    assert np.allclose(ours, ref, atol=1e-9)
    assert wrist_spec(cfg).fx == 390.0 and tuple(wrist_spec(cfg).resolution) == (640, 480)


def test_static_camera_looks_at_target():
    T = static_camera_T_W_sensor({"eye": [-0.45, 0.35, 2.05], "target": [0.35, 0.0, 0.75]})
    d = np.array([0.35, 0.0, 0.75]) - np.array([-0.45, 0.35, 2.05])
    assert np.allclose(T[:3, 2], d / np.linalg.norm(d))          # CoppeliaSim sensor looks along +z
    assert T[2, 1] > 0                                           # sensor y (image up) has world +z
    assert np.isclose(perspective_angle_deg(640, 480, 616.67), 54.86, atol=0.01)


def test_read_stl_and_hull(tmp_path):
    cube = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    tris = [cube[[0, 1, 3]], cube[[0, 3, 2]], cube[[4, 6, 7]], cube[[4, 7, 5]], cube[[0, 4, 5]], cube[[0, 5, 1]],
            cube[[2, 3, 7]], cube[[2, 7, 6]], cube[[0, 2, 6]], cube[[0, 6, 4]], cube[[1, 5, 7]], cube[[1, 7, 3]]]
    p = tmp_path / "cube.stl"
    with open(p, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            f.write(struct.pack("<12fH", 0, 0, 0, *t.flatten(), 0))
    t = read_stl(str(p))
    assert t.shape == (12, 3, 3)
    v, f = hull(t.reshape(-1, 3))
    assert len(v) == 8 and len(f) == 12
    c = v.mean(0)
    assert all(np.dot(np.cross(v[b] - v[a], v[d] - v[a]), v[a] - c) > 0 for a, b, d in f)


def test_config_lists_three_640x480_cameras():
    cfg = yaml.safe_load(open(CFG))
    assert set(cfg["cameras"]) == {"ego", "exo", "wrist"} and cfg["image_size"] == [640, 480]
    assert {c: cfg["cameras"][c]["model"] for c in cfg["cameras"]} == {"ego": "D435", "exo": "D435", "wrist": "D405"}

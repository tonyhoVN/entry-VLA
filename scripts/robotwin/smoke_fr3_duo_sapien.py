#!/usr/bin/env python3
"""User-run SAPIEN smoke check of the RoboTwin ``fr3-duo`` embodiment (RoboTwin env: sapien==3.0.0b1).

Loads assets/embodiments/fr3-duo/fr3_duo.urdf exactly as RoboTwin's Robot does (URDFLoader, fixed root,
root pose from config.yml), sets the homestate, holds it with joint drives for --steps physics steps, and checks:
  1. SAPIEN link poses == the repo's URDF/DH forward kinematics (hand_tcp per arm), before and after stepping.
  2. RoboTwin's TCP formula (robot.py _trans_endpose: ee_joint.global_pose @ global_trans_matrix @ delta_matrix,
     + gripper_bias along x) points along the hand approach axis (hand z) and lies gripper_bias from the hand origin.
  3. left/right_camera link poses (the wrist cameras RoboTwin mounts) == hand_tcp * fixed camera joint.
--render writes head/left/right camera PNGs (needs a Vulkan-capable GPU). No planner, no task, no data.

  cd <RoboTwin root> && python <entryVLA>/scripts/robotwin/smoke_fr3_duo_sapien.py --robotwin-root . --render --out /tmp/fr3duo_smoke
"""

import argparse
import json
import os
import sys

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))


def pose_T(pose):
    from scipy.spatial.transform import Rotation
    q = np.asarray(pose.q, dtype=np.float64)          # sapien: wxyz
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    T[:3, 3] = pose.p
    return T


def link_pose(robot, name):
    link = robot.find_link_by_name(name)
    return link.get_entity_pose() if hasattr(link, "get_entity_pose") else link.get_pose()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robotwin-root", required=True)
    ap.add_argument("--embodiment", default="fr3-duo")
    ap.add_argument("--steps", type=int, default=5, help="physics steps holding the homestate (<= 50)")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--rt", action="store_true",
                    help="RoboTwin's ray-tracing settings (envs/_base_task.py): shader rt, 32 spp, path depth 8")
    ap.add_argument("--denoiser", default="oidn", choices=["oidn", "none"], help="with --rt")
    ap.add_argument("--out", default="fr3duo_smoke")
    ap.add_argument("--tol", type=float, default=2e-3, help="position tolerance (m)")
    a = ap.parse_args()
    if not 0 <= a.steps <= 50:
        ap.error("--steps must be in [0, 50]")
    try:
        import sapien
    except ImportError:
        sys.exit("sapien not importable: run in the RoboTwin env (sapien==3.0.0b1, scripts/requirements.txt)")

    from entry_vla.sim.dual_rlbench.layout import DuoFrankaLayout, parse_urdf_joints

    d = os.path.join(os.path.abspath(a.robotwin_root), "assets", "embodiments", a.embodiment)
    with open(os.path.join(d, "config.yml")) as f:
        cfg = yaml.safe_load(f)
    urdf = os.path.join(d, cfg["urdf_path"])
    joints = parse_urdf_joints(urdf)
    with open(os.path.join(d, "build_report.json")) as f:   # the source URDF this embodiment was built from
        layout = DuoFrankaLayout.from_urdf(json.load(f)["source_urdf"], rail_xyz=(0, 0, 0))

    if a.rt:
        sapien.render.set_camera_shader_dir("rt")
        sapien.render.set_ray_tracing_samples_per_pixel(32)
        sapien.render.set_ray_tracing_path_depth(8)
        sapien.render.set_ray_tracing_denoiser(a.denoiser)
    scene = sapien.Scene()
    scene.set_timestep(1 / 250)
    scene.add_ground(0)
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    robot = loader.load(urdf)
    rp = cfg["robot_pose"][0]
    robot.set_root_pose(sapien.Pose(rp[:3], rp[-4:]))
    T_W_root = pose_T(robot.get_root_pose())

    active = robot.get_active_joints()
    names = [j.get_name() for j in active]
    q = np.zeros(len(active))
    for arm_i, arm in enumerate(("left", "right")):
        for jn, v in zip(cfg["arm_joints_name"][arm_i], cfg["homestate"][arm_i]):
            q[names.index(jn)] = v
    robot.set_qpos(q)
    for j, v in zip(active, q):
        j.set_drive_property(stiffness=cfg["joint_stiffness"], damping=cfg["joint_damping"])
        j.set_drive_target(v)

    G, D = np.array(cfg["global_trans_matrix"], float), np.array(cfg["delta_matrix"], float)
    report = {"active_joints": names, "checks": {}}

    def check(tag):
        res = {}
        for arm_i, arm in enumerate(("left", "right")):
            q_arm = np.array([robot.get_qpos()[names.index(n)] for n in cfg["arm_joints_name"][arm_i]])
            T_fk = T_W_root @ layout.arm_model(arm).fk(q_arm)                       # repo FK of hand_tcp
            T_sap = pose_T(link_pose(robot, f"{arm}_fr3_hand_tcp"))
            T_hand = pose_T(link_pose(robot, f"{arm}_fr3_hand"))
            ee = robot.find_joint_by_name(cfg["ee_joints"][arm_i])
            T_ee = pose_T(ee.global_pose)
            R_tcp = T_ee[:3, :3] @ G @ D
            p_tcp = T_ee[:3, 3] + R_tcp @ np.array([cfg["gripper_bias"], 0, 0])
            T_cam = pose_T(link_pose(robot, f"{arm}_camera"))
            T_cam_exp = T_sap @ joints[f"{arm}_hand_tcp_to_camera"].T_parent_child
            res[arm] = {
                "hand_tcp_fk_pos_err_m": float(np.linalg.norm(T_fk[:3, 3] - T_sap[:3, 3])),
                "hand_tcp_fk_rot_err": float(np.abs(T_fk[:3, :3] - T_sap[:3, :3]).max()),
                "robotwin_tcp_x_dot_hand_z": float(R_tcp[:, 0] @ T_hand[:3, 2]),
                "robotwin_tcp_minus_hand_along_z_m": float((p_tcp - T_hand[:3, 3]) @ T_hand[:3, 2]),
                "robotwin_tcp_off_axis_m": float(np.linalg.norm(np.cross(p_tcp - T_hand[:3, 3], T_hand[:3, 2]))),
                "camera_link_pos_err_m": float(np.linalg.norm(T_cam[:3, 3] - T_cam_exp[:3, 3])),
                "camera_forward_world": T_cam[:3, 0].round(4).tolist(),
            }
        report["checks"][tag] = res
        return res

    check("set_qpos")
    for _ in range(a.steps):
        scene.step()
    last = check(f"after_{a.steps}_steps")
    ok = all(r["hand_tcp_fk_pos_err_m"] < a.tol and r["camera_link_pos_err_m"] < a.tol
             and r["robotwin_tcp_x_dot_hand_z"] > 0.999
             and abs(r["robotwin_tcp_minus_hand_along_z_m"] - cfg["gripper_bias"]) < a.tol
             and r["robotwin_tcp_off_axis_m"] < a.tol for r in last.values())
    report["ok"] = bool(ok)

    os.makedirs(a.out, exist_ok=True)
    if a.render:
        from PIL import Image
        cams_cfg = yaml.safe_load(open(os.path.join(a.robotwin_root, "env_cfg/task_config/_camera_config.yml")))
        scene.set_ambient_light([0.5, 0.5, 0.5])
        scene.add_directional_light([0, 0.5, -1], [0.8, 0.8, 0.8])
        shots = {}
        wc = cams_cfg.get("D435i_fr3duo", cams_cfg["D435"])
        for arm in ("left", "right"):
            c = scene.add_camera(f"{arm}_camera", wc["w"], wc["h"], np.deg2rad(wc["fovy"]), 0.01, 10)
            c.entity.set_pose(link_pose(robot, f"{arm}_camera"))
            shots[f"{arm}_camera"] = c
        h = cfg["static_camera_list"][0]
        fwd, left = np.array(h["forward"], float), np.array(h["left"], float)
        fwd, left = fwd / np.linalg.norm(fwd), left / np.linalg.norm(left)
        M = np.eye(4)
        M[:3, :3] = np.stack([fwd, left, np.cross(fwd, left)], 1)
        M[:3, 3] = h["position"]
        hc = cams_cfg["D435"]
        c = scene.add_camera("head_camera", hc["w"], hc["h"], np.deg2rad(hc["fovy"]), 0.01, 10)
        c.entity.set_pose(sapien.Pose(M))
        shots["head_camera"] = c
        scene.update_render()
        for n, c in shots.items():
            c.take_picture()
            rgba = (c.get_picture("Color") * 255).clip(0, 255).astype("uint8")
            Image.fromarray(rgba[..., :3]).save(os.path.join(a.out, f"{n}.png"))
            scene.update_render()   # same static scene again: ray-tracing noise differs per render
            c.take_picture()
            rgba2 = (c.get_picture("Color") * 255).clip(0, 255).astype("uint8")
            report.setdefault("render_noise", {})[n] = float(
                np.abs(rgba[..., :3].astype(np.float32) - rgba2[..., :3].astype(np.float32)).mean())
        report["render"] = {"rt": a.rt, "denoiser": a.denoiser if a.rt else None}
    with open(os.path.join(a.out, "smoke_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report["checks"][f"after_{a.steps}_steps"], indent=1))
    if "render_noise" in report:
        print("render", report["render"], "noise (mean |render1 - render2|, 0-255):",
              {k: round(v, 2) for k, v in report["render_noise"].items()})
    print("OK" if ok else "CHECK FAILED", "->", os.path.join(a.out, "smoke_report.json"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

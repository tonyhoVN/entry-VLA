#!/usr/bin/env python3
"""Make the RoboTwin embodiment ``fr3-duo-soft-realcam``: fr3-duo-soft placed like the real hardware.

The stock fr3-duo-soft scene and its data stay unchanged; this writes a separately named copy.
Two differences from fr3-duo-soft, both measured on the real robot:

1. Table height relative to the arms. The real table surface is ~5 cm below the origin of right_fr3_link0 (RANSAC
   plane of the /ego depth, frame 0 of run 20261123_222110, through the user's calibration: 0.057 m; table normal
   within 1 deg of the URDF's 45 deg arm roll). In fr3-duo-soft it is 0.128 m (link0 z 0.868, table 0.74).
   RoboTwin's table (0.74) is also hard-coded in cuRobo's collision world as ``0.74 - robot_z`` (planner.py), so
   the robot root is LOWERED instead of raising the table: table, objects, success checks and cuRobo all stay
   consistent and no task code changes.
2. Egocentric (head) camera. Pose = T_W_link0 @ T_base_ego, with T_base_ego from the user's hand-eye calibration
   (camera_ws/src/camera_calibration/results/calibration.yaml, base = right_fr3_link0, ego = color optical frame,
   OpenCV axes). Optics: a new camera type with the real colour stream's focal length (606.2 px at 640 x 480;
   RoboTwin cameras are centred pinholes, so the real principal-point offset of 5.6 / -0.3 px is dropped).

World <-> robot: rail_link moves from z 0.755 to 0.755 - dz. Policies or entry models trained on this variant need
ros_deploy frames.robotwin_rail_xyz [0, -0.475, 0.755 - dz] (printed below) in the deploy config.

Writes <robotwin_root>/assets/embodiments/<name>/ (copy of --src with config.yml and the resolved cuRobo paths
edited), registers <name> in env_cfg/task_config/_embodiment_config.yml and the camera type in _camera_config.yml,
and writes env_cfg/task_config/demo_robodojo_<tag>.yml (copy of demo_robodojo_fr3duo_soft.yml with the new
embodiment and head camera). No simulator. Run in any env with numpy + pyyaml, from the entry-VLA root:
  python scripts/robotwin/make_realcam_embodiment.py --robotwin-root ext/RoboTwin \\
      --calibration configs/robots/real_camera_calibration_20261023.yaml
  ... --dry-run     # print the computed pose and files; write nothing
Then render it: scripts/robotwin/render_scene_hd.py --task place_mug_cardbox --task-config demo_robodojo_<tag>
"""

import argparse
import os
import shutil
import sys

import numpy as np
import yaml

# URDF chain rail_link -> right_fr3_link0 (configs/robots/prismatic_fr3_duo_soft.urdf):
#   base_slider_joint  rail_link -> base_link        xyz (0, 0, 0.08), slider fixed at 0 in the RoboTwin build
#   right_base_joint   base_link -> right_fr3_link0  xyz (0, -0.1, 0.0333333), rpy (pi/4, 0, 0)
SLIDER_Z = 0.08
RIGHT_LINK0_XYZ = (0.0, -0.1, 0.0333333)
RIGHT_LINK0_ROLL = np.pi / 4
TABLE_Z = 0.74                     # RoboTwin create_table_and_wall default (table_z_bias 0)
# real colour stream of /ego (camera_info of run 20261123_222110): fx 606.31, fy 606.13 at 640 x 480
REAL_EGO_F_PX, REAL_EGO_W, REAL_EGO_H = 606.2, 640, 480


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def compute(robot_pose, T_base_ego, table_below_link0):
    """-> (new robot_pose, static camera entry, info). robot_pose = [x, y, z, qw, qx, qy, qz] of rail_link in W."""
    # 1) rail_link -> right_fr3_link0 from the URDF chain (slider at 0)
    T_rail_link0 = make_T(np.eye(3), [0, 0, SLIDER_Z]) @ make_T(rot_x(RIGHT_LINK0_ROLL), RIGHT_LINK0_XYZ)
    # 2) lower the root so that link0's origin is `table_below_link0` above the table. The root is only yawed
    #    (quaternion wxyz about z), so a world-z shift of the root shifts link0 by the same amount.
    R_W_rail = quat_wxyz_to_R(robot_pose[3:])
    z_link0_old = robot_pose[2] + (R_W_rail @ T_rail_link0[:3, 3])[2]
    dz = z_link0_old - (TABLE_Z + table_below_link0)
    new_pose = [float(v) for v in robot_pose]           # plain floats: yaml.safe_dump rejects numpy scalars
    new_pose[2] = float(round(robot_pose[2] - dz, 6))
    T_W_rail = make_T(R_W_rail, new_pose[:3])
    # 3) camera: W <- rail <- link0 <- ego (OpenCV optical frame: x right, y down, z forward)
    T_W_ego = T_W_rail @ T_rail_link0 @ T_base_ego
    R = T_W_ego[:3, :3]
    # 4) RoboTwin static camera entry: SAPIEN frame x = forward (= optical z), y = left (= -optical x)
    entry = {"name": "head_camera", "position": [round(float(v), 4) for v in T_W_ego[:3, 3]],
             "forward": [round(float(v), 4) for v in R[:, 2]], "left": [round(float(v), 4) for v in -R[:, 0]]}
    info = {"dz_m": float(dz), "link0_z_old": float(z_link0_old), "link0_z_new": float(z_link0_old - dz),
            "camera_above_table_m": float(T_W_ego[2, 3] - TABLE_Z),
            "camera_pitch_down_deg": float(np.degrees(np.arcsin(-R[2, 2]))),
            "rail_xyz_new": new_pose[:3]}
    return new_pose, entry, info


def fovy_deg(f_px, h_px):
    return float(np.degrees(2 * np.arctan(h_px / 2 / f_px)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robotwin-root", required=True)
    ap.add_argument("--calibration", required=True, help="calibration.yaml with robots.right_fr3.cameras.ego.T_base_ego")
    ap.add_argument("--src", default="fr3-duo-soft", help="embodiment to copy")
    ap.add_argument("--name", default="fr3-duo-soft-realcam")
    ap.add_argument("--tag", default="fr3duo_soft_realcam", help="task config suffix: demo_robodojo_<tag>.yml")
    ap.add_argument("--src-task-config", default="demo_robodojo_fr3duo_soft")
    ap.add_argument("--camera-type", default="D435_ego_real")
    ap.add_argument("--table-below-link0", type=float, default=0.05, help="m, table surface below right_fr3_link0")
    ap.add_argument("--box-y-shift", type=float, default=0.05,
                    help="m, cardbox tasks: shift of the box sampling range toward world +y (away from the robots)")
    ap.add_argument("--no-obj-in-head-view", action="store_true",
                    help="cardbox tasks: do not force the object fully inside the head image (default: forced)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not 0.0 <= a.table_below_link0 <= 0.3:
        raise SystemExit("--table-below-link0 in [0, 0.3] m")
    if not -0.1 <= a.box_y_shift <= 0.15:
        raise SystemExit("--box-y-shift in [-0.1, 0.15] m")
    root = os.path.abspath(os.path.expanduser(a.robotwin_root))
    emb_dir = os.path.join(root, "assets", "embodiments")
    cfg_dir = os.path.join(root, "env_cfg", "task_config")
    src, dst = os.path.join(emb_dir, a.src), os.path.join(emb_dir, a.name)
    for p in (src, os.path.join(cfg_dir, a.src_task_config + ".yml")):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")

    cal = yaml.safe_load(open(os.path.expanduser(a.calibration)))
    T_be = np.asarray(cal["robots"]["right_fr3"]["cameras"]["ego"]["T_base_ego"], np.float64)
    emb = yaml.safe_load(open(os.path.join(src, "config.yml")))
    new_pose, entry, info = compute(emb["robot_pose"][0], T_be, a.table_below_link0)
    cam_type = {"fovy": fovy_deg(REAL_EGO_F_PX, REAL_EGO_H), "w": REAL_EGO_W, "h": REAL_EGO_H}
    print(f"robot_pose z {emb['robot_pose'][0][2]} -> {new_pose[2]} (lowered {info['dz_m'] * 100:.2f} cm); "
          f"right_fr3_link0 z {info['link0_z_old']:.4f} -> {info['link0_z_new']:.4f}, table {TABLE_Z}")
    print(f"head camera: {entry}  ({info['camera_above_table_m']:.3f} m above the table, "
          f"{info['camera_pitch_down_deg']:.1f} deg down)")
    print(f"camera type {a.camera_type}: {cam_type}")
    print(f"deploy config for models trained on this variant: frames.robotwin_rail_xyz {info['rail_xyz_new']}")
    if a.dry_run:
        print(f"dry run: would write {dst}, register {a.name} / {a.camera_type}, write demo_robodojo_{a.tag}.yml "
              f"(box_y_shift {a.box_y_shift}, obj_in_head_view {not a.no_obj_in_head_view})")
        return

    # 1) embodiment copy with the new root pose and head camera
    if a.name == a.src:
        raise SystemExit("--name must differ from --src (the stock embodiment is never edited)")
    if os.path.exists(dst):
        shutil.rmtree(dst)                       # a previous build of this generated variant
    shutil.copytree(src, dst)
    emb["robot_pose"] = [new_pose]
    emb["static_camera_list"] = [entry]
    with open(os.path.join(dst, "config.yml"), "w") as f:
        f.write(f"# generated by scripts/robotwin/make_realcam_embodiment.py from {a.src}: root lowered "
                f"{info['dz_m']:.4f} m, head camera from the real ego calibration\n")
        yaml.safe_dump(emb, f, sort_keys=False, default_flow_style=None)
    # cuRobo configs: resolved absolute paths point into the source folder -> the copy
    for fn in os.listdir(dst):
        if fn.startswith("curobo_") and fn.endswith(".yml"):
            p = os.path.join(dst, fn)
            s = open(p).read().replace(f"embodiments/{a.src}/", f"embodiments/{a.name}/")
            open(p, "w").write(s)
    # 2) register the embodiment and the camera type (append / replace one key; other entries untouched)
    for fn, key, val in (("_embodiment_config.yml", a.name, {"file_path": f"./assets/embodiments/{a.name}/"}),
                         ("_camera_config.yml", a.camera_type, cam_type)):
        p = os.path.join(cfg_dir, fn)
        d = yaml.safe_load(open(p)) or {}
        if d.get(key) != val:
            d[key] = val
            with open(p, "w") as f:
                yaml.safe_dump(d, f, sort_keys=False, default_flow_style=None)
    # 3) task config: same as the source one, new embodiment and head camera type
    tc = yaml.safe_load(open(os.path.join(cfg_dir, a.src_task_config + ".yml")))
    tc["embodiment"] = [a.name]
    tc["camera"]["head_camera_type"] = a.camera_type
    # box farther from the robots, as on the real table (read by place_cup_cardbox.setup_demo; other tasks ignore it)
    tc["box_y_shift"] = float(a.box_y_shift)          # also shifts the object (mug) range by the same amount
    # object position redrawn until the whole object projects inside the head image (place_cup_cardbox.load_actors)
    tc["obj_in_head_view"] = not a.no_obj_in_head_view
    out = os.path.join(cfg_dir, f"demo_robodojo_{a.tag}.yml")
    with open(out, "w") as f:
        yaml.safe_dump(tc, f, sort_keys=False, default_flow_style=None)
    print(f"wrote {dst}, {out}; registered {a.name} and {a.camera_type}")


if __name__ == "__main__":
    sys.exit(main())

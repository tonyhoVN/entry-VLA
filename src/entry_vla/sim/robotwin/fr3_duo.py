"""RoboTwin 2.0 embodiment for the prismatic_fr3_duo robot (one URDF, both arms, ``dual_arm: True``).

Pure geometry/IO, no SAPIEN: URDF rewrite (fixed slider, no mimic tags, relative mesh paths, wrist-camera links),
``config.yml``, per-arm cuRobo configs and collision spheres, cleaned SRDF. Field meanings follow RoboTwin
@ ea8b211 (``envs/robot/robot.py``, ``envs/robot/planner.py``, ``envs/camera/camera.py``):

* ``robot_pose``: root-link pose in world, ``[x, y, z, qw, qx, qy, qz]`` (sapien.Pose, wxyz).
* Wrist cameras are SAPIEN cameras placed at the pose of the links ``left_camera`` / ``right_camera``;
  SAPIEN camera frame: x forward, y left, z up.
* cuRobo goals are expressed in the root frame and only translated by ``planner.frame_bias``; with
  ``base_link`` = root the bias is zero and the tilted arm mounts stay in the fixed URDF chain.
"""

from __future__ import annotations

import copy
import os
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from ...geometry.transforms import invert_T, make_T
from ..dual_rlbench.layout import ARMS, DuoFrankaLayout, WristCameraSpec

EMBODIMENT_NAME = "fr3-duo"
ROOT_LINK = "rail_link"
# OpenCV optical frame -> SAPIEN camera frame (x forward = cv z, y left = -cv x, z up = -cv y).
R_CV_SAPIEN = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
PACKAGE_PREFIX = "package://"
# ROS package -> sub-folder of meshes/ ("" keeps the franka_description paths of the first fr3-duo build)
PACKAGE_DIRS = {"franka_description": ""}
MESH_DIR = "meshes"
# franka-panda cuRobo link names -> FR3 duo link names ("{a}" = arm prefix).
PANDA_LINK_MAP = {**{f"panda_link{i}": f"{{a}}_fr3_link{i}" for i in range(9)}, "panda_hand": "{a}_fr3_hand",
                  "panda_leftfinger": "{a}_fr3_leftfinger", "panda_rightfinger": "{a}_fr3_rightfinger",
                  "attached_object": "{a}_attached_object"}


def T_to_xyz_rpy(T: np.ndarray) -> Tuple[List[float], List[float]]:
    """Inverse of ``layout.origin_T``: URDF fixed-axis rpy (R = Rz Ry Rx)."""
    return T[:3, 3].tolist(), Rotation.from_matrix(T[:3, :3]).as_euler("xyz").tolist()


def _fmt(v: Sequence[float]) -> str:
    return " ".join(f"{x:.9g}" for x in v)


def T_tcp_camera_sapien(layout: DuoFrankaLayout, arm: str, spec: WristCameraSpec) -> np.ndarray:
    """SAPIEN wrist-camera pose in ``<arm>_fr3_hand_tcp`` (the parent link of ``<arm>_camera``)."""
    return invert_T(layout.T_flange_tcp(arm)) @ spec.T_flange_cam(layout, arm) @ make_T(R_CV_SAPIEN)


def mesh_dst(package: str, rel: str) -> str:
    """Embodiment-relative path of a ``package://<package>/<rel>`` mesh."""
    return "/".join(x for x in (MESH_DIR, PACKAGE_DIRS.get(package, package), rel) if x)


def build_urdf(src_urdf: str, layout: DuoFrankaLayout, spec: Optional[WristCameraSpec],
               slider: float = 0.0, packages: Sequence[str] = ("franka_description",),
               link_colors: Optional[Dict[str, Sequence[float]]] = None,
               merge_collision_into_parent: Sequence[str] = ()) -> Tuple[str, List[Tuple[str, str]]]:
    """Rewritten URDF text, the ``(package, relative path)`` of every mesh copied as is, and the unit-scale copies
    to write: ``{(package, new relative path): ((package, source relative path), scale)}`` (scaled collision STLs).

    ``link_colors``: link-name suffix -> rgba, given to visuals of those links that have no material.
    ``merge_collision_into_parent``: fixed-joint child links whose collision shapes move to the parent link (origin
    composed with the joint origin). SAPIEN only skips contacts between a parent and its direct child, so a pad
    fixed to a finger would otherwise collide with the hand and jam the finger."""
    tree = ET.parse(src_urdf)
    root = tree.getroot()
    root.set("name", "fr3_duo_robotwin")
    for j in root.findall("joint"):
        if j.get("name") == "base_slider_joint":   # always fixed (user); bake the value into the origin
            o = j.find("origin")
            xyz = np.array([float(v) for v in o.get("xyz").split()])
            axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            o.set("xyz", _fmt(xyz + slider * axis))
            j.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics", "safety_controller"):
                for e in j.findall(tag):
                    j.remove(e)
        for m in j.findall("mimic"):              # RoboTwin drives mimic joints itself (config gripper_name.mimic)
            j.remove(m)
    _merge_collisions(root, merge_collision_into_parent)
    meshes, rescaled = [], {}
    collision_meshes = {id(m) for c in root.iter("collision") for m in c.iter("mesh")}
    for m in root.iter("mesh"):
        fn = m.get("filename")
        pkg, _, rel = fn[len(PACKAGE_PREFIX):].partition("/")
        if not fn.startswith(PACKAGE_PREFIX) or pkg not in packages:
            raise ValueError(f"unexpected mesh path {fn} (packages: {list(packages)})")
        scale = tuple(float(v) for v in m.get("scale", "1 1 1").split())
        if id(m) in collision_meshes and not np.allclose(scale, 1.0):
            # mplib (RoboTwin's TOPP planner) rejects scaled collision meshes: use a unit-scale copy
            if not rel.lower().endswith(".stl"):
                raise ValueError(f"scaled collision mesh {fn}: only STL can be rescaled")
            unit = (pkg, f"{rel[:-4]}_scaled_{'_'.join(f'{s:g}' for s in scale)}.stl")
            rescaled[unit] = ((pkg, rel), scale)
            m.set("filename", mesh_dst(*unit))
            del m.attrib["scale"]
            continue
        meshes.append((pkg, rel))
        m.set("filename", mesh_dst(pkg, rel))
    for link in root.findall("link"):
        rgba = next((c for suf, c in (link_colors or {}).items() if link.get("name").endswith(suf)), None)
        for v in link.findall("visual") if rgba is not None else []:
            if v.find("material") is None:
                mat = ET.SubElement(v, "material", name=f"{link.get('name')}_color")
                ET.SubElement(mat, "color", rgba=_fmt(rgba))
    if spec is not None:
        for arm in ARMS:
            ET.SubElement(root, "link", name=f"{arm}_camera")
            j = ET.SubElement(root, "joint", name=f"{arm}_hand_tcp_to_camera", type="fixed")
            ET.SubElement(j, "parent", link=f"{arm}_fr3_hand_tcp")
            ET.SubElement(j, "child", link=f"{arm}_camera")
            xyz, rpy = T_to_xyz_rpy(T_tcp_camera_sapien(layout, arm, spec))
            ET.SubElement(j, "origin", xyz=_fmt(xyz), rpy=_fmt(rpy))
    if hasattr(ET, "indent"):   # Python >= 3.9
        ET.indent(tree, "  ")
    return ET.tostring(root, encoding="unicode"), sorted(set(meshes)), rescaled


def _origin_T(e: Optional[ET.Element]) -> np.ndarray:
    o = e.find("origin") if e is not None else None
    xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
    rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
    return make_T(Rotation.from_euler("xyz", rpy).as_matrix(), xyz)


def _merge_collisions(root: ET.Element, names: Sequence[str]) -> None:
    links = {l.get("name"): l for l in root.findall("link")}
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    for name in names:
        j = joints.get(name)
        if name not in links or j is None or j.get("type") != "fixed":
            raise ValueError(f"merge_collision_into_parent: {name} is not a link with a fixed parent joint")
        parent = links[j.find("parent").get("link")]
        T_pj = _origin_T(j)
        for c in links[name].findall("collision"):
            links[name].remove(c)
            xyz, rpy = T_to_xyz_rpy(T_pj @ _origin_T(c))
            o = c.find("origin")
            if o is None:
                o = ET.SubElement(c, "origin")
            o.set("xyz", _fmt(xyz))
            o.set("rpy", _fmt(rpy))
            parent.append(c)


def write_scaled_stl(src: str, dst: str, scale: Sequence[float]) -> None:
    """Binary STL with every vertex multiplied by ``scale`` (normals kept; positive scales only)."""
    with open(src, "rb") as f:
        data = f.read()
    n = int.from_bytes(data[80:84], "little")
    if len(data) != 84 + 50 * n:
        raise ValueError(f"{src}: not a binary STL")
    if min(scale) <= 0:
        raise ValueError(f"scale must be positive: {scale}")
    rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])).copy()
    rec["v"] *= np.asarray(scale, np.float32)
    with open(dst, "wb") as f:
        f.write(data[:84] + rec.tobytes())


def clean_srdf(src_srdf: str, link_names: Sequence[str]) -> str:
    """Keep only ``disable_collisions`` between links that exist (mplib reads them; groups name the slider)."""
    src = ET.parse(src_srdf).getroot()
    out = ET.Element("robot", name="fr3_duo_robotwin")
    names = set(link_names)
    for d in src.findall("disable_collisions"):
        if d.get("link1") in names and d.get("link2") in names:
            out.append(copy.deepcopy(d))
    return ET.tostring(out, encoding="unicode")


def home_q(layout: DuoFrankaLayout, home_tcp_root: Dict[str, Sequence[float]]) -> Dict[str, List[float]]:
    """URDF/DH joint angles (no simulator offsets: RoboTwin loads the URDF directly). The hand is top-down
    (hand x = world +x, z down) whatever the URDF's hand -> hand_tcp rotation."""
    R_down = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    return {a: layout.home_q(a, home_tcp_root[a], R=R_down @ layout.joints[f"{a}_fr3_hand_tcp_joint"]
                             .T_parent_child[:3, :3]).tolist() for a in ARMS}


def embodiment_config(cfg: Dict, q_home: Dict[str, List[float]]) -> Dict:
    left, right = ("left", "right")
    arm_joints = [[f"{a}_fr3_joint{i}" for i in range(1, 8)] for a in (left, right)]
    return {
        "urdf_path": "./fr3_duo.urdf",
        "srdf_path": "./fr3_duo.srdf",
        "joint_stiffness": cfg["joint_stiffness"], "joint_damping": cfg["joint_damping"],
        "gripper_stiffness": cfg["gripper_stiffness"], "gripper_damping": cfg["gripper_damping"],
        "move_group": [f"{a}_fr3_hand" for a in (left, right)],
        "ee_joints": [f"{a}_fr3_hand_joint" for a in (left, right)],
        "arm_joints_name": arm_joints,
        "gripper_name": [{"base": f"{a}_fr3_finger_joint1", "mimic": [[f"{a}_fr3_finger_joint2", 1.0, 0.0]]}
                         for a in (left, right)],
        "gripper_bias": cfg["gripper_bias"], "gripper_scale": list(cfg["gripper_scale"]),
        "homestate": [q_home[left], q_home[right]],
        "delta_matrix": cfg["delta_matrix"], "global_trans_matrix": cfg["global_trans_matrix"],
        "robot_pose": [list(map(float, cfg["robot_pose"]))],
        "planner": cfg["planner"], "dual_arm": True,
        "rotate_lim": list(cfg["rotate_lim"]),
        "grasp_perfect_direction": list(cfg["grasp_perfect_direction"]),
        "static_camera_list": copy.deepcopy(cfg["static_camera_list"]),
        # extra links RoboTwin counts as gripper in contact-based success checks (as its ur5-wsg config)
        **({"fix_gripper_name": list(cfg["fix_gripper_name"])} if cfg.get("fix_gripper_name") else {}),
    }


def _arm_links(arm: str) -> List[str]:
    return [f"{arm}_fr3_link{i}" for i in range(8)] + [f"{arm}_fr3_hand", f"{arm}_fr3_leftfinger",
                                                       f"{arm}_fr3_rightfinger"]


def _rename(name: str, arm: str) -> str:
    return PANDA_LINK_MAP[name].format(a=arm)


def collision_spheres(panda_spheres: Dict, arm: str, extra: Optional[Dict[str, List[Dict]]] = None) -> Dict:
    """franka-panda cuRobo spheres renamed to one duo arm. The FR3 right finger frame is the Panda one yawed by
    pi (axis +y with rpy 0 0 pi vs. axis -y), so its sphere centres become (-x, -y, z). Panda link geometry is used
    as an approximation of the FR3 links. ``extra``: FR3 link suffix (``hand``, ``leftfinger``, ..) -> spheres
    already in that FR3 link frame (attachments such as soft fingers or a camera mount)."""
    out = {}
    for link, spheres in panda_spheres["collision_spheres"].items():
        new = []
        for s in spheres:
            c = list(map(float, s["center"]))
            if link == "panda_rightfinger":
                c = [-c[0], -c[1], c[2]]
            new.append({"center": c, "radius": float(s["radius"])})
        out[_rename(link, arm)] = new
    for suf, spheres in (extra or {}).items():
        out[f"{arm}_fr3_{suf}"] += [{"center": list(map(float, s["center"])), "radius": float(s["radius"])}
                                    for s in spheres]
    return {"collision_spheres": out}


def curobo_config(arm: str, q_home: Sequence[float], spheres_path: str, urdf_path: str) -> Dict:
    """Per-arm cuRobo robot config, modelled on RoboTwin's franka-panda curobo_tmp.yml."""
    links = _arm_links(arm)
    hand, lf, rf, obj = f"{arm}_fr3_hand", f"{arm}_fr3_leftfinger", f"{arm}_fr3_rightfinger", f"{arm}_attached_object"
    L = lambda i: f"{arm}_fr3_link{i}"  # noqa: E731
    ignore = {L(0): [L(1), L(2)], L(1): [L(2), L(3), L(4)], L(2): [L(3), L(4)], L(3): [L(4), L(6)],
              L(4): [L(5), L(6), L(7), L(8)], L(5): [L(6), L(7), hand, lf, rf], L(6): [L(7), hand, obj, lf, rf],
              L(7): [hand, obj, lf, rf], hand: [lf, rf, obj], lf: [rf, obj], rf: [obj]}
    buffer = {L(0): 0.1, L(1): 0.05, **{L(i): 0.0 for i in range(2, 8)}, hand: 0.02, lf: 0.01, rf: 0.01, obj: 0.0}
    joints = [f"{arm}_fr3_joint{i}" for i in range(1, 8)] + [f"{arm}_fr3_finger_joint1", f"{arm}_fr3_finger_joint2"]
    return {
        "robot_cfg": {"kinematics": {
            "use_usd_kinematics": False, "urdf_path": urdf_path, "asset_root_path": None,
            "base_link": ROOT_LINK, "ee_link": hand,
            "collision_link_names": [x for x in links if x != L(8)] + [obj],
            "collision_spheres": spheres_path, "collision_sphere_buffer": 0.004,
            "extra_collision_spheres": {obj: 4}, "use_global_cumul": True,
            "self_collision_ignore": ignore, "self_collision_buffer": buffer,
            "mesh_link_names": [x for x in links if x != L(8)],
            "lock_joints": {joints[7]: 0.04, joints[8]: 0.04},
            "extra_links": {obj: {"parent_link_name": hand, "link_name": obj, "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
                                  "joint_type": "FIXED", "joint_name": f"{arm}_attach_joint"}},
            "cspace": {"joint_names": joints, "retract_config": list(map(float, q_home)) + [0.04, 0.04],
                       "null_space_weight": [1] * 9, "cspace_distance_weight": [1] * 9,
                       "max_acceleration": 3.0, "max_jerk": 100.0}}},
        "planner": {"frame_bias": [0.0, 0.0, 0.0]},
    }


def camera_type_from_fx(w: int, h: int, fx: float) -> Dict:
    """RoboTwin camera type (``_camera_config.yml``): vertical fovy in degrees, centred pinhole, fx = fy in px."""
    if w <= 0 or h <= 0 or fx <= 0:
        raise ValueError(f"camera type needs positive w, h, fx: {w}, {h}, {fx}")
    return {"fovy": float(np.degrees(2 * np.arctan(h / 2 / fx))), "w": int(w), "h": int(h)}


def camera_type_entry(spec: WristCameraSpec) -> Dict:
    """RoboTwin camera type of a calibrated wrist camera (its resolution and fx)."""
    W, H = (int(x) for x in spec.resolution)
    return camera_type_from_fx(W, H, spec.fx)


def camera_types(cfg: Dict, spec: Optional[WristCameraSpec]) -> Dict[str, Dict]:
    """Camera types to register: the wrist type from ``spec`` (if any), then ``cfg['camera_types']``
    ({name: {w, h, fx}}), which override it. Head/wrist types not listed here must be RoboTwin built-ins."""
    out = {cfg["wrist_camera_type"]: camera_type_entry(spec)} if spec is not None else {}
    for name, v in (cfg.get("camera_types") or {}).items():
        out[name] = camera_type_from_fx(v["w"], v["h"], v["fx"])
    return out


def urdf_link_joint_names(urdf_text: str) -> Tuple[set, set]:
    r = ET.fromstring(urdf_text)
    return {l.get("name") for l in r.findall("link")}, {j.get("name") for j in r.findall("joint")}


def check_names(urdf_text: str, emb: Dict, curobo: Dict[str, Dict]) -> None:
    """Every link/joint the RoboTwin config and cuRobo configs name must exist in the URDF."""
    links, joints = urdf_link_joint_names(urdf_text)
    need_j = set(emb["ee_joints"]) | {j for a in emb["arm_joints_name"] for j in a}
    need_j |= {g["base"] for g in emb["gripper_name"]} | {m[0] for g in emb["gripper_name"] for m in g["mimic"]}
    need_l = set(emb["move_group"]) | {"left_camera", "right_camera", ROOT_LINK} | set(emb.get("fix_gripper_name", []))
    for c in curobo.values():
        k = c["robot_cfg"]["kinematics"]
        extra = set(k["extra_links"])
        need_l |= {k["base_link"], k["ee_link"]} | (set(k["collision_link_names"]) - extra)
        need_j |= set(k["cspace"]["joint_names"])
    missing = sorted((need_j - joints) | (need_l - links))
    if missing:
        raise ValueError(f"names missing from the URDF: {missing}")


def substitute_assets_path(text: str, assets_root: str) -> str:
    """What RoboTwin's ``scripts/update_embodiment_config_path.py`` does to ``*_tmp.yml``."""
    return re.sub(r"\$\{ASSETS_PATH\}|\$ASSETS_PATH", assets_root, text)


def expand(p: str, repo: str) -> str:
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(repo, p)

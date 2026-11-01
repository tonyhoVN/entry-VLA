"""Single-arm RLBench with the soft-gripper FR3 hand and the D405 wrist mount.

Scene id ``rlbench_single_fr3soft_v1``: RLBench's single-arm ``task_design.ttt`` (Panda at the stock base) with
the hand of ``configs/robots/fr3_soft_single.urdf`` added at launch. It is a separately named custom scene;
stock RLBench demos do not transfer to it.

What is modelled from the URDF (frames ``T_AB`` map B -> A, world W = CoppeliaSim world):
  * soft pads (``fr3_{left,right}finger_soft_finger``): the red pad mesh as a visual shape, and its convex hull as
    a dynamic, respondable shape on each finger's touch sensor (it replaces RLBench's fingertip contact shape;
    the hull matches RoboTwin, whose SAPIEN loader also collides with the hull of this mesh; mass and inertia from
    the hull volume at ``pad_density``);
  * camera mount and D405 body: visual only (not respondable, not in the planner's collision checks);
  * TCP: RLBench's ``Panda_tip`` (the IK / waypoint frame and the saved gripper pose) moves to the URDF
    ``fr3_hand_tcp`` position, its orientation is kept; the grasp proximity sensor and attach point move with it;
  * cameras: ego and exo D435, wrist D405 at the user's hand-eye mount, all 640 x 480 (config).
What is NOT: FR3 link meshes, masses and inertias (RLBench's Panda; same chain as the FR3), the finger drive
(RLBench's), pad compliance (the hull is rigid).
"""

from __future__ import annotations

import logging
import os
import struct
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..geometry.franka import PandaArm
from ..geometry.rotations import rot_z
from ..geometry.transforms import invert_T, look_at, make_T
from .dual_rlbench.layout import T_CV_COPPELIA, WristCameraSpec, origin_T, parse_urdf_joints

SCENE_ID = "rlbench_single_fr3soft_v1"
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PAD_LINKS = ("fr3_leftfinger_soft_finger", "fr3_rightfinger_soft_finger")
FINGER_JOINTS = ("fr3_finger_joint1", "fr3_finger_joint2")
# RLBench fingers: (respondable shape, touch sensor, fingertip contact shape) per finger.
RLBENCH_FINGERS = (("Panda_leftfinger_respondable", "Panda_gripper_touchSensor1", "Panda_leftfinger_force_contact"),
                   ("Panda_rightfinger_respondable", "Panda_gripper_touchSensor0", "Panda_rightfinger_force_contact"))
SIM_RESPONDABLE_MASK = 3019   # sim_shapeintparam_respondable_mask


# --------------------------------------------------------------------------- URDF


def single_arm_urdf(duo_urdf: str, arm: str = "right") -> ET.ElementTree:
    """One arm of the duo URDF as its own robot: links/joints under ``<arm>_fr3_link0``, prefix removed.

    Drops the base, rail, the other arm and the xacro leftovers whose names still contain ``${``.
    """
    root = ET.parse(duo_urdf).getroot()
    prefix = f"{arm}_"
    children: Dict[str, List[ET.Element]] = {}
    for j in root.findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j)
    keep_links, keep_joints, stack = set(), [], [f"{prefix}fr3_link0"]
    while stack:
        name = stack.pop()
        keep_links.add(name)
        for j in children.get(name, []):
            c = j.find("child").get("link")
            if "${" in c:
                continue
            keep_joints.append(j)
            stack.append(c)
    if f"{prefix}fr3_link0" not in {l.get("name") for l in root.findall("link")}:
        raise ValueError(f"{duo_urdf} has no {prefix}fr3_link0")

    def strip(s):
        return s[len(prefix):] if s.startswith(prefix) else s

    out = ET.Element("robot", {"name": "fr3_soft_single"})
    out.append(ET.Comment(f" generated from {os.path.basename(duo_urdf)} ({arm} arm, prefix '{prefix}' removed) "))
    for m in root.findall("material"):
        out.append(m)
    for l in root.findall("link"):
        if l.get("name") in keep_links:
            l.set("name", strip(l.get("name")))
            out.append(l)
    for j in keep_joints:
        j.set("name", strip(j.get("name")))
        for tag in ("parent", "child"):
            j.find(tag).set("link", strip(j.find(tag).get("link")))
        m = j.find("mimic")
        if m is not None:
            m.set("joint", strip(m.get("joint")))
        out.append(j)
    ET.indent(out) if hasattr(ET, "indent") else None
    return ET.ElementTree(out)


def link_visual(urdf: str, link: str) -> Tuple[str, np.ndarray, float]:
    """(mesh filename, T_link_mesh, scale) of the first mesh visual of ``link``."""
    for l in ET.parse(urdf).getroot().findall("link"):
        if l.get("name") != link:
            continue
        for v in l.findall("visual"):
            g = v.find("geometry/mesh")
            if g is None:
                continue
            o = v.find("origin")
            xyz = [float(x) for x in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(x) for x in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            scale = [float(x) for x in g.get("scale", "1 1 1").split()]
            if not np.allclose(scale, scale[0]):
                raise ValueError(f"{link}: non-uniform mesh scale {scale}")
            return g.get("filename"), origin_T(xyz, rpy), scale[0]
    raise ValueError(f"{urdf}: no mesh visual on link {link}")


def resolve_mesh(uri: str, mesh_roots: Dict[str, Sequence[str]]) -> str:
    """``package://<pkg>/<rel>`` -> the first existing ``<root>/<rel>`` of ``mesh_roots[pkg]``."""
    if not uri.startswith("package://"):
        return os.path.expanduser(uri)
    pkg, rel = uri[len("package://"):].split("/", 1)
    tried = []
    for r in mesh_roots.get(pkg, []):
        r = os.path.expanduser(r)
        p = os.path.join(r if os.path.isabs(r) else os.path.join(REPO, r), rel)
        tried.append(p)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"{uri}: not under mesh_roots[{pkg!r}] (tried {tried})")


def read_stl(path: str) -> np.ndarray:
    """Triangles (n, 3, 3) of a binary or ASCII STL, in file units."""
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack("<I", data[80:84])[0] if len(data) >= 84 else -1
    if len(data) == 84 + 50 * n:
        rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
        return rec["v"].reshape(-1, 3, 3).astype(np.float64)
    verts = [list(map(float, ln.split()[1:4])) for ln in data.decode(errors="ignore").splitlines()
             if ln.strip().startswith("vertex")]
    if not verts or len(verts) % 3:
        raise ValueError(f"cannot parse STL {path}")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def hull(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convex hull (vertices, triangle indices) with outward faces."""
    from scipy.spatial import ConvexHull

    h = ConvexHull(points)
    v = points[h.vertices]
    remap = {int(i): k for k, i in enumerate(h.vertices)}
    tris = np.array([[remap[int(i)] for i in s] for s in h.simplices])
    c = v.mean(axis=0)
    for t in tris:                       # orient each face away from the centroid
        a, b, d = v[t]
        if np.dot(np.cross(b - a, d - a), a - c) < 0:
            t[1], t[2] = t[2], t[1]
    return v, tris


class SingleArmKinematics:
    """Frames of ``fr3_soft_single.urdf`` hung on a world flange pose."""

    def __init__(self, urdf: str):
        self.urdf = urdf
        self.j = parse_urdf_joints(urdf)

    def T_flange(self, name: str) -> np.ndarray:
        """Fixed-joint chain flange (fr3_link8) -> link ``name`` (finger joints at 0)."""
        by_child = {j.child: j for j in self.j.values()}
        T, link = np.eye(4), name
        while link != "fr3_link8":
            if link not in by_child:
                raise ValueError(f"{link} is not below fr3_link8 in {self.urdf}")
            jt = by_child[link]
            T = jt.T_parent_child @ T
            link = jt.parent
        return T

    def T_flange_finger(self, joint: str, q: float) -> np.ndarray:
        jt = self.j[joint]
        return self.T_flange(jt.parent) @ jt.T_parent_child @ make_T(p=jt.axis * float(q))


# --------------------------------------------------------------------------- cameras


def static_camera_T_W_sensor(cam: dict) -> np.ndarray:
    """CoppeliaSim sensor pose from ``eye``/``target`` (world, m); OpenCV look-at, then the sensor axes."""
    return look_at(cam["eye"], cam["target"], cam.get("up", (0.0, 0.0, 1.0))) @ T_CV_COPPELIA


def perspective_angle_deg(w: int, h: int, fx: float) -> float:
    """CoppeliaSim's perspective angle spans the larger image side."""
    return float(np.degrees(2.0 * np.arctan(max(w, h) / 2.0 / fx)))


def wrist_spec(cfg: dict) -> WristCameraSpec:
    w = dict(cfg["cameras"]["wrist"]["mount"])
    if w.get("parent", "hand") != "hand":
        raise ValueError("wrist mount: only parent 'hand' (fr3_hand) is supported")
    return WristCameraSpec(**w, resolution=tuple(cfg["image_size"]), fx=float(cfg["cameras"]["wrist"]["fx"]))


def T_flange_wrist_cam(spec: WristCameraSpec, kin: SingleArmKinematics) -> np.ndarray:
    """OpenCV wrist camera in the flange frame (same mount as DualRLBench v3 / RoboTwin fr3-duo-soft)."""
    return (kin.T_flange("fr3_hand") @ make_T(spec.R_parent_ee()) @ origin_T(spec.xyz, spec.rpy)
            @ make_T(rot_z(np.radians(spec.optical_roll_deg))))


# --------------------------------------------------------------------------- simulator


def measured_flange(arm) -> Tuple[np.ndarray, Dict[str, float]]:
    """World flange of RLBench's Panda from its joints: MDH FK with link0 at joint1 - 0.333 m along joint1's axis,
    yaw about that axis fitted so the FK flange lands on ``Panda_attachment`` (the flange force sensor)."""
    from pyrep.objects.object import Object

    from .dual_rlbench.environment import sim_to_dh

    q = sim_to_dh(arm.get_joint_positions())
    M1 = arm.joints[0].get_matrix()
    z = M1[:3, 2] / np.linalg.norm(M1[:3, 2])
    if abs(z[2]) < 0.999:
        raise ValueError("Panda joint1 axis is not vertical; the single-arm scene assumes an upright base")
    p0 = M1[:3, 3] - 0.333 * z
    flange_meas = Object.get_object("Panda_attachment").get_position()
    f0 = PandaArm(T_WB=make_T(p=p0)).link_frames(q)[7][:3, 3] - p0
    d = flange_meas - p0
    yaw = np.arctan2(d[1], d[0]) - np.arctan2(f0[1], f0[0])
    frames = PandaArm(T_WB=make_T(rot_z(yaw), p0)).link_frames(q)
    err = float(np.linalg.norm(frames[7][:3, 3] - flange_meas))
    axis = max(float(np.arccos(np.clip(abs(jt.get_matrix()[:3, 2] @ F[:3, 2]), -1, 1)))
               for jt, F in zip(arm.joints, frames[:7]))
    return frames[7], {"base_yaw_rad": float(yaw), "flange_pos_err_m": err, "joint_axis_err_rad": axis}


def _mesh_shape(tris_W: np.ndarray, name: str, color, convex: bool):
    from pyrep.objects.shape import Shape

    if convex:
        v, f = hull(tris_W.reshape(-1, 3))
    else:
        v, f = tris_W.reshape(-1, 3), np.arange(len(tris_W) * 3).reshape(-1, 3)
    s = Shape.create_mesh(v.flatten().tolist(), f.flatten().astype(int).tolist())
    s.set_name(name)
    s.set_color(list(color))
    return s


def _visual_only(s, parent):
    s.set_dynamic(False)
    s.set_respondable(False)
    s.set_collidable(False)
    s.set_measurable(False)
    s.set_detectable(True)        # depth + masks see it
    s.set_renderable(True)
    s.set_parent(parent, keep_in_place=True)


def apply_soft_hand(pyrep, arm, gripper, cfg: dict) -> Dict[str, object]:
    """Add the pads, mount and D405 meshes, move the tip / grasp sensors to the soft TCP. Returns a report."""
    from pyrep.backend import sim
    from pyrep.objects.dummy import Dummy
    from pyrep.objects.force_sensor import ForceSensor
    from pyrep.objects.object import Object
    from pyrep.objects.shape import Shape

    urdf = cfg["_urdf"]
    kin = SingleArmKinematics(urdf)
    T_W_flange, fk = measured_flange(arm)
    report: Dict[str, object] = {"scene_id": SCENE_ID, "urdf": os.path.relpath(urdf, REPO), "flange_fit": fk}

    # Pads: hull on the touch sensor (replaces the fingertip contact shape), full mesh as its visual child.
    q_open = gripper.get_joint_positions()
    pads = []
    finger_pos = {f[0]: Shape(f[0]).get_position() for f in RLBENCH_FINGERS}
    for link, joint, q in zip(PAD_LINKS, FINGER_JOINTS, q_open):
        uri, T_link_mesh, scale = link_visual(urdf, link)
        tris = read_stl(resolve_mesh(uri, cfg["mesh_roots"])) * scale
        T_W_finger = T_W_flange @ kin.T_flange_finger(joint, q)
        T_W_mesh = T_W_finger @ kin.j[f"{link}_joint"].T_parent_child @ T_link_mesh
        tris_W = tris @ T_W_mesh[:3, :3].T + T_W_mesh[:3, 3]
        # RLBench finger whose respondable is nearest to this URDF finger frame
        resp, touch, contact = min(RLBENCH_FINGERS, key=lambda f: np.linalg.norm(finger_pos[f[0]] - T_W_finger[:3, 3]))
        old = Shape(contact)
        mask = sim.simGetObjectInt32Parameter(old.get_handle(), SIM_RESPONDABLE_MASK)
        h = _mesh_shape(tris_W, f"{resp.replace('_respondable', '')}_soft_pad", cfg["pad_color"], convex=True)
        h.set_dynamic(True)
        h.set_respondable(True)
        h.set_collidable(True)
        h.set_measurable(True)
        h.set_detectable(False)
        h.set_renderable(False)
        sim.simSetObjectInt32Parameter(h.get_handle(), SIM_RESPONDABLE_MASK, mask)
        old.remove()
        h.set_parent(ForceSensor(touch), keep_in_place=True)
        # Mass + inertia from the hull volume. RLBench's fingertip mass (0.2 g) on a 1 kg finger lets the force-sensor
        # link stretch: the pads then pass through objects.
        h.compute_mass_and_inertia(float(cfg["pad_density"]))
        vis = _mesh_shape(tris_W, f"{resp.replace('_respondable', '')}_soft_pad_visual", cfg["pad_color"],
                          convex=False)
        _visual_only(vis, h)
        pads.append({"urdf_link": link, "rlbench_finger": resp, "finger_q_m": float(q),
                     "finger_frame_vs_rlbench_m": float(np.linalg.norm(finger_pos[resp] - T_W_finger[:3, 3])),
                     "respondable_mask": int(mask), "mass_kg": float(h.get_mass()), "T_W_pad_mesh": T_W_mesh.tolist()})
    report["pads"] = pads

    # Camera mount + D405 body: visual only.
    gvis = Shape("Panda_gripper_visual")
    for link, color in cfg["mount_visuals"].items():
        uri, T_link_mesh, scale = link_visual(urdf, link)
        tris = read_stl(resolve_mesh(uri, cfg["mesh_roots"])) * scale
        T_W_mesh = T_W_flange @ kin.T_flange(link) @ T_link_mesh
        _visual_only(_mesh_shape(tris @ T_W_mesh[:3, :3].T + T_W_mesh[:3, 3], f"Panda_{link}_visual", color,
                                 convex=False), gvis)

    # Tip, IK target, grasp sensor and attach point: shift by the old-tip -> soft-TCP offset (orientation kept).
    tip = arm.get_tip()
    p_tcp = (T_W_flange @ kin.T_flange(cfg["tcp_link"]))[:3, 3]
    shift = p_tcp - tip.get_position()
    report["tip"] = {"old_tip_from_flange_m": float(np.linalg.norm(tip.get_position() - T_W_flange[:3, 3])),
                     "new_tip_from_flange_m": float(np.linalg.norm(p_tcp - T_W_flange[:3, 3])),
                     "shift_W_m": shift.tolist()}
    for o in (tip, Object.get_object("Panda_gripper_attachProxSensor"), Object.get_object("Panda_gripper_attachPoint")):
        o.set_position(o.get_position() + shift)
    Dummy("Panda_target").set_matrix(tip.get_matrix())
    report["T_flange_tip"] = (invert_T(T_W_flange) @ tip.get_matrix()).tolist()
    report["_T_W_flange"] = T_W_flange
    pyrep.step()
    return report


def apply_cameras(cfg: dict, report: Dict[str, object]) -> None:
    """Rename the configured RLBench sensors to ``cam_<name>`` (+ ``_mask``), pose them and set their optics.

    Resolution is applied by RLBench from ``CameraConfig.image_size``.
    """
    from pyrep.objects.object import Object
    from pyrep.objects.vision_sensor import VisionSensor

    W, H = (int(x) for x in cfg["image_size"])
    kin = SingleArmKinematics(cfg["_urdf"])
    out = {}
    for name, cam in cfg["cameras"].items():
        src = cam["sensor"]
        fx = float(cam["fx"])
        if name == "wrist":
            spec = wrist_spec(cfg)
            T_W_sensor = report["_T_W_flange"] @ T_flange_wrist_cam(spec, kin) @ T_CV_COPPELIA
        elif "eye" in cam:
            T_W_sensor = static_camera_T_W_sensor(cam)
        else:
            T_W_sensor = VisionSensor(src).get_matrix()       # keep the stock RLBench pose
        for suffix in ("", "_mask"):
            if not Object.exists(src + suffix):
                raise ValueError(f"sensor {src + suffix} not in the scene")
            v = VisionSensor(src + suffix)
            v.set_matrix(T_W_sensor)
            v.set_perspective_angle(perspective_angle_deg(W, H, fx))
            v.set_near_clipping_plane(float(cam.get("near", 0.01)))
            v.set_far_clipping_plane(float(cam.get("far", 10.0)))
            if src != f"cam_{name}":
                v.set_name(f"cam_{name}{suffix}")
        out[name] = {"model": cam["model"], "from_sensor": src, "fx": fx, "resolution": [W, H],
                     "K": [[fx, 0.0, W / 2.0], [0.0, fx, H / 2.0], [0.0, 0.0, 1.0]],
                     "perspective_angle_deg": perspective_angle_deg(W, H, fx),
                     "T_W_cam_opencv": (T_W_sensor @ invert_T(T_CV_COPPELIA)).tolist(),
                     "moves_with": "Panda_gripper" if name == "wrist" else "world"}
    report["cameras"] = out


def load_config(path: str) -> dict:
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f)
    urdf = cfg["urdf"]
    cfg["_urdf"] = urdf if os.path.isabs(urdf) else os.path.join(REPO, urdf)
    if not os.path.isfile(cfg["_urdf"]):
        raise FileNotFoundError(f"{cfg['_urdf']} (build it with scripts/setup/build_fr3_soft_single_urdf.py)")
    if set(cfg["cameras"]) - {"ego", "exo", "wrist"} or "wrist" not in cfg["cameras"]:
        raise ValueError("cameras: expected ego / exo / wrist")
    kin = SingleArmKinematics(cfg["_urdf"])
    for link in list(PAD_LINKS) + list(cfg["mount_visuals"]) + [cfg["tcp_link"]]:
        kin.T_flange(link)
    for link in list(PAD_LINKS) + list(cfg["mount_visuals"]):
        resolve_mesh(link_visual(cfg["_urdf"], link)[0], cfg["mesh_roots"])
    wrist_spec(cfg)
    return cfg


def make_environment(action_mode, obs_config, cfg: dict, headless: bool = True, **kwargs):
    """Single-arm RLBench ``Environment`` whose launch adds the soft hand and the cameras before ``Scene()``
    records the robot's initial configuration tree."""
    from rlbench.backend.const import TTT_FILE
    from rlbench.backend.robot import UnimanualRobot
    from rlbench.backend.scene import Scene
    from rlbench.environment import DIR_PATH, Environment

    class SoftSingleEnvironment(Environment):
        scene_id = SCENE_ID

        def __init__(self):
            super().__init__(action_mode, obs_config=obs_config, headless=headless, robot_setup="panda", **kwargs)
            self.scene_report = None

        def launch(self):
            if self._pyrep is not None:
                raise RuntimeError("Already called launch!")
            from pyrep import PyRep
            from pyrep.robots.arms.panda import Panda
            from pyrep.robots.end_effectors.panda_gripper import PandaGripper

            self._pyrep = PyRep()
            self._pyrep.launch(os.path.join(DIR_PATH, TTT_FILE), headless=self._headless)
            arm, gripper = Panda(), PandaGripper()
            rep = apply_soft_hand(self._pyrep, arm, gripper, cfg)
            apply_cameras(cfg, rep)
            rep.pop("_T_W_flange")
            self.scene_report = rep
            logging.info("soft hand: flange fit %s, tip %s", rep["flange_fit"], rep["tip"])
            self._robot = UnimanualRobot(arm, gripper)
            if self._randomize_every is not None:
                raise NotImplementedError("domain randomization is not wired for the soft single-arm scene")
            self._scene = Scene(self._pyrep, self._robot, self._obs_config, self._robot_setup)
            self._action_mode.arm_action_mode.set_control_mode(self._robot)

    return SoftSingleEnvironment()

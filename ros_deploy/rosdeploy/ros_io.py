"""ROS 2 observation side: cameras, /joint_states, TCP pose (FK or TF), spun in a background thread.

TCP state sources (both in rail_link, link ``<arm>_fr3_hand_tcp``):
  fk  forward kinematics of the newest /joint_states message with the URDF from /robot_description (the same
      model robot_state_publisher uses). No extra hop: its age is the joint message's age.
  tf  tf2 lookup rail_link -> hand_tcp; robot_state_publisher must first receive the same /joint_states and
      publish /tf, so it is never newer than fk and adds that hop's delay.
``benchmark_tcp`` measures both (age of the data, lookup time, pose difference); the config picks one
(``robot.tcp_source``, default fk).
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .frames import T_from_pose, gripper_opening
from .images import CompressedColorDecoder, decode_color, decode_depth


@dataclass
class CameraFrame:
    rgb: Optional[np.ndarray] = None
    rgb_stamp: float = float("nan")          # header stamp (node clock seconds)
    depth: Optional[np.ndarray] = None
    valid: Optional[np.ndarray] = None
    depth_stamp: float = float("nan")
    K: Optional[np.ndarray] = None
    frame_id: str = ""
    n_rgb: int = 0
    n_rgb_undecoded: int = 0                # H.264 messages before the first key frame


@dataclass
class JointSnapshot:
    names: List[str] = field(default_factory=list)
    position: np.ndarray = field(default_factory=lambda: np.zeros(0))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stamp: float = float("nan")
    n: int = 0


def stamp_s(header) -> float:
    return header.stamp.sec + 1e-9 * header.stamp.nanosec


class RobotIO:
    """Owns one rclpy node (also used by the MoveIt, controller and Cartesian clients) and its executor thread."""

    def __init__(self, cfg: Dict, node_name: str = "entry_vla_deploy"):
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter import Parameter

        if not rclpy.ok():
            rclpy.init()
        self.cfg = cfg
        self.base = cfg["robot"]["base_frame"]
        self.node = Node(node_name, parameter_overrides=[
            Parameter("use_sim_time", Parameter.Type.BOOL, bool(cfg["ros"]["use_sim_time"]))])
        self.cams: Dict[str, CameraFrame] = {}
        self.joints = JointSnapshot()
        self._lock = threading.Lock()
        self._urdf = None
        self.urdf_xml: Optional[str] = None        # /robot_description string (moveit_py backend)
        self._decoders: Dict[str, CompressedColorDecoder] = {}
        self._subscribe()
        # spin the node in the background so notebook cells can block on futures and sleeps
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._spin = threading.Thread(target=self.executor.spin, daemon=True)
        self._spin.start()

    # ------------------------------------------------------------ subscriptions
    def _subscribe(self):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
        from std_msgs.msg import String
        import tf2_ros

        n = self.node
        n.create_subscription(JointState, self.cfg["robot"]["joint_states_topic"], self._on_joints, 10)
        # real Franka: the finger joints come from franka_gripper's own joint_states (one topic per arm)
        self.gjoints: Dict[str, JointSnapshot] = {}
        gtopic = self.cfg["robot"].get("gripper_joint_states_topic")
        if gtopic:
            for arm in ("left", "right"):
                self.gjoints[arm] = JointSnapshot()
                n.create_subscription(JointState, gtopic.format(arm=arm), lambda m, a=arm: self._on_gjoints(a, m), 10)
        # /robot_description is latched (transient local): the URDF used for FK
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        n.create_subscription(String, self.cfg["robot"]["description_topic"], self._on_description, latched)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, n, spin_thread=False)

        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        for name, c in self.cfg["cameras"].items():
            self.cams[name] = CameraFrame()
            # H.264 needs every packet in order: reliable QoS by default; raw images may use sensor-data QoS
            qos = reliable if c.get("qos", "reliable") == "reliable" else qos_profile_sensor_data
            if c["color_type"] == "compressed":
                self._decoders[name] = CompressedColorDecoder()
                n.create_subscription(CompressedImage, c["color_topic"],
                                      lambda m, k=name: self._on_compressed(k, m), qos)
            else:
                n.create_subscription(Image, c["color_topic"], lambda m, k=name: self._on_color(k, m), qos)
            if c.get("depth_topic"):
                n.create_subscription(Image, c["depth_topic"], lambda m, k=name: self._on_depth(k, m), qos)
            n.create_subscription(CameraInfo, c["info_topic"], lambda m, k=name: self._on_info(k, m), qos)

    def _on_joints(self, m):
        with self._lock:
            self.joints = JointSnapshot(list(m.name), np.asarray(m.position, float),
                                        np.asarray(m.velocity, float), stamp_s(m.header), self.joints.n + 1)

    def _on_gjoints(self, arm: str, m):
        with self._lock:
            self.gjoints[arm] = JointSnapshot(list(m.name), np.asarray(m.position, float),
                                              np.asarray(m.velocity, float), stamp_s(m.header), self.gjoints[arm].n + 1)

    def _on_description(self, m):
        # parse the URDF string with the repo's numpy URDF reader (FK only; meshes are not loaded)
        from entry_vla.geometry.urdf import Urdf
        fd, path = tempfile.mkstemp(suffix=".urdf")
        with os.fdopen(fd, "w") as f:
            f.write(m.data)
        self._urdf = Urdf(path)
        self.urdf_xml = m.data                     # kept for moveit_py (same model as move_group)
        self.urdf_source = self.cfg["robot"]["description_topic"]

    def _on_color(self, k, m):
        rgb = decode_color(m)
        with self._lock:
            c = self.cams[k]
            c.rgb, c.rgb_stamp, c.frame_id, c.n_rgb = rgb, stamp_s(m.header), m.header.frame_id, c.n_rgb + 1

    def _on_compressed(self, k, m):
        rgb = self._decoders[k](m)
        with self._lock:
            c = self.cams[k]
            if rgb is None:
                c.n_rgb_undecoded += 1
                return
            c.rgb, c.rgb_stamp, c.frame_id, c.n_rgb = rgb, stamp_s(m.header), m.header.frame_id, c.n_rgb + 1

    def _on_depth(self, k, m):
        d, v = decode_depth(m)
        with self._lock:
            c = self.cams[k]
            c.depth, c.valid, c.depth_stamp = d, v, stamp_s(m.header)
            c.frame_id = c.frame_id or m.header.frame_id

    def _on_info(self, k, m):
        with self._lock:
            self.cams[k].K = np.asarray(m.k, float).reshape(3, 3)
            self.cams[k].frame_id = self.cams[k].frame_id or m.header.frame_id

    # ------------------------------------------------------------ clock and waiting
    def now(self) -> float:
        return self.node.get_clock().now().nanoseconds * 1e-9

    def sleep(self, seconds: float) -> None:
        """Sleep on the node clock (simulated time when use_sim_time is true)."""
        t_end = self.now() + float(seconds)
        while self.now() < t_end:
            time.sleep(0.0005)

    def wait_for(self, what: str, timeout_s: float = 10.0) -> None:
        """Block until 'joints', 'urdf' or 'cameras' (every camera has rgb + K, and depth if configured) arrive."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if what == "joints" and self.joints.n > 0:
                return
            if what == "urdf" and self._urdf is not None:
                return
            if what == "cameras" and all(
                    c.rgb is not None and c.K is not None and (c.depth is not None or not self.cfg["cameras"][k].get("depth_topic"))
                    for k, c in self.cams.items()):
                return
            time.sleep(0.05)
        raise TimeoutError(f"no {what} after {timeout_s} s (check the topics in the config and that the sim runs)")

    def load_urdf_file(self, path: str) -> None:
        """Fallback when /robot_description is not published: FK from a URDF file."""
        from entry_vla.geometry.urdf import Urdf
        self._urdf, self.urdf_source = Urdf(os.path.expanduser(path)), path
        self.urdf_xml = open(os.path.expanduser(path)).read()

    # ------------------------------------------------------------ robot state
    def joint_map(self) -> Dict[str, float]:
        with self._lock:
            return dict(zip(self.joints.names, self.joints.position.tolist()))

    def tcp_fk(self, arm: str):
        """(T_rail_handtcp, stamp of the joint message) from FK of the newest /joint_states."""
        if self._urdf is None:
            raise RuntimeError("no URDF yet (wait_for('urdf') or load_urdf_file)")
        with self._lock:
            q, stamp = dict(zip(self.joints.names, self.joints.position.tolist())), self.joints.stamp
        T = self._urdf.fk(q)
        link = self.cfg["robot"]["tcp_link"].format(arm=arm)
        return np.linalg.inv(T[self.base]) @ T[link], stamp

    def fk_path(self, arm: str, names, Q) -> np.ndarray:
        """hand_tcp poses (N, 4, 4) in rail_link for joint rows Q (columns = names), every other joint at its current
        /joint_states value. Same URDF model as tcp_fk (the /robot_description the controllers use)."""
        from .action_queue import fk_poses
        if self._urdf is None:
            raise RuntimeError("no URDF yet (wait_for('urdf') or load_urdf_file)")
        return fk_poses(self._urdf, self.base, self.cfg["robot"]["tcp_link"].format(arm=arm), names, Q, self.joint_map())

    def tcp_tf(self, arm: str, timeout_s: float = 0.1):
        """(T_rail_handtcp, stamp of the transform) from the newest TF."""
        from rclpy.duration import Duration
        from rclpy.time import Time
        link = self.cfg["robot"]["tcp_link"].format(arm=arm)
        tr = self.tf_buffer.lookup_transform(self.base, link, Time(), timeout=Duration(seconds=timeout_s))
        t, r = tr.transform.translation, tr.transform.rotation
        return T_from_pose([t.x, t.y, t.z], [r.x, r.y, r.z, r.w]), stamp_s(tr.header)

    def tcp(self, arm: str) -> np.ndarray:
        """Measured hand_tcp in rail_link from the configured source."""
        src = self.cfg["robot"]["tcp_source"]
        return (self.tcp_fk(arm) if src == "fk" else self.tcp_tf(arm))[0]

    def opening(self, arm: str) -> float:
        """Opening between the fingers (m): from the arm's gripper joint_states topic when configured (sum of its
        finger joints, or 2 x the one published), else from /joint_states (<arm>_fr3_finger_joint1/2)."""
        with self._lock:
            if arm in getattr(self, "gjoints", {}):
                g = self.gjoints[arm]
                q = [float(p) for nm, p in zip(g.names, g.position) if "finger_joint" in nm]
                w = None if not q else (sum(q) if len(q) >= 2 else 2.0 * q[0])
                src = self.cfg["robot"]["gripper_joint_states_topic"].format(arm=arm)
            else:
                w = gripper_opening(self.joints.names, self.joints.position, arm)
                src = self.cfg["robot"]["joint_states_topic"]
        if w is None:
            raise RuntimeError(f"{arm} finger joint not in {src} (no message yet, or no *finger_joint* name)")
        return w

    def benchmark_tcp(self, arm: str, n: int = 200, period_s: float = 0.01) -> Dict:
        """Compare fk and tf: data age (node clock now - stamp), lookup time, and pose difference."""
        from .frames import pose_step
        rows = {"fk": {"age": [], "lookup": []}, "tf": {"age": [], "lookup": []}}
        diffs = []
        for _ in range(int(n)):
            t0 = time.perf_counter()
            Tf, sf = self.tcp_fk(arm)
            t1 = time.perf_counter()
            Tt, st = self.tcp_tf(arm)
            t2 = time.perf_counter()
            now = self.now()
            rows["fk"]["age"].append(now - sf)
            rows["fk"]["lookup"].append(t1 - t0)
            rows["tf"]["age"].append(now - st)
            rows["tf"]["lookup"].append(t2 - t1)
            diffs.append(pose_step(Tf, Tt))
            time.sleep(period_s)
        out = {}
        for k, r in rows.items():
            a, lk = np.asarray(r["age"]) * 1e3, np.asarray(r["lookup"]) * 1e3
            out[k] = {"age_ms_median": float(np.median(a)), "age_ms_p95": float(np.percentile(a, 95)),
                      "lookup_ms_median": float(np.median(lk)), "lookup_ms_p95": float(np.percentile(lk, 95))}
        d = np.asarray(diffs)
        out["fk_vs_tf"] = {"pos_mm_max": float(d[:, 0].max() * 1e3), "rot_deg_max": float(np.degrees(d[:, 1].max()))}
        return out

    # ------------------------------------------------------------ cameras
    def camera(self, name: str) -> CameraFrame:
        with self._lock:
            c = self.cams[name]
            return CameraFrame(None if c.rgb is None else c.rgb.copy(), c.rgb_stamp,
                               None if c.depth is None else c.depth.copy(), None if c.valid is None else c.valid.copy(),
                               c.depth_stamp, None if c.K is None else c.K.copy(), c.frame_id, c.n_rgb, c.n_rgb_undecoded)

    def camera_extrinsic(self, name: str, timeout_s: float = 1.0) -> np.ndarray:
        """T_rail_C of a camera's optical frame from TF (wrist cameras move with the hand: newest transform)."""
        from rclpy.duration import Duration
        from rclpy.time import Time
        fid = self.camera(name).frame_id or self.cfg["cameras"][name].get("frame_id")
        if not fid:
            raise RuntimeError(f"camera {name}: no frame_id yet")
        tr = self.tf_buffer.lookup_transform(self.base, fid, Time(), timeout=Duration(seconds=timeout_s))
        t, r = tr.transform.translation, tr.transform.rotation
        return T_from_pose([t.x, t.y, t.z], [r.x, r.y, r.z, r.w])

    def shutdown(self) -> None:
        self.executor.shutdown()
        self.node.destroy_node()

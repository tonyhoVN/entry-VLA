"""Real dual-Franka teleoperation rosbags (ROS 2, sqlite3 storage) -> a frame-aligned episode for the skill decomposition.

Time base: the EGO colour frames (bag receive time, ns). Every other stream is resampled onto it:
  joint states       linear interpolation per joint (re-ordered by name; the bag's joint order is not 1..7)
  gripper width      zero-order hold (last message at or before the frame)
  gripper command    zero-order hold (target_gripper_width_percent: 1 = open, 0 = closed)
  tactile contact    zero-order hold of the debounced Bool stream (True runs shorter than ``min_s`` are dropped)
  wrist images       nearest message in time
An arm with no joint-state topic in the bag is treated as standing still in its ready pose (stated in the metadata,
never silently: ``availability`` marks it as assumed).

Frames: W = rail_link of the duo URDF (configs/robots/prismatic_fr3_duo_soft.urdf, slider fixed at 0). Transforms are
``T_AB`` (frame B -> A). ROS quaternions are (x, y, z, w). Camera frames are the RealSense optical frames (OpenCV: x
right, y down, z forward). The ROS reader (rosbag2_py, rclpy) is imported lazily, so the resampling helpers and the
kinematics can be tested without ROS.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ARMS = ("left", "right")


# ---------------------------------------------------------------------------------------------- transforms

def quat_xyzw_matrix(q: Sequence[float]) -> np.ndarray:
    """Rotation matrix of a ROS quaternion (x, y, z, w); normalised first."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def transform_T(translation: Sequence[float], quat_xyzw: Sequence[float]) -> np.ndarray:
    """4x4 T_parent_child from a ROS Transform (translation m, quaternion x, y, z, w)."""
    T = np.eye(4)
    T[:3, :3] = quat_xyzw_matrix(quat_xyzw)
    T[:3, 3] = translation
    return T


# ---------------------------------------------------------------------------------------------- resampling

def reorder(names: Sequence[str], values: Sequence[float], wanted: Sequence[str]) -> np.ndarray:
    """Values in the order of ``wanted`` (JointState messages list joints in any order)."""
    idx = {n: i for i, n in enumerate(names)}
    missing = [w for w in wanted if w not in idx]
    if missing:
        raise KeyError(f"joint(s) {missing} not in message names {list(names)}")
    return np.array([values[idx[w]] for w in wanted], float)


def interp_rows(t_src: np.ndarray, v_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Linear interpolation of each column of ``v_src`` (N, D) at ``t_dst``; held constant outside the source range."""
    v_src = np.asarray(v_src, float).reshape(len(t_src), -1)
    return np.stack([np.interp(t_dst, t_src, v_src[:, d]) for d in range(v_src.shape[1])], 1)


def zoh(t_src: np.ndarray, v_src: np.ndarray, t_dst: np.ndarray, default: float = np.nan) -> np.ndarray:
    """Zero-order hold: the last source value at or before each destination time (``default`` before the first)."""
    v_src = np.asarray(v_src, float)
    k = np.searchsorted(t_src, t_dst, side="right") - 1
    out = np.full((len(t_dst),) + v_src.shape[1:], default, float)
    ok = k >= 0
    out[ok] = v_src[k[ok]]
    return out


def nearest_index(t_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Index of the source sample nearest in time to each destination time."""
    k = np.clip(np.searchsorted(t_src, t_dst), 1, len(t_src) - 1)
    return np.where(np.abs(t_src[k - 1] - t_dst) <= np.abs(t_src[k] - t_dst), k - 1, k)


def debounce(t: np.ndarray, flag: np.ndarray, min_s: float) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """Drop True runs of a Bool stream lasting less than ``min_s`` (sensor blips). A run lasts from its first True
    sample to the first sample after it (the end of the stream for a final run). Returns (cleaned flags, dropped runs
    as (start s, duration s) relative to t[0])."""
    f = np.asarray(flag, bool).copy()
    dropped = []
    i, n = 0, len(f)
    while i < n:
        if not f[i]:
            i += 1
            continue
        j = i
        while j < n and f[j]:
            j += 1
        dur = (t[j] if j < n else t[-1]) - t[i]
        if dur < min_s:
            f[i:j] = False
            dropped.append((float(t[i] - t[0]), float(dur)))
        i = j
    return f, dropped


def true_runs(flag: np.ndarray) -> List[Tuple[int, int]]:
    """(first, last) index of every True run."""
    f = np.r_[False, np.asarray(flag, bool), False].astype(int)
    d = np.diff(f)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


# ---------------------------------------------------------------------------------------------- kinematics

class DuoKinematics:
    """Forward kinematics of the duo URDF: per-arm joint vectors (7, rad) + finger joints (m) -> link poses in W."""

    def __init__(self, urdf_path: str, package_dirs: Sequence[str] = (), arm_joint: str = "{arm}_fr3_joint{k}",
                 finger_joints: Sequence[str] = ("{arm}_fr3_finger_joint1", "{arm}_fr3_finger_joint2"),
                 slider: Optional[Tuple[str, float]] = ("base_slider_joint", 0.0)):
        from ..geometry.urdf import Urdf
        self.urdf = Urdf(urdf_path, package_dirs)
        self.arm_joint, self.finger_joints, self.slider = arm_joint, tuple(finger_joints), slider

    def joints(self, q: Mapping[str, Sequence[float]], fingers: Mapping[str, Sequence[float]]) -> Dict[str, float]:
        """URDF joint dict from per-arm arrays."""
        out = {self.slider[0]: float(self.slider[1])} if self.slider else {}
        for arm, vals in q.items():
            out.update({self.arm_joint.format(arm=arm, k=k): float(v) for k, v in enumerate(vals, 1)})
            out.update({n.format(arm=arm): float(v) for n, v in zip(self.finger_joints, fingers.get(arm, ()))})
        return out

    def fk(self, q: Mapping[str, Sequence[float]], fingers: Mapping[str, Sequence[float]] = {}) -> Dict[str, np.ndarray]:
        """World (rail_link) pose of every link."""
        return self.urdf.fk(self.joints(q, fingers))


# ---------------------------------------------------------------------------------------------- bag reading

def image_array(msg) -> np.ndarray:
    """sensor_msgs/Image -> RGB uint8 (H, W, 3) or depth uint16 / float32 (H, W)."""
    enc = msg.encoding.lower()
    buf = np.frombuffer(bytes(msg.data), dtype={"16uc1": np.uint16, "mono16": np.uint16, "32fc1": np.float32}
                        .get(enc, np.uint8))
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(msg.height, msg.step // 3 if msg.step else msg.width, 3)[:, :msg.width]
        return img[..., ::-1].copy() if enc == "bgr8" else img.copy()
    if enc in ("16uc1", "mono16", "32fc1"):
        return buf.reshape(msg.height, msg.width).copy()
    raise ValueError(f"unsupported image encoding {msg.encoding!r}")


def read_bag(path: str, topics: Iterable[str]) -> Tuple[Dict[str, List[Tuple[int, object]]], Dict[str, str]]:
    """{topic: [(bag receive time ns, deserialised message), ...]} for the requested topics present in the bag, and
    {topic: type} for every topic of the bag. Needs a sourced ROS 2 environment (rosbag2_py, rclpy)."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id="sqlite3"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    want = sorted(set(topics) & set(types))
    r.set_filter(rosbag2_py.StorageFilter(topics=want))
    cls = {t: get_message(types[t]) for t in want}
    out: Dict[str, List[Tuple[int, object]]] = {t: [] for t in want}
    while r.has_next():
        topic, data, t = r.read_next()
        out[topic].append((int(t), deserialize_message(data, cls[topic])))
    return out, types


def static_transforms(msgs: Sequence[Tuple[int, object]]) -> Dict[Tuple[str, str], np.ndarray]:
    """{(parent, child): T_parent_child} from /tf_static messages."""
    out = {}
    for _, m in msgs:
        for tr in m.transforms:
            v, q = tr.transform.translation, tr.transform.rotation
            out[(tr.header.frame_id, tr.child_frame_id)] = transform_T((v.x, v.y, v.z), (q.x, q.y, q.z, q.w))
    return out

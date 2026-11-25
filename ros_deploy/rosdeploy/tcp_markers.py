"""RViz markers of the hand_tcp targets of a VLA chunk: what the policy predicted and what the queue sends to the
Cartesian controller, to look at before (or while) it is executed. Markers only: no IK, no robot animation.

Everything is in the robot base frame (robot.base_frame = rail_link), the frame of the targets on
controllers.cartesian_target_topic. One visualization_msgs/MarkerArray per chunk on viz.tcp_marker_topic (default
/entry_vla/vla_tcp_targets); its first marker is DELETEALL, so RViz shows only the newest chunk. Namespaces:
  waypoints  hand_tcp axes of ALL predicted waypoints (every one of the H = 16 of a chunk; x red, y green,
             z = approach blue), published on every policy call (DeploySession.vla_query)
  gripper    a sphere per waypoint coloured by the predicted gripper (green = open .. red = closed); the waypoints
             that will be executed (n_action_steps from the first queued one) are larger
  path       the interpolated targets that go to the controller (every control_dt_s; drawn every `path_stride`-th),
             yellow line strip; only these poses are commanded
  current    the arm's measured hand_tcp when the chunk was made (white sphere, 3 cm)
  jump       magenta line from that measured hand_tcp to the first executed waypoint (a long line = the chunk starts
             far from the arm, e.g. a frames config that does not match the checkpoint)
  label      text over the last executed waypoint: "<arm> query <q>: waypoints <a>..<b> of <H>"
RViz: Add -> MarkerArray, topic /entry_vla/vla_tcp_targets, Fixed Frame rail_link.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

AXIS_RGB = ((1.0, 0.0, 0.0), (0.0, 0.8, 0.0), (0.1, 0.3, 1.0))      # x, y, z axis colours
OPEN_RGB, CLOSED_RGB = np.array([0.1, 0.8, 0.1]), np.array([0.9, 0.1, 0.1])
PATH_RGBA = (1.0, 0.85, 0.0, 1.0)


def gripper_closedness(chunk: Dict) -> np.ndarray:
    """(H,) predicted closedness in [0, 1] (1 = closed): the policy's gripper slot when present (continuous models),
    else from the binary open flags."""
    if chunk.get("gripper_pred") is not None:
        return np.clip(np.asarray(chunk["gripper_pred"], float), 0.0, 1.0)
    return 1.0 - np.asarray(chunk["gripper_open"], float)


def marker_specs(T_wp: np.ndarray, first: int, n_exec: int, closed: Sequence[float],
                 fine: Optional[np.ndarray] = None, T_now: Optional[np.ndarray] = None, label: str = "",
                 axis_len: float = 0.03, path_stride: int = 10) -> List[Dict]:
    """Plain-python description of the markers (no ROS types; to_marker_array converts them).

    T_wp (H, 4, 4) predicted hand_tcp waypoints in the base frame; waypoints first .. first + n_exec - 1 are the ones
    the queue executes; closed (H,) gripper closedness; fine (N, 4, 4) the interpolated targets sent to the controller.
    Each spec: {ns, id, type: line_list | line_strip | sphere_list | sphere | text, points (n, 3), colors (n, 4) or
    color (4,), scale (3,), text?}."""
    T_wp = np.asarray(T_wp, float)
    H = len(T_wp)
    lo, hi = int(first), min(int(first) + int(n_exec), H)        # executed waypoint range [lo, hi)
    specs: List[Dict] = []
    # 1) axes of all H waypoints, all opaque: 3 segments (origin -> origin + axis_len * axis) per waypoint
    pts, cols = [], []
    for T in T_wp:
        for ax in range(3):
            pts += [T[:3, 3], T[:3, 3] + axis_len * T[:3, ax]]
            cols += [(*AXIS_RGB[ax], 1.0)] * 2
    specs.append({"ns": "waypoints", "id": 0, "type": "line_list", "points": np.array(pts),
                  "colors": np.array(cols), "scale": (0.003, 0.0, 0.0)})
    # 2) gripper prediction per waypoint: colour interpolated open (green) -> closed (red); two sphere lists so the
    #    executed waypoints [lo, hi) are drawn larger than the rest of the chunk (a sphere list has one size)
    c = np.clip(np.asarray(closed, float), 0.0, 1.0)
    rgba = np.c_[OPEN_RGB[None] * (1 - c[:, None]) + CLOSED_RGB[None] * c[:, None], np.full(H, 0.9)]
    ex = (np.arange(H) >= lo) & (np.arange(H) < hi)
    for i, (mask, d) in enumerate(((ex, 0.016), (~ex, 0.009))):
        if mask.any():
            specs.append({"ns": "gripper", "id": i, "type": "sphere_list", "points": T_wp[mask, :3, 3],
                          "colors": rgba[mask], "scale": (d, d, d)})
    # 3) the commanded path (every path_stride-th fine target + the last one)
    if fine is not None and len(fine):
        P = np.asarray(fine, float)[:, :3, 3]
        idx = sorted(set(range(0, len(P), max(int(path_stride), 1))) | {len(P) - 1})
        specs.append({"ns": "path", "id": 0, "type": "line_strip", "points": P[idx], "color": PATH_RGBA,
                      "scale": (0.004, 0.0, 0.0)})
    # 4) where the arm was when the chunk was made, and the jump from there to the first executed waypoint
    if T_now is not None:
        p_now = np.asarray(T_now, float)[:3, 3]
        specs.append({"ns": "current", "id": 0, "type": "sphere", "points": p_now[None],
                      "color": (1.0, 1.0, 1.0, 0.9), "scale": (0.03, 0.03, 0.03)})
        if hi > lo:
            specs.append({"ns": "jump", "id": 0, "type": "line_strip", "points": np.stack([p_now, T_wp[lo, :3, 3]]),
                          "color": (1.0, 0.0, 1.0, 1.0), "scale": (0.004, 0.0, 0.0)})
    # 5) label over the last executed waypoint
    if label and hi > lo:
        specs.append({"ns": "label", "id": 0, "type": "text", "points": (T_wp[hi - 1, :3, 3] + [0, 0, 0.05])[None],
                      "color": (1.0, 1.0, 1.0, 1.0), "scale": (0.0, 0.0, 0.025), "text": label})
    return specs


def to_marker_array(specs: List[Dict], frame: str, stamp):
    """specs -> visualization_msgs/MarkerArray (DELETEALL first, so the previous chunk disappears)."""
    from geometry_msgs.msg import Point
    from std_msgs.msg import ColorRGBA
    from visualization_msgs.msg import Marker, MarkerArray
    types = {"line_list": Marker.LINE_LIST, "line_strip": Marker.LINE_STRIP, "sphere_list": Marker.SPHERE_LIST,
             "sphere": Marker.SPHERE, "text": Marker.TEXT_VIEW_FACING}
    out = MarkerArray()
    clear = Marker()
    clear.header.frame_id, clear.action = frame, Marker.DELETEALL
    out.markers.append(clear)
    for s in specs:
        m = Marker()
        m.header.frame_id, m.header.stamp = frame, stamp
        m.ns, m.id, m.type, m.action = s["ns"], int(s["id"]), types[s["type"]], Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = map(float, s["scale"])
        if s["type"] in ("sphere", "text"):                       # single-pose markers: the point is the pose
            p = s["points"][0]
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, p)
        else:
            m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in s["points"]]
        if "colors" in s:
            m.colors = [ColorRGBA(r=float(c[0]), g=float(c[1]), b=float(c[2]), a=float(c[3])) for c in s["colors"]]
            m.color.a = 1.0
        else:
            r, g, b, a = map(float, s["color"])
            m.color = ColorRGBA(r=r, g=g, b=b, a=a)
        if s["type"] == "text":
            m.text = s["text"]
        out.markers.append(m)
    return out


class TcpMarkerPublisher:
    """Publishes marker_specs of a chunk on viz.tcp_marker_topic (latched, so RViz started later still gets it)."""

    def __init__(self, io, cfg: Dict):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from visualization_msgs.msg import MarkerArray
        v = cfg.get("viz", {}) or {}
        self.io, self.frame = io, cfg["robot"]["base_frame"]
        self.topic = v.get("tcp_marker_topic", "/entry_vla/vla_tcp_targets")
        self.axis_len = float(v.get("tcp_axis_len_m", 0.03))
        self.path_stride = int(v.get("tcp_path_stride", 10))
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = io.node.create_publisher(MarkerArray, self.topic, qos)

    def publish(self, chunk: Dict, first: int, n_exec: int, fine: Optional[np.ndarray] = None,
                T_now: Optional[np.ndarray] = None, label: str = "") -> None:
        specs = marker_specs(chunk["T_rail_handtcp"], first, n_exec, gripper_closedness(chunk), fine, T_now, label,
                             self.axis_len, self.path_stride)
        self.pub.publish(to_marker_array(specs, self.frame, self.io.node.get_clock().now().to_msg()))

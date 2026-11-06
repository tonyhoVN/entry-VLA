"""Commands: controller switching, MoveIt (Python action clients of the running move_group) and Cartesian targets.

* Free motion: ``<arm>_arm_controller`` (JointTrajectoryController) executes MoveIt plans. Planning and execution use
  move_group's actions ``/move_action`` (moveit_msgs/MoveGroup, plan only) and ``/execute_trajectory``. This is pure
  rclpy: moveit_py is not installed on this machine, and nothing here needs C++.
* VLA phase: ``<arm>_cartesian_controller`` (crisp WholeBodyController) tracks ``geometry_msgs/PoseStamped`` targets
  of ``<arm>_fr3_hand_tcp`` in ``rail_link`` on ``/<arm>_cartesian_controller/target_pose``.
* Gripper: MoveIt group ``<arm>_hand``, SRDF named state ``open`` / ``close``.
The two arm controllers claim the same joints, so the phase switch deactivates one and activates the other in one
STRICT switch_controller call.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .frames import check_target, pose_from_T


def wait_future(future, timeout_s: float, what: str):
    """Block a notebook cell on an rclpy future (the node spins in RobotIO's executor thread)."""
    t0 = time.monotonic()
    while not future.done():
        if time.monotonic() - t0 > timeout_s:
            raise TimeoutError(f"{what}: no answer in {timeout_s} s")
        time.sleep(0.005)
    return future.result()


# ===================================================================== controllers
class ControllerSwitcher:
    def __init__(self, io, cfg: Dict):
        from controller_manager_msgs.srv import ListControllers, SwitchController
        self.io, self.cfg = io, cfg
        cm = cfg["controllers"]["manager"]
        self.list_cli = io.node.create_client(ListControllers, f"{cm}/list_controllers")
        self.switch_cli = io.node.create_client(SwitchController, f"{cm}/switch_controller")
        self._srv = (ListControllers, SwitchController)

    def states(self, timeout_s: float = 5.0) -> Dict[str, str]:
        if not self.list_cli.wait_for_service(timeout_sec=timeout_s):
            raise TimeoutError("controller_manager list_controllers not available")
        res = wait_future(self.list_cli.call_async(self._srv[0].Request()), timeout_s, "list_controllers")
        return {c.name: c.state for c in res.controller}

    def switch(self, activate: Sequence[str], deactivate: Sequence[str], timeout_s: float = 5.0) -> None:
        """One STRICT switch; already-active / already-inactive names are dropped first (STRICT would refuse them)."""
        st = self.states(timeout_s)
        act = [c for c in activate if st.get(c) != "active"]
        deact = [c for c in deactivate if st.get(c) == "active"]
        missing = [c for c in list(activate) + list(deactivate) if c not in st]
        if missing:
            raise RuntimeError(f"controllers not loaded: {missing} (loaded: {sorted(st)})")
        if not act and not deact:
            return
        req = self._srv[1].Request()
        req.activate_controllers, req.deactivate_controllers = act, deact
        req.strictness, req.activate_asap = self._srv[1].Request.STRICT, True
        req.timeout.sec = int(timeout_s)
        res = wait_future(self.switch_cli.call_async(req), timeout_s + 2.0, "switch_controller")
        if not res.ok:
            raise RuntimeError(f"switch_controller refused: activate {act}, deactivate {deact}")

    def to_phase(self, phase: str, arm: str) -> Dict[str, str]:
        """phase 'free' = arm trajectory controller active; 'vla' = arm Cartesian controller active."""
        c = self.cfg["controllers"]
        traj, cart = c["trajectory"].format(arm=arm), c["cartesian"].format(arm=arm)
        if phase == "free":
            self.switch([traj], [cart])
        elif phase == "vla":
            self.switch([cart], [traj])
        else:
            raise ValueError(f"phase must be free or vla, got {phase!r}")
        st = self.states()
        return {traj: st[traj], cart: st[cart]}


# ===================================================================== MoveIt
def srdf_group_states(srdf_xml: str) -> Dict[Tuple[str, str], Dict[str, float]]:
    """{(group, state): {joint: value}} from SRDF <group_state> elements."""
    out = {}
    for gs in ET.fromstring(srdf_xml).iter("group_state"):
        out[(gs.get("group"), gs.get("name"))] = {j.get("name"): float(j.get("value")) for j in gs.iter("joint")}
    return out


class MoveItClient:
    def __init__(self, io, cfg: Dict):
        from moveit_msgs.action import ExecuteTrajectory, MoveGroup
        from rclpy.action import ActionClient
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

        self.io, self.cfg, self.m = io, cfg, cfg["moveit"]
        self.move = ActionClient(io.node, MoveGroup, self.m["move_action"])
        self.execute_cli = ActionClient(io.node, ExecuteTrajectory, self.m["execute_action"])
        self._types = (MoveGroup, ExecuteTrajectory)
        self.named: Dict[Tuple[str, str], Dict[str, float]] = {}
        # SRDF named states (open / close / ready) from the latched /robot_description_semantic
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        io.node.create_subscription(String, self.m["semantic_topic"], self._on_srdf, latched)
        self._gripper_goal = {}

    def _on_srdf(self, msg):
        self.named = srdf_group_states(msg.data)

    def wait_ready(self, timeout_s: float = 10.0) -> None:
        if not self.move.wait_for_server(timeout_sec=timeout_s):
            raise TimeoutError(f"{self.m['move_action']} not available: is move_group running?")
        if not self.execute_cli.wait_for_server(timeout_sec=timeout_s):
            raise TimeoutError(f"{self.m['execute_action']} not available")
        t0 = time.monotonic()
        while not self.named and time.monotonic() - t0 < timeout_s:
            time.sleep(0.05)
        if not self.named:
            raise TimeoutError(f"no SRDF on {self.m['semantic_topic']}")

    # ---------------------------------------------------------------- goals
    def _request(self, group: str, goal, plan_only: bool, vel: float, acc: float):
        from moveit_msgs.msg import Constraints  # noqa: F401  (type of goal)
        g = self._types[0].Goal()
        r = g.request
        r.group_name, r.goal_constraints = group, [goal]
        r.num_planning_attempts = int(self.m["planning_attempts"])
        r.allowed_planning_time = float(self.m["planning_time_s"])
        r.max_velocity_scaling_factor, r.max_acceleration_scaling_factor = float(vel), float(acc)
        if self.m.get("planner_id"):
            r.planner_id = self.m["planner_id"]
        r.start_state.is_diff = True                  # plan from the current robot state
        g.planning_options.plan_only = plan_only
        g.planning_options.planning_scene_diff.is_diff = True
        g.planning_options.planning_scene_diff.robot_state.is_diff = True
        return g

    def pose_goal(self, link: str, T_rail_link: np.ndarray):
        """Position (sphere, pos_tol) + orientation (rot_tol per axis) constraints of ``link`` in rail_link."""
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import BoundingVolume, Constraints, OrientationConstraint, PositionConstraint
        from shape_msgs.msg import SolidPrimitive
        p, q = pose_from_T(T_rail_link)
        base = self.cfg["robot"]["base_frame"]
        pc = PositionConstraint()
        pc.header.frame_id, pc.link_name, pc.weight = base, link, 1.0
        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[float(self.m["pos_tol_m"])])
        center = Pose()
        center.position.x, center.position.y, center.position.z = map(float, p)
        center.orientation.w = 1.0
        pc.constraint_region = BoundingVolume(primitives=[sphere], primitive_poses=[center])
        oc = OrientationConstraint()
        oc.header.frame_id, oc.link_name, oc.weight = base, link, 1.0
        oc.orientation.x, oc.orientation.y, oc.orientation.z, oc.orientation.w = map(float, q)
        tol = float(self.m["rot_tol_rad"])
        oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = tol
        return Constraints(position_constraints=[pc], orientation_constraints=[oc])

    def joint_goal(self, joints: Dict[str, float], tol: float = 0.005):
        from moveit_msgs.msg import Constraints, JointConstraint
        return Constraints(joint_constraints=[JointConstraint(joint_name=j, position=float(v), tolerance_above=tol,
                                                              tolerance_below=tol, weight=1.0)
                                              for j, v in joints.items()])

    def _send(self, goal, timeout_s: float):
        handle = wait_future(self.move.send_goal_async(goal), 10.0, "MoveGroup goal")
        if not handle.accepted:
            raise RuntimeError("move_group rejected the goal")
        return wait_future(handle.get_result_async(), timeout_s, "MoveGroup result").result

    def plan_pose(self, arm: str, T_rail_handtcp: np.ndarray) -> Dict:
        """Plan (no execution) the arm group to a hand_tcp pose. Returns ok, error code, trajectory, timing."""
        group, link = self.m["arm_group"].format(arm=arm), self.cfg["robot"]["tcp_link"].format(arm=arm)
        goal = self._request(group, self.pose_goal(link, T_rail_handtcp), True,
                             self.m["velocity_scaling"], self.m["acceleration_scaling"])
        t0 = time.perf_counter()
        res = self._send(goal, float(self.m["planning_time_s"]) + 10.0)
        jt = res.planned_trajectory.joint_trajectory
        dur = jt.points[-1].time_from_start if jt.points else None
        return {"ok": res.error_code.val == 1, "error_code": int(res.error_code.val), "trajectory": res.planned_trajectory,
                "n_points": len(jt.points), "duration_s": (dur.sec + 1e-9 * dur.nanosec) if dur else 0.0,
                "planning_time_s": float(res.planning_time), "wall_s": time.perf_counter() - t0}

    def execute(self, trajectory, timeout_s: float = 60.0) -> Dict:
        """Execute a planned RobotTrajectory through the active trajectory controller (blocks)."""
        g = self._types[1].Goal()
        g.trajectory = trajectory
        handle = wait_future(self.execute_cli.send_goal_async(g), 10.0, "ExecuteTrajectory goal")
        if not handle.accepted:
            raise RuntimeError("execute_trajectory rejected the goal")
        res = wait_future(handle.get_result_async(), timeout_s, "ExecuteTrajectory result").result
        return {"ok": res.error_code.val == 1, "error_code": int(res.error_code.val)}

    def move_named(self, group: str, state: str, wait: bool = True, timeout_s: float = 30.0) -> Optional[Dict]:
        """Plan + execute a group to an SRDF named state in one MoveGroup goal. wait=False returns at once (the
        gripper command during the VLA phase must not stall the Cartesian stream); ``gripper_done`` checks it."""
        if (group, state) not in self.named:
            raise KeyError(f"SRDF has no state {state!r} for group {group!r} (has {sorted(self.named)})")
        goal = self._request(group, self.joint_goal(self.named[(group, state)]), False,
                             self.m["gripper_velocity_scaling"], self.m["gripper_velocity_scaling"])
        if not wait:
            self._gripper_goal[group] = self.move.send_goal_async(goal)
            return None
        res = self._send(goal, timeout_s)
        return {"ok": res.error_code.val == 1, "error_code": int(res.error_code.val)}

    def gripper(self, arm: str, state: str, wait: bool = True):
        return self.move_named(self.m["hand_group"].format(arm=arm), state, wait)

    def ready(self, wait: bool = True):
        """Both arms to the SRDF 'ready' state (group dual_arm)."""
        return self.move_named(self.m["ready_group"], self.m["ready_state"], wait, timeout_s=60.0)


# ===================================================================== Cartesian targets
class CartesianCommander:
    """Publishes hand_tcp targets (rail_link) to an arm's Cartesian controller, with step / workspace checks."""

    def __init__(self, io, cfg: Dict):
        from geometry_msgs.msg import PoseStamped
        self.io, self.cfg = io, cfg
        self.pub = {a: io.node.create_publisher(PoseStamped, cfg["controllers"]["cartesian_target_topic"].format(arm=a), 1)
                    for a in ("left", "right")}
        self._msg = PoseStamped
        self.last: Dict[str, np.ndarray] = {}
        self.log: List[Dict] = []

    def publish(self, arm: str, T_rail_handtcp: np.ndarray, check: bool = True) -> None:
        if check:
            # the first target of a phase is checked against the measured TCP
            check_target(self.last.get(arm, self.io.tcp(arm)), T_rail_handtcp, self.cfg["safety"])
        p, q = pose_from_T(T_rail_handtcp)
        m = self._msg()
        m.header.frame_id = self.cfg["robot"]["base_frame"]
        m.header.stamp = self.io.node.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, p)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = map(float, q)
        self.pub[arm].publish(m)
        self.last[arm] = np.asarray(T_rail_handtcp, float).copy()

    def hold(self, arm: str) -> np.ndarray:
        """Target = measured TCP (sent before and after a phase so the controller has no stale target)."""
        T = self.io.tcp(arm)
        self.last.pop(arm, None)
        self.publish(arm, T, check=False)
        return T

    def stream(self, arm: str, targets: Sequence[np.ndarray], dt: float, on_step=None) -> None:
        """Publish waypoints every ``dt`` seconds of node time (each re-sent until its slot ends)."""
        for k, T in enumerate(targets):
            t_end = self.io.now() + float(dt)
            self.publish(arm, T)
            if on_step is not None:
                on_step(k)
            resend = float(self.cfg["controllers"].get("resend_period_s", 0.0))
            while self.io.now() < t_end:
                time.sleep(resend if resend > 0 else 0.001)
                if resend > 0 and self.io.now() < t_end:
                    self.publish(arm, T, check=False)

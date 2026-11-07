"""Commands: controller activation, MoveIt (Python, planning only for the arms) and Cartesian targets.

* Arms: only the operational-space controllers ``<arm>_cartesian_controller`` (crisp WholeBodyController) are used,
  for free motion and the VLA phase alike. They track ``geometry_msgs/PoseStamped`` targets of ``<arm>_fr3_hand_tcp``
  in ``rail_link`` on ``/<arm>_cartesian_controller/target_pose``. Both are activated once at connect (one STRICT
  switch that also deactivates ``<arm>_arm_controller``, which claims the same joints) and stay active.
* Free motion: MoveIt only plans (two Python backends, ``moveit.backend``: ``moveit_py``, MoveItCpp in this process,
  default; ``action``, move_group's ``/move_action`` plan-only goals). The plan is resampled and turned into
  Cartesian targets by rosdeploy.action_queue; the arm trajectory controllers never execute it.
* Targets of both phases go through one ActionQueue, popped every ``execution.control_dt_s`` by a QueueWorker thread
  that runs from connect to close (CartesianCommander.make_worker).
* Gripper: MoveIt group ``<arm>_hand``, SRDF named state ``open`` / ``close`` (executed by ``<arm>_hand_controller``).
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

    def arm_states(self, arms: Sequence[str] = ("left", "right")) -> Dict[str, str]:
        """States of the arms' Cartesian and trajectory controllers."""
        c, st = self.cfg["controllers"], self.states()
        names = [c[k].format(arm=a) for a in arms for k in ("cartesian", "trajectory")]
        return {n: st.get(n, "not loaded") for n in names}

    def activate_operational(self, arms: Sequence[str] = ("left", "right")) -> Dict[str, str]:
        """Cartesian controllers active, arm trajectory controllers inactive, in one STRICT switch (they claim the
        same joints). Called once at connect; nothing switches afterwards."""
        c = self.cfg["controllers"]
        self.switch([c["cartesian"].format(arm=a) for a in arms], [c["trajectory"].format(arm=a) for a in arms])
        return self.arm_states(arms)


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

    def plan_joints(self, arm: str, joints: Dict[str, float]) -> Dict:
        """Plan (no execution) the arm group to a joint goal."""
        goal = self._request(self.m["arm_group"].format(arm=arm), self.joint_goal(joints), True,
                             self.m["velocity_scaling"], self.m["acceleration_scaling"])
        t0 = time.perf_counter()
        res = self._send(goal, float(self.m["planning_time_s"]) + 10.0)
        jt = res.planned_trajectory.joint_trajectory
        dur = jt.points[-1].time_from_start if jt.points else None
        return {"ok": res.error_code.val == 1, "error_code": int(res.error_code.val), "trajectory": res.planned_trajectory,
                "n_points": len(jt.points), "duration_s": (dur.sec + 1e-9 * dur.nanosec) if dur else 0.0,
                "planning_time_s": float(res.planning_time), "wall_s": time.perf_counter() - t0}

    def plan_ready(self, arm: str) -> Dict:
        """Plan (no execution) one arm to its joints of the SRDF ready state (``moveit.ready_group/ready_state``)."""
        state = self.named[(self.m["ready_group"], self.m["ready_state"])]
        return self.plan_joints(arm, {j: v for j, v in state.items() if j.startswith(f"{arm}_")})

    def execute(self, trajectory, timeout_s: float = 60.0) -> Dict:
        """Execute a planned RobotTrajectory through its trajectory controller (blocks). Used for the hand groups
        only: arm plans go through the Cartesian action queue."""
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

    def shutdown(self) -> None:
        pass


def _error_code(err, ok: bool) -> int:
    """MoveItErrorCodes value of a moveit_py PlanSolution (msg-like ``.val`` or int-like; 99999 = FAILURE)."""
    for get in (lambda e: e.val, int):
        try:
            return int(get(err))
        except (AttributeError, TypeError, ValueError):
            pass
    return 1 if ok else 99999


class MoveItPyClient(MoveItClient):
    """Same interface as MoveItClient, but planning (and the hand execution) run in this process through the MoveIt
    Python API (moveit_py, MoveItCpp). It loads the live URDF / SRDF that move_group uses, plus the moveit config
    package's kinematics, joint limits, OMPL pipeline and controller list. Arm plans are only planned here (the
    action queue executes them through the Cartesian controllers); the hand groups execute through their
    FollowJointTrajectory controllers. move_group is not needed by this client (it may still run for RViz).

    Install: ``sudo apt install ros-humble-moveit-py`` (or ros_deploy/env/install_moveit_py.sh without sudo); shell:
    ``source ros_deploy/env/ros_env.sh``.
    """

    def __init__(self, io, cfg: Dict):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        self.io, self.cfg, self.m = io, cfg, cfg["moveit"]
        self.named: Dict[Tuple[str, str], Dict[str, float]] = {}
        self.srdf_xml: Optional[str] = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        io.node.create_subscription(String, self.m["semantic_topic"], self._on_srdf, latched)
        self.robot = None                     # MoveItPy, created in wait_ready (needs the URDF and SRDF strings)
        self._native: Dict[int, object] = {}  # id(trajectory msg) -> moveit RobotTrajectory, for execute()

    def _on_srdf(self, msg):
        self.srdf_xml = msg.data
        self.named = srdf_group_states(msg.data)

    def _config_dict(self) -> Dict:
        """ROS parameters of the MoveItCpp node: live robot model + the moveit config package's yaml files."""
        from moveit_configs_utils import MoveItConfigsBuilder
        py = self.m.get("moveit_py", {})
        b = MoveItConfigsBuilder(py.get("robot_name", "prismatic_fr3_duo"),
                                 package_name=py.get("config_package", "prismatic_fr3_duo_moveit_config"))
        b = (b.robot_description_kinematics().joint_limits()
             .trajectory_execution(file_path=py.get("controllers_file", "config/moveit_controllers.yaml"))
             .planning_pipelines(pipelines=["ompl"]))
        mc = b._MoveItConfigsBuilder__moveit_configs           # builder pieces, without its own xacro run
        d: Dict = {}
        for part in (mc.robot_description_kinematics, mc.joint_limits, mc.trajectory_execution, mc.planning_pipelines):
            d.update(part)
        # optional override of MoveIt's start-state check (config comment explains the Isaac value)
        for k in ("allowed_start_tolerance", "allowed_execution_duration_scaling"):
            if py.get(k) is not None:
                d["trajectory_execution"][k] = float(py[k])
        # the same model as move_group: the URDF / SRDF strings it publishes
        d["robot_description"], d["robot_description_semantic"] = self.io.urdf_xml, self.srdf_xml
        # MoveItCpp reads planning_pipelines.pipeline_names (the builder writes a plain list)
        d["planning_pipelines"] = {"pipeline_names": ["ompl"]}
        d["planning_scene_monitor_options"] = {
            "name": "planning_scene_monitor", "robot_description": "robot_description",
            "joint_state_topic": self.cfg["robot"]["joint_states_topic"],
            "attached_collision_object_topic": "/rosdeploy_moveit_py/planning_scene_monitor",
            "publish_planning_scene_topic": "/rosdeploy_moveit_py/publish_planning_scene",
            "monitored_planning_scene_topic": "/rosdeploy_moveit_py/monitored_planning_scene",
            "wait_for_initial_state_timeout": 10.0}
        d["plan_request_params"] = {
            "planning_attempts": int(self.m["planning_attempts"]), "planning_pipeline": "ompl",
            "planning_time": float(self.m["planning_time_s"]),
            "max_velocity_scaling_factor": float(self.m["velocity_scaling"]),
            "max_acceleration_scaling_factor": float(self.m["acceleration_scaling"])}
        d["use_sim_time"] = bool(self.cfg["ros"]["use_sim_time"])
        # Humble race: with sim time, the /clock subscription declares these QoS parameters after the planning scene
        # monitor has added a parameter callback that rejects undeclared names -> InvalidParameterValueException
        # (abort). Declaring them up front, at rclcpp::ClockQoS's values, makes the later declaration a plain get.
        d["qos_overrides"] = {"/clock": {"subscription": {"depth": 1, "durability": "volatile",
                                                         "history": "keep_last", "reliability": "best_effort"}}}
        return d

    def wait_ready(self, timeout_s: float = 10.0) -> None:
        try:
            from moveit.planning import MoveItPy
        except ImportError as e:
            raise ImportError("moveit_py not importable: source ros_deploy/env/ros_env.sh (or set moveit.backend: "
                              "action to use move_group's actions)") from e
        t0 = time.monotonic()
        while (self.srdf_xml is None or self.io.urdf_xml is None) and time.monotonic() - t0 < timeout_s:
            time.sleep(0.05)
        if self.srdf_xml is None or self.io.urdf_xml is None:
            raise TimeoutError(f"no URDF / SRDF on {self.cfg['robot']['description_topic']} / {self.m['semantic_topic']}")
        if self.robot is None:
            self.robot = MoveItPy(node_name="rosdeploy_moveit_py", config_dict=self._config_dict(),
                                  provide_planning_service=False)

    def _params(self, vel: float, acc: float):
        from moveit.planning import PlanRequestParameters
        p = PlanRequestParameters(self.robot)
        p.planning_pipeline, p.planner_id = "ompl", self.m.get("planner_id") or ""
        p.planning_attempts, p.planning_time = int(self.m["planning_attempts"]), float(self.m["planning_time_s"])
        p.max_velocity_scaling_factor, p.max_acceleration_scaling_factor = float(vel), float(acc)
        return p

    def _plan(self, group: str, vel: float, acc: float, constraints=None, named: Optional[str] = None) -> Dict:
        """Plan ``group`` from the current state to the goal constraints or SRDF state (no execution)."""
        pc = self.robot.get_planning_component(group)
        pc.set_start_state_to_current_state()
        if named is not None:
            pc.set_goal_state(configuration_name=named)
        else:
            pc.set_goal_state(motion_plan_constraints=[constraints])
        t0 = time.perf_counter()
        sol = pc.plan(self._params(vel, acc))
        wall = time.perf_counter() - t0
        ok = bool(sol) and sol.trajectory is not None
        code = _error_code(sol.error_code, ok)
        msg = sol.trajectory.get_robot_trajectory_msg() if ok else None
        if ok:
            # keep the native trajectory (and the msg, so its id stays unique) for execute(); newest 16 plans
            self._native[id(msg)] = (msg, group, sol.trajectory)
            while len(self._native) > 16:
                self._native.pop(next(iter(self._native)))
        jt = msg.joint_trajectory if ok else None
        dur = jt.points[-1].time_from_start if ok and jt.points else None
        return {"ok": ok, "error_code": code, "trajectory": msg, "n_points": len(jt.points) if ok else 0,
                "duration_s": (dur.sec + 1e-9 * dur.nanosec) if dur else 0.0, "planning_time_s": wall, "wall_s": wall}

    def seeded_ik(self, group: str, link: str, T_rail_link: np.ndarray) -> Optional[np.ndarray]:
        """IK of ``link`` at the pose (rail_link = the robot model frame), seeded with the current joint state, so the
        solution is the nearby configuration. None when IK fails."""
        from geometry_msgs.msg import Pose
        from moveit.core.robot_state import RobotState
        # copy the monitored current state as the seed
        with self.robot.get_planning_scene_monitor().read_only() as scene:
            cur = scene.current_state
            seed = RobotState(self.robot.get_robot_model())
            seed.joint_positions = cur.joint_positions
        p, q = pose_from_T(T_rail_link)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, p)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, q)
        if not seed.set_from_ik(group, pose, link, float(self.m.get("ik_timeout_s", 0.1))):
            return None
        return np.asarray(seed.get_joint_group_positions(group), float).ravel()

    def plan_pose(self, arm: str, T_rail_handtcp: np.ndarray) -> Dict:
        """Plan the arm to a hand_tcp pose. pose_goal 'ik_seeded' (default): seeded IK -> joint goal (nearest
        configuration; OMPL's own pose-goal sampling picks random IK branches, up to 2.5 rad away on Isaac even for
        the current pose). Falls back to the pose constraints if IK fails. 'constraints': pose constraints only."""
        group, link = self.m["arm_group"].format(arm=arm), self.cfg["robot"]["tcp_link"].format(arm=arm)
        vel, acc = self.m["velocity_scaling"], self.m["acceleration_scaling"]
        if self.m.get("pose_goal", "ik_seeded") == "ik_seeded":
            q = self.seeded_ik(group, link, T_rail_handtcp)
            if q is not None:
                names = self.robot.get_robot_model().get_joint_model_group(group).active_joint_model_names
                r = self._plan(group, vel, acc, constraints=self.joint_goal(dict(zip(names, q))))
                return {**r, "goal": "ik_seeded"}
        r = self._plan(group, vel, acc, constraints=self.pose_goal(link, T_rail_handtcp))
        return {**r, "goal": "constraints"}

    def execute(self, trajectory, timeout_s: float = 60.0, blocking: bool = True) -> Dict:
        if id(trajectory) not in self._native:
            raise RuntimeError("moveit_py executes only plans made by this client (plan again)")
        _, group, rt = self._native[id(trajectory)]
        st = self.robot.execute(group, rt, blocking=blocking)
        status = str(getattr(st, "status", st))
        return {"ok": (not blocking) or status.upper().endswith("SUCCEEDED"), "status": status}

    def move_named(self, group: str, state: str, wait: bool = True, timeout_s: float = 30.0) -> Optional[Dict]:
        """Plan + execute ``group`` to an SRDF state. wait=False plans (short, joint goal) and starts the execution
        without waiting, so the Cartesian stream keeps its period."""
        if (group, state) not in self.named:
            raise KeyError(f"SRDF has no state {state!r} for group {group!r} (has {sorted(self.named)})")
        v = self.m["gripper_velocity_scaling"] if group != self.m["ready_group"] else self.m["velocity_scaling"]
        r = self._plan(group, v, v, named=state)
        if not r["ok"]:
            return {"ok": False, "error_code": r["error_code"]}
        ex = self.execute(r["trajectory"], timeout_s, blocking=wait)
        return {**ex, "error_code": r["error_code"]} if wait else None

    def plan_joints(self, arm: str, joints: Dict[str, float]) -> Dict:
        """Plan (no execution) the arm group from the current state to a joint goal."""
        return self._plan(self.m["arm_group"].format(arm=arm), self.m["velocity_scaling"],
                          self.m["acceleration_scaling"], constraints=self.joint_goal(joints))

    def shutdown(self) -> None:
        # Stop MoveItCpp's node, but keep the object: on Humble, destroying MoveItPy (TrajectoryExecutionManager's
        # node) segfaults. check_deploy.py ends with os._exit for the same reason.
        if self.robot is not None and not getattr(self, "_stopped", False):
            self.robot.shutdown()
            self._stopped = True


def make_moveit(io, cfg: Dict):
    """moveit.backend: moveit_py (MoveIt Python API, in process) | action (move_group's action servers)."""
    backend = cfg["moveit"].get("backend", "moveit_py")
    if backend == "moveit_py":
        return MoveItPyClient(io, cfg)
    if backend == "action":
        return MoveItClient(io, cfg)
    raise ValueError(f"moveit.backend must be moveit_py or action, got {backend!r}")


# ===================================================================== Cartesian targets
class CartesianCommander:
    """Publishes hand_tcp targets (rail_link) to the arms' Cartesian controllers, with step / workspace checks, and
    runs the action queue (one pop per arm every step_dt_s)."""

    def __init__(self, io, cfg: Dict):
        from geometry_msgs.msg import PoseStamped
        self.io, self.cfg = io, cfg
        self.pub = {a: io.node.create_publisher(PoseStamped, cfg["controllers"]["cartesian_target_topic"].format(arm=a), 1)
                    for a in ("left", "right")}
        self._msg = PoseStamped
        self.last: Dict[str, np.ndarray] = {}
        self.log: List[Dict] = []

    def publish(self, arm: str, T_rail_handtcp: np.ndarray, check: bool = True, elapsed_s: Optional[float] = None) -> None:
        """Send one target. The step limits (safety.max_step_m / max_step_rad) are per execution.step_dt_s; a target
        sent ``elapsed_s`` after the previous one may step that fraction of the limit, times safety.interp_margin
        (interpolation can be locally faster than the waypoint spacing), at most the full limit. None = full limit."""
        if check:
            s = self.cfg["safety"]
            if elapsed_s is not None:
                scale = min(1.0, float(elapsed_s) / float(self.cfg["execution"]["step_dt_s"])
                            * float(s.get("interp_margin", 2.0)))
                s = dict(s, max_step_m=float(s["max_step_m"]) * scale, max_step_rad=float(s["max_step_rad"]) * scale)
            # the first target of a phase is checked against the measured TCP
            check_target(self.last.get(arm, self.io.tcp(arm)), T_rail_handtcp, s)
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

    def make_worker(self, queue, dt: float, on_gripper=None):
        """The QueueWorker thread that pops ``queue`` every ``dt`` (execution.control_dt_s) of node time into these
        publishers (on a SafetyError the arms hold their measured pose and the queue is cleared)."""
        from .action_queue import QueueWorker
        return QueueWorker(queue, self.publish, self.hold, self.io.now, dt, on_gripper,
                           resend=lambda arm, T: self.publish(arm, T, check=False),
                           resend_period_s=float(self.cfg["controllers"].get("resend_period_s", 0.0)))

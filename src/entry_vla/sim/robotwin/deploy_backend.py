"""RoboTwin 2.0 backend for deployment (scripts/deploy/run_robotwin_deploy.py), fr3-duo embodiment.

The task env is built by RoboTwin's own scripts/collect_data.py (same task config, embodiment, cameras and seeds as the
demonstrations); this adapter only resets it by seed, steps it with absolute TCP targets and reads observations.

Commands. Each control step takes one absolute TCP target per arm (sim.contracts.BimanualTcpCommand, gripper 1 = open):
  * RoboTwin's cuRobo MotionGen (robot.<arm>_plan_path, the planner the demos used; collision world = the table only,
    the other arm is ignored) plans a joint path from the current joints to the target, and the joint drives track it.
    cuRobo's goal is RoboTwin's end pose, which sits TCP_TO_END_M behind the TCP along the hand x axis
    (envs/robot/robot.py _trans_endpose); the conversion keeps the rotation.
  * A target within small_move_m / small_move_rad of the measured TCP (a VLA waypoint) is executed in exactly one
    control period of steps_per_action physics steps (the demo frame spacing, 15 x 4 ms = 0.06 s, which is also the
    pi0.5 skill policy's action spacing): the planned joint path is resampled to that many points. A larger move (a
    transit) runs at cuRobo's own time parametrisation (one path point per physics step), at least one control period.
  * A target equal to the previous one, or within hold_tol of the measured TCP, holds the joint drive targets.
  * A failed plan holds the arm for that step; failures are counted in obs.backend_info['plan_failures'].
  * ``plan_to`` (used by RoboTwinCuroboPlanner) plans before the move and keeps the path, so a transit that cannot be
    planned fails as a planning failure, not as "did not arrive". That path (a transit or a park leg) runs over as
    many control steps as it needs, steps_per_action physics steps (one observation, one video frame) per control
    step; obs.backend_info['path_remaining'][arm] counts its physics steps still to run, and the runtime keeps the
    skill in transit until it is 0. A different target for that arm cancels the rest of the path.
  * Held objects: when a stored path starts with the arm's gripper commanded closed (< 0.5), it is slowed down by
    held_time_scale (path resampled to that many times as many points; same geometry, lower speeds and accelerations),
    so a grasped object is less likely to slip out during the carry.
  * Ready pose (``ready_joints``, 7 joint angles per arm, rad): after reset both arms drive there in joint space
    (cosine-profile interpolation at <= ready_joint_speed rad/s, gripper open, no collision check), so every episode
    starts at the ready configuration instead of the embodiment's homestate; the steps are recorded in
    ``ready_info``. A later planner goal equal to the TCP measured at the ready pose (the runtime's park 'home') is
    reached by the same joint-space interpolation to ``ready_joints`` (not by cuRobo), so the arm retreats to the
    ready configuration itself, not only to its TCP.
The gripper target is applied every physics step through robot.set_gripper (RoboTwin's normalised value, 1 = open).

Observations: TCP = robot.get_<arm>_tcp_pose() (xyz + quaternion wxyz -> 4x4), arm joints and velocities, gripper
width = sum of the two finger joints (m), RGB of head_camera / left_camera / right_camera with intrinsics and
camera-to-world (OpenGL model matrix -> OpenCV axes). No depth per step.
Live RGB-D at the first frame (``live_rgbd_at_reset``, default false, so other tasks are unchanged): right after
``setup_demo``, before the ready move, the arms are at the embodiment's homestate as in demo frame 0 (the frame the
entry-pose model is trained on). That observation also gets depth: RoboTwin's camera depth (mm, float64, 0 = no
surface) -> float32 metres + valid mask (finite and > 0) on every camera, with K and T_WC per camera. The same arrays
are kept in ``frame0_rgbd`` in the entry model's frame-0 format (entry_vla.robotwin_frame0_rgbd/1, camera names head /
left_wrist / right_wrist; ``save_frame0`` writes it). Simulator depth (RGB-D); real depth is unconfirmed.
Oracle namespace (labelling / diagnostics only): task success (env.check_success()), and 'diagnostics' = positions of
the task's actors, which actors touch each arm's links, and each gripper's width.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ...deploy.components import ArmPlanner
from ...geometry.rotations import geodesic_angle, matrix_to_quat, quat_to_matrix
from ..base import SimBackend
from ..contracts import ARMS, ArmState, BackendCapabilities, BimanualTcpCommand, CameraFrame, Observation, StepResult

TCP_TO_END_M = 0.12                   # RoboTwin: TCP = end pose + 0.12 m along the hand x axis
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
FRAME0_FORMAT = "entry_vla.robotwin_frame0_rgbd/1"     # = data.robotwin_entry.FRAME0_FORMAT (entry-pose model input)
FRAME0_NAMES = {"head_camera": "head", "left_camera": "left_wrist", "right_camera": "right_wrist"}


def depth_mm_to_m(depth_mm) -> Tuple[np.ndarray, np.ndarray]:
    """RoboTwin camera depth (mm, 0 = no surface) -> (float32 metres with 0 where invalid, valid mask)."""
    d = np.asarray(depth_mm, np.float64) / 1000.0
    valid = np.isfinite(d) & (d > 0)
    return np.where(valid, d, 0.0).astype(np.float32), valid


def rgbd_arrays(cam_obs: Dict[str, Dict[str, Any]], depth: Dict[str, Dict[str, Any]],
                cameras: Tuple[str, ...]) -> Dict[str, np.ndarray]:
    """RoboTwin get_obs()['observation'] (rgb, intrinsic_cv, cam2world_gl per camera) + cameras.get_depth() ->
    arrays in the frame-0 format of scripts/entry_model/render_robotwin_frame0_rgbd.py (load with
    data.robotwin_entry.load_frame0). A requested camera without depth raises (no substitution)."""
    out, names = {}, []
    for rt_name in cameras:
        c, d = cam_obs.get(rt_name), depth.get(rt_name)
        if c is None or d is None or "depth" not in d or "rgb" not in c:
            raise ValueError(f"camera {rt_name!r}: no rgb or depth in the RoboTwin observation")
        cam = FRAME0_NAMES[rt_name]
        names.append(cam)
        out[f"rgb/{cam}"] = np.asarray(c["rgb"], np.uint8)
        out[f"depth/{cam}"], out[f"valid/{cam}"] = depth_mm_to_m(d["depth"])
        out[f"K/{cam}"] = np.asarray(c["intrinsic_cv"], np.float64)
        out[f"T_WC/{cam}"] = np.asarray(c["cam2world_gl"], np.float64) @ GL_TO_CV
    out["cameras"] = np.array(names)
    out["format"], out["depth_units"] = np.array(FRAME0_FORMAT), np.array("m")
    return out


def pose7_to_T(p7) -> np.ndarray:
    """[x, y, z, qw, qx, qy, qz] -> 4x4."""
    p = np.asarray(p7, np.float64)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_to_matrix(p[3:7], "wxyz"), p[:3]
    return T


def T_to_pose7(T: np.ndarray) -> List[float]:
    T = np.asarray(T, np.float64)
    return [*map(float, T[:3, 3]), *map(float, matrix_to_quat(T[:3, :3], "wxyz"))]


def tcp_to_end7(T_tcp: np.ndarray) -> List[float]:
    """TCP 4x4 -> RoboTwin end pose [xyz, wxyz] (the cuRobo goal of robot.<arm>_plan_path)."""
    T = np.array(T_tcp, np.float64)
    T[:3, 3] = T[:3, 3] - TCP_TO_END_M * T[:3, 0]
    return T_to_pose7(T)


def pose_gap(Ta: np.ndarray, Tb: np.ndarray) -> Tuple[float, float]:
    return (float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])), float(geodesic_angle(Ta[:3, :3], Tb[:3, :3])))


def resample_path(pos: np.ndarray, n: int, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Joint path (k, dof) -> exactly n points, linear in the path index; velocities by finite differences."""
    pos = np.asarray(pos, np.float64)
    s = np.linspace(0.0, len(pos) - 1.0, n + 1)[1:]
    out = np.stack([np.interp(s, np.arange(len(pos)), pos[:, j]) for j in range(pos.shape[1])], 1)
    prev = np.vstack([pos[:1], out[:-1]])
    return out, (out - prev) / dt


class RoboTwinDeployBackend(SimBackend):
    name = "robotwin_deploy"

    def __init__(self, env, args: Dict[str, Any], config: Dict[str, Any]):
        super().__init__(config)
        self.env, self.args = env, args
        c = self.config
        self.steps_per_action = int(c.get("steps_per_action", args.get("save_freq", 15)))
        self.small_move = (float(c.get("small_move_m", 0.05)), float(c.get("small_move_rad", 0.35)))
        self.hold_tol = (float(c.get("hold_tol_m", 5e-4)), float(c.get("hold_tol_rad", 5e-3)))
        self.held_time_scale = float(c.get("held_time_scale", 1.0))
        rj = c.get("ready_joints")
        self.ready_joints = None if rj is None else {a: np.asarray(rj[a] if isinstance(rj, dict) else rj, np.float64)
                                                     for a in ARMS}
        self.ready_joint_speed = float(c.get("ready_joint_speed", 0.6))
        self.ready_tcp: Dict[str, np.ndarray] = {}
        self.ready_info: Dict[str, Any] = {}
        self.cameras = tuple(c.get("cameras", ("head_camera", "left_camera", "right_camera")))
        self.task = args["task_name"]
        self.live_rgbd_at_reset = bool(c.get("live_rgbd_at_reset", False))
        self.rgbd_cameras = tuple(c.get("rgbd_cameras", ("head_camera", "left_camera", "right_camera")))
        self.frame0_rgbd: Optional[Dict[str, np.ndarray]] = None
        self.frame_sink: Optional[Callable[[Observation], None]] = None    # e.g. a video writer

    # ------------------------------------------------------------- metadata
    @classmethod
    def capabilities(cls) -> BackendCapabilities:
        return BackendCapabilities(
            name=cls.name, world_frame="robotwin_world", quaternion_order="wxyz",
            native_action_modes=("curobo_joint_path",),
            native_action_note="each TCP target is planned by RoboTwin's cuRobo MotionGen (table only, other arm "
                               "ignored) and tracked by the joint drives; VLA-sized moves take one 0.06 s period",
            camera_names=("head_camera", "left_camera", "right_camera"), gripper="fr3 parallel, normalised 1 = open",
            live_depth=True, recorded_depth="absent", state_snapshot="unsupported", prefix_replay=False,
            task_predicates=True, stage_annotations=False, demo_formats=("robotwin_hdf5",),
            demo_provenance="RoboTwin scripted expert (cuRobo plans)", pinned_source={"RoboTwin": "ea8b211"})

    def list_tasks(self) -> List[str]:
        return [self.task]

    def make(self, task: str) -> None:
        if task != self.task:
            raise ValueError(f"this env was built for {self.task!r}, not {task!r}")

    # ------------------------------------------------------------ lifecycle
    def reset(self, seed: Optional[int] = None, episode: int = 0) -> Observation:
        self.env.setup_demo(now_ep_num=episode, seed=seed, **self.args)
        robot = self.env.robot
        self.dt = float(self.env.scene.get_timestep())
        self.entity = {"left": robot.left_entity, "right": robot.right_entity}
        self.arm_idx, self.finger_idx = {}, {}
        for a in ARMS:
            names = [j.get_name() for j in self.entity[a].get_active_joints()]
            self.arm_idx[a] = [names.index(n) for n in getattr(robot, f"{a}_arm_joints_name")]
            self.finger_idx[a] = [i for i, n in enumerate(names) if n.startswith(f"{a}_") and "finger" in n]
        self.actors = {k: v.actor for k, v in vars(self.env).items()
                       if not k.startswith("_") and hasattr(getattr(v, "actor", None), "per_scene_id")}
        self.actor_of = {v.per_scene_id: k for k, v in self.actors.items()}
        self.steps, self.physics_steps, self.seed, self.episode = 0, 0, seed, episode
        self.last_target: Dict[str, Optional[np.ndarray]] = {a: None for a in ARMS}
        self.pending: Dict[str, Tuple[np.ndarray, Dict[str, Any]]] = {}
        self.active: Dict[str, Dict[str, Any]] = {}          # stored path being executed: pos, vel, next index
        self.plan_failures = {a: 0 for a in ARMS}
        self.plans = {a: 0 for a in ARMS}
        self.ready_tcp, self.ready_info = {}, {}
        self.frame0_rgbd = None
        obs = self.observe(with_depth=self.live_rgbd_at_reset)
        if self.ready_joints is not None:
            obs = self.go_ready()
        return obs

    # ------------------------------------------------------------ ready pose (joint space)
    def _q(self, arm: str) -> np.ndarray:
        return np.asarray(self.entity[arm].get_qpos(), np.float64)[self.arm_idx[arm]]

    def joint_path(self, arm: str, q_goal: np.ndarray) -> Dict[str, Any]:
        """Cosine-profile joint interpolation from the current joints to ``q_goal``, one point per physics step,
        peak joint speed <= ready_joint_speed (no collision check)."""
        q0 = self._q(arm)
        d = np.asarray(q_goal, np.float64) - q0
        dur = max(np.pi / 2 * float(np.max(np.abs(d))) / self.ready_joint_speed, self.steps_per_action * self.dt)
        n = int(np.ceil(dur / self.dt))
        u = np.arange(1, n + 1) / n
        pos = q0 + np.outer(0.5 - 0.5 * np.cos(np.pi * u), d)
        vel = np.outer(0.5 * np.pi * np.sin(np.pi * u) / dur, d)
        return {"status": "Success", "position": pos, "velocity": vel, "planner": "joint_interpolation"}

    def go_ready(self) -> Observation:
        """Drive both arms to ``ready_joints`` (gripper open), over as many control steps as needed."""
        start = self.steps
        cmd = BimanualTcpCommand({a: self._tcp(a) for a in ARMS}, {a: 1.0 for a in ARMS})
        for a in ARMS:
            res = self.joint_path(a, self.ready_joints[a])
            self.active[a] = {"pos": res["position"], "vel": res["velocity"], "i": 0, "time_scale": 1.0}
            self.last_target[a] = cmd.T_WE[a]
        obs = None
        while self.active:
            obs = self.step_native(cmd).obs
        for _ in range(3):                                      # let the drives settle
            obs = self.step_native(cmd).obs
        self.ready_tcp = {a: self._tcp(a) for a in ARMS}
        self.ready_info = {"start_step": start, "end_step": self.steps, "joints": {a: self.ready_joints[a].tolist()
                           for a in ARMS}, "joint_error_rad": {a: float(np.max(np.abs(self._q(a) - self.ready_joints[a])))
                                                                for a in ARMS},
                           "method": "joint-space cosine interpolation, no collision check"}
        return obs

    def close(self) -> None:
        self.env.close_env(clear_cache=True)

    # ------------------------------------------------------------ planning
    def _tcp(self, arm: str) -> np.ndarray:
        return pose7_to_T(getattr(self.env.robot, f"get_{arm}_tcp_pose")())

    def _plan(self, arm: str, T_goal: np.ndarray) -> Optional[Dict[str, Any]]:
        self.plans[arm] += 1
        try:
            res = getattr(self.env.robot, f"{arm}_plan_path")(tcp_to_end7(T_goal))
        except Exception:                                              # counted like any other failed plan
            res = {"status": "Exception"}
        if res.get("status") != "Success" or len(res.get("position", [])) == 0:
            self.plan_failures[arm] += 1
            return None
        return res

    def plan_to(self, arm: str, T_goal: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        if arm in self.ready_tcp and all(g < t for g, t in zip(pose_gap(self.ready_tcp[arm], T_goal), (1e-3, 1e-2))):
            res = self.joint_path(arm, self.ready_joints[arm])                  # retreat to the ready configuration
            self.pending[arm] = (np.array(T_goal, np.float64), res)
            return True, {"reason": "ok", "planner": "joint_interpolation_to_ready", "joint_points": len(res["position"]),
                          "duration_s": round(len(res["position"]) * self.dt, 3)}
        res = self._plan(arm, T_goal)
        if res is None:
            return False, {"reason": "curobo_plan_failed"}
        self.pending[arm] = (np.array(T_goal, np.float64), res)
        return True, {"reason": "ok", "joint_points": int(len(res["position"])),
                      "duration_s": round(len(res["position"]) * self.dt, 3)}

    # ------------------------------------------------------------ stepping
    def convert_command(self, cmd: BimanualTcpCommand, obs: Observation) -> BimanualTcpCommand:
        return cmd

    def step_native(self, action: Any) -> StepResult:
        cmd: BimanualTcpCommand = action
        robot, paths = self.env.robot, {}
        for a in ARMS:
            T = np.asarray(cmd.T_WE[a], np.float64)
            pend = self.pending.pop(a, None)
            if pend is not None and np.allclose(pend[0], T, atol=1e-9):
                pos, vel = np.asarray(pend[1]["position"]), np.asarray(pend[1]["velocity"])
                scale = self.held_time_scale if float(cmd.gripper[a]) < 0.5 else 1.0
                if scale != 1.0:
                    pos, vel = resample_path(pos, max(1, round(len(pos) * scale)), self.dt)
                self.active[a] = {"pos": pos, "vel": vel, "i": 0, "time_scale": scale}
                self.last_target[a] = T
                continue
            if a in self.active:
                if np.allclose(self.last_target[a], T, atol=1e-9):
                    continue                                   # keep running the stored path
                del self.active[a]                             # a new target cancels it
            prev = self.last_target[a]
            self.last_target[a] = T
            if prev is not None and np.allclose(prev, T, atol=1e-9):
                continue
            gap = pose_gap(self._tcp(a), T)
            if gap[0] < self.hold_tol[0] and gap[1] < self.hold_tol[1]:
                continue
            res = self._plan(a, T)
            if res is None:
                continue
            pos, vel = np.asarray(res["position"]), np.asarray(res["velocity"])
            if gap[0] < self.small_move[0] and gap[1] < self.small_move[1]:
                pos, vel = resample_path(pos, self.steps_per_action, self.dt)
            paths[a] = (pos, vel)
        n = max([self.steps_per_action] + [len(p[0]) for p in paths.values()])
        for i in range(n):
            for a, (pos, vel) in paths.items():
                if i < len(pos):
                    robot.set_arm_joints(pos[i], vel[i], a)
                elif i == len(pos):
                    robot.set_arm_joints(pos[-1], np.zeros_like(vel[-1]), a)
            for a, p in self.active.items():
                j = p["i"] + i
                if j < len(p["pos"]):
                    robot.set_arm_joints(p["pos"][j], p["vel"][j], a)
                elif j == len(p["pos"]):
                    robot.set_arm_joints(p["pos"][-1], np.zeros_like(p["vel"][-1]), a)
            for a in ARMS:
                robot.set_gripper(float(cmd.gripper[a]), a)
            self.env.scene.step()
        for a in list(self.active):
            self.active[a]["i"] += n
            if self.active[a]["i"] >= len(self.active[a]["pos"]):
                del self.active[a]
        self.physics_steps += n
        self.steps += 1
        obs = self.observe()
        ok = bool(obs.oracle["success"])
        return StepResult(obs, float(ok), False, False, {"success": ok, "physics_steps": n})

    # ------------------------------------------------------------ observation
    def capture_rgbd(self, o: Optional[Dict[str, Any]] = None) -> Dict[str, np.ndarray]:
        """RGB-D of ``rgbd_cameras`` now (frame-0 format, see rgbd_arrays). ``o``: a get_obs() result of this
        instant (its pictures are reused), else one is taken."""
        o = self.env.get_obs() if o is None else o
        arr = rgbd_arrays(o["observation"], self.env.cameras.get_depth(), self.rgbd_cameras)
        note = "live simulator RGB-D (deploy backend)" + (
            "; before the ready move = homestate, as demo frame 0" if self.steps == 0 else "")
        arr["meta"] = np.array(json.dumps({"task": self.task, "seed": self.seed, "episode": self.episode,
                                           "step": self.steps, "physics_steps": self.physics_steps, "note": note}))
        return arr

    def save_frame0(self, path: str) -> str:
        if self.frame0_rgbd is None:
            raise RuntimeError("no frame-0 RGB-D: set live_rgbd_at_reset and reset first")
        np.savez_compressed(path, **self.frame0_rgbd)
        return path

    def observe(self, with_depth: bool = False) -> Observation:
        env, robot = self.env, self.env.robot
        o = env.get_obs()
        rgbd = None
        if with_depth:
            rgbd = self.frame0_rgbd = self.capture_rgbd(o)
        cams = {}
        for name in self.cameras:
            c = o["observation"][name]
            rgb = np.asarray(c["rgb"], np.uint8)
            cams[name] = CameraFrame(name=name, K=np.asarray(c["intrinsic_cv"], np.float64),
                                     T_WC=np.asarray(c["cam2world_gl"], np.float64) @ GL_TO_CV,
                                     width=rgb.shape[1], height=rgb.shape[0], rgb=rgb, moving=name != "head_camera")
            fn = FRAME0_NAMES.get(name)
            if rgbd is not None and fn in [str(x) for x in rgbd["cameras"]]:
                cams[name].depth, cams[name].depth_valid = rgbd[f"depth/{fn}"], rgbd[f"valid/{fn}"]
                cams[name].depth_source_encoding = "robotwin_mm_float64_to_m"
        arms = {}
        for a in ARMS:
            q = np.asarray(self.entity[a].get_qpos(), np.float64)
            dq = np.asarray(self.entity[a].get_qvel(), np.float64)
            arms[a] = ArmState(T_WE=self._tcp(a), q=q[self.arm_idx[a]], dq=dq[self.arm_idx[a]],
                               gripper_width=float(q[self.finger_idx[a]].sum()),
                               gripper_native=float(getattr(robot, f"get_{a}_gripper_val")()),
                               gripper_native_semantics="robotwin_normalised_command_1open")
        obs = Observation(step=self.steps, time=self.physics_steps * self.dt, arms=arms, cameras=cams,
                          oracle={"success": bool(env.check_success()), "diagnostics": self.diagnostics()},
                          backend_info={"plan_failures": dict(self.plan_failures), "plans": dict(self.plans),
                                        "physics_steps": self.physics_steps,
                                        "path_remaining": {a: len(p["pos"]) - p["i"] for a, p in self.active.items()},
                                        "path_time_scale": {a: p["time_scale"] for a, p in self.active.items()}})
        if self.frame_sink is not None:
            self.frame_sink(obs)
        return obs

    def diagnostics(self) -> Dict[str, Any]:
        """Privileged: actor positions and which actors touch each arm's links (labelling only)."""
        touch = {a: set() for a in ARMS}
        for c in self.env.scene.get_contacts():
            names = [b.entity.name for b in c.bodies]
            ids = [b.entity.per_scene_id for b in c.bodies]
            if not list(c.points):
                continue
            for i in (0, 1):
                actor = self.actor_of.get(ids[1 - i])
                for a in ARMS:
                    if actor and names[i].startswith(f"{a}_"):
                        touch[a].add(actor)
        width = {a: round(float(np.asarray(self.entity[a].get_qpos())[self.finger_idx[a]].sum()), 4) for a in ARMS}
        return {"actor_xyz": {k: [round(float(v), 4) for v in act.get_pose().p] for k, act in self.actors.items()},
                "touching": {a: sorted(v) for a, v in touch.items()}, "gripper_width": width,
                "task_success": bool(self.env.check_success())}


class RoboTwinCuroboPlanner(ArmPlanner):
    """Transit planner: RoboTwin's cuRobo plans the whole joint path at once (see RoboTwinDeployBackend.plan_to); the
    runtime gets the goal as a single waypoint and the backend executes the stored path on the next step."""

    planner_id = "robotwin.curobo_motiongen/ea8b211"

    def __init__(self, backend: RoboTwinDeployBackend):
        self.backend = backend

    def plan(self, obs: Observation, arm: str, T_goal: np.ndarray):
        ok, info = self.backend.plan_to(arm, T_goal)
        info["collision_checked"] = ("none (joint interpolation to the ready configuration)"
                                     if info.get("planner") == "joint_interpolation_to_ready"
                                     else "table only (other arm ignored)")
        return (np.asarray(T_goal, np.float64)[None] if ok else None), info

    def describe(self) -> Dict[str, Any]:
        return {"name": "robotwin_curobo", "planner_id": self.planner_id, "oracle": False}

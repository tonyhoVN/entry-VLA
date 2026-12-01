"""One deployment session: every stage is one method that stores its output, so a notebook can run, inspect and
re-run the stages one by one. Records go to <out_root>/<timestamp>/ (stage JSONs, frame-0 npz, VLA chunks).

Stages: connect (activates both arms' Cartesian controllers, starts the queue worker, connects the SmolVLA client)
-> observe (+ TCP source benchmark) -> frame0 -> predict_entry -> plan_entry -> prepare_entry (interpolated entry
path, entry frame, policy reset; no motion) -> run_skill (entry motion and VLA phase without a stop) -> end_vla ->
lift / ready. Step-by-step debugging instead of run_skill: execute_entry -> vla_query -> vla_execute (these stop
between steps).

Every arm motion goes through one ActionQueue (rosdeploy.action_queue). A QueueWorker thread pops it every
execution.control_dt_s (2 ms) from connect to close; the session only adds targets. Both phases are interpolated to
that period: MoveIt plans in joint space (then FK), the VLA waypoints (step_dt_s = 0.06 s apart) in pose space. In run_skill the first policy query starts
while the last `prefetch_steps` entry targets are still playing, and each later query starts while the last
`prefetch_steps` targets of the previous chunk play, so the arm does not wait for the policy.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import yaml

from .action_queue import (ActionQueue, check_path, cubic_resample, interp_waypoints, joint_trajectory_arrays,
                           path_steps)
from .frames import FrameMap, SafetyError, pose_step

SRDF_OPEN_WARNING = ("measured open width {w:.4f} m < {thr:.4f} m: the policy's gripper state reads this as "
                     "{state:.3f} (training: open = 0.08 m). MoveIt's SRDF 'open' is 0.035 per finger (0.07 m).")


def load_config(path: str) -> Dict:
    cfg = yaml.safe_load(open(os.path.expanduser(path)))
    validate(cfg)
    return cfg


def validate(cfg: Dict) -> None:
    """Config checks that need no ROS (the --dry-run of check_deploy.py)."""
    need = ["ros", "frames", "robot", "cameras", "controllers", "moveit", "entry", "vla", "execution", "safety", "skills"]
    miss = [k for k in need if k not in cfg]
    if miss:
        raise ValueError(f"config misses sections {miss}")
    if cfg["robot"]["tcp_source"] not in ("fk", "tf"):
        raise ValueError("robot.tcp_source must be fk or tf")
    if cfg["moveit"].get("backend", "moveit_py") not in ("moveit_py", "action"):
        raise ValueError("moveit.backend must be moveit_py or action")
    if cfg["entry"]["mode"] not in ("server", "ssh", "local", "file"):
        raise ValueError("entry.mode must be server, ssh, local or file")
    if cfg["entry"]["mode"] == "server" and not all(k in (cfg["entry"].get("server") or {}) for k in ("port", "authkey")):
        raise ValueError("entry.mode server needs entry.server.port and entry.server.authkey")
    # send_cameras: model camera names of frame0_cameras (e.g. head); anything else would be a silent no-op
    bad = sorted(set(cfg["entry"].get("send_cameras") or []) - set(cfg["entry"]["frame0_cameras"]))
    if bad:
        raise ValueError(f"entry.send_cameras {bad} not in entry.frame0_cameras {sorted(cfg['entry']['frame0_cameras'])}")
    for k in cfg["entry"]["frame0_cameras"].values():
        if k not in cfg["cameras"] or not cfg["cameras"][k].get("depth_topic"):
            raise ValueError(f"frame-0 camera {k} needs a cameras entry with a depth_topic")
    for k in [cfg["vla"]["head_camera"], *cfg["vla"]["wrist_cameras"].values()]:
        if k not in cfg["cameras"]:
            raise ValueError(f"VLA camera {k} not in cameras")
    v = cfg["vla"]
    if v.get("kind", "smolvla") not in ("smolvla", "pi05"):
        raise ValueError("vla.kind must be smolvla or pi05")
    if v.get("kind") == "pi05" and any(v.get(k) is None for k in ("frame", "gripper_state", "arm_prompt")):
        raise ValueError("vla.kind pi05 needs vla.frame, vla.gripper_state and vla.arm_prompt (no server metadata)")
    mode = v.get("gripper_command", "binary")
    if mode not in ("binary", "continuous", "hysteresis"):
        raise ValueError("vla.gripper_command must be binary, continuous or hysteresis")
    if mode == "hysteresis" and not float(v["gripper_open_below"]) <= float(v["gripper_close_above"]):
        raise ValueError("vla.gripper_open_below must be <= vla.gripper_close_above")
    e = cfg["execution"]
    if not (1 <= int(e["vla_calls"]) <= 200 and 1 <= int(e["n_action_steps"]) <= 50 and 0.01 <= float(e["step_dt_s"]) <= 1.0):
        raise ValueError("execution: vla_calls in [1, 200], n_action_steps in [1, 50], step_dt_s in [0.01, 1]")
    if e.get("handoff", "continuous") not in ("continuous", "settle"):
        raise ValueError("execution.handoff must be continuous or settle")
    if not 0 <= int(e.get("prefetch_steps", 0)) <= int(e["n_action_steps"]):
        raise ValueError("execution.prefetch_steps in [0, n_action_steps]")
    if not 0.0005 <= float(e.get("control_dt_s", e["step_dt_s"])) <= float(e["step_dt_s"]):
        raise ValueError("execution.control_dt_s in [0.0005, step_dt_s]")
    s = cfg["safety"]
    if not (0 < float(s["max_step_m"]) <= 0.2 and 0 < float(s["max_step_rad"]) <= 1.0):
        raise ValueError("safety: max_step_m in (0, 0.2], max_step_rad in (0, 1]")
    for sk in cfg["skills"]:
        if sk["arm"] not in ("auto", "left", "right", "same"):
            raise ValueError(f"skill {sk['id']}: arm must be auto, left, right or same")
        if cfg["entry"]["mode"] == "file" and not sk.get("prediction_file"):
            raise ValueError(f"skill {sk['id']}: entry.mode file needs prediction_file")


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items() if k != "trajectory"}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


class DeploySession:
    def __init__(self, cfg_path: str, out_dir: Optional[str] = None):
        self.cfg_path = cfg_path
        self.cfg = load_config(cfg_path)
        self.fm = FrameMap.from_config(self.cfg)
        self.out = out_dir or os.path.join(self.cfg["out_root"], time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.out, exist_ok=True)
        self.records: Dict[str, Dict] = {}
        self.arm: Optional[str] = None
        self.skill_idx = 0
        self.io = self.switch = self.moveit = self.cart = self.vla = self.worker = None
        self._grip_pool = None                     # one thread for MoveIt gripper calls (never blocks the worker)
        self.gripper_errors: List[Dict] = []
        self._move_clients: Dict[str, object] = {}  # franka_gripper Move action clients (gripper.backend franka_move)
        self._grip_t: Dict[str, float] = {}        # time of the last Move goal per arm
        self.vla_steps: List[Dict] = []
        self.T_W_entry: Optional[np.ndarray] = None
        self.gripper_cmd: Dict[str, Optional[str]] = {"left": None, "right": None}
        self.queue = ActionQueue()                 # EE targets + gripper commands of both arms, popped every step_dt_s
        self.plan = None
        self.prep: Optional[Dict] = None           # the last interpolated plan (for plots)
        self.entry_path: Optional[np.ndarray] = None   # prepared entry targets, queued by run_skill / execute_entry
        self.tcp_viz = None                        # RViz markers of each chunk's hand_tcp targets (viz.tcp_markers)

    # ------------------------------------------------------------ bookkeeping
    def record(self, stage: str, data: Dict) -> Dict:
        self.records[stage] = data
        json.dump(_jsonable(data), open(os.path.join(self.out, f"{stage}.json"), "w"), indent=1)
        return data

    @property
    def skill(self) -> Dict:
        return self.cfg["skills"][self.skill_idx]

    # ------------------------------------------------------------ stage 0: connect
    def connect(self, timeout_s: float = 15.0, vla: bool = True) -> Dict:
        """ROS node and clients, Cartesian controllers on, queue worker running, SmolVLA client connected (vla=False
        skips the client, e.g. for motion checks without the policy server)."""
        from .motion import CartesianCommander, ControllerSwitcher, make_moveit
        from .ros_io import RobotIO
        self.io = RobotIO(self.cfg)
        self.switch = ControllerSwitcher(self.io, self.cfg)
        self.moveit = make_moveit(self.io, self.cfg)
        self.cart = CartesianCommander(self.io, self.cfg)
        self.io.wait_for("joints", timeout_s)
        try:
            self.io.wait_for("urdf", 10.0)
        except TimeoutError:
            # no /robot_description publisher: FK from the configured URDF file (recorded)
            self.io.load_urdf_file(self.cfg["robot"]["urdf_fallback"])
        self.moveit.wait_ready(timeout_s)
        # the operational-space controllers run the whole session: activate them now (no switch later)
        ops = self.activate_operational()
        # the queue worker pops every step_dt_s from now until close (an empty queue sends nothing)
        from concurrent.futures import ThreadPoolExecutor
        self._grip_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gripper")
        self.worker = self.cart.make_worker(self.queue, self.control_dt, self._gripper)
        self.worker.start()
        # RViz markers of every VLA chunk's hand_tcp targets (viz.tcp_markers, default on; markers only, no IK)
        if (self.cfg.get("viz") or {}).get("tcp_markers", True):
            from .tcp_markers import TcpMarkerPublisher
            self.tcp_viz = TcpMarkerPublisher(self.io, self.cfg)
        # the policy client is set up now, so the VLA phase starts without connecting or loading anything
        vinfo = None
        if vla:
            from .vla import make_vla_client
            self.vla = make_vla_client(self.cfg)          # vla.kind: smolvla (default) | pi05
            vinfo = {k: self.vla.info.get(k) for k in ("kind", "checkpoint", "frame", "gripper_state", "verified")}
        return self.record("connect", {"controllers": self.switch.states(), "operational": ops, "vla_server": vinfo,
                                       "urdf_source": self.io.urdf_source,
                                       "srdf_states": sorted(f"{g}/{s}" for g, s in self.moveit.named),
                                       "moveit_backend": self.cfg["moveit"].get("backend", "moveit_py"),
                                       "use_sim_time": self.cfg["ros"]["use_sim_time"]})

    def activate_operational(self) -> Dict[str, str]:
        """Both arms: target = measured TCP, then Cartesian controllers on / arm trajectory controllers off (one STRICT
        switch), then the measured TCP again so the controllers start from where the arms are."""
        for a in ("left", "right"):
            self.cart.hold(a)                      # a fresh target before the controller starts
        st = self.switch.activate_operational(("left", "right"))
        for a in ("left", "right"):
            self.cart.hold(a)
        return st

    # ------------------------------------------------------------ queue helpers
    @property
    def step_dt(self) -> float:
        """Spacing of the VLA waypoints (the demos' control period)."""
        return float(self.cfg["execution"]["step_dt_s"])

    @property
    def control_dt(self) -> float:
        """Spacing of the points sent to the controller (the queue worker's period)."""
        return float(self.cfg["execution"].get("control_dt_s", self.step_dt))

    def _fine_scale(self) -> float:
        """Step-limit factor of one control_dt point (the limits are per step_dt), with the interpolation margin."""
        return min(1.0, self.control_dt / self.step_dt * float(self.cfg["safety"].get("interp_margin", 2.0)))

    def _gripper(self, arm: str, want) -> None:
        """Worker callback: MoveIt open / close only when the command flips. The MoveIt call (a short plan, then a
        non-blocking execution) runs in the gripper thread, so the worker keeps its period. A float (continuous
        mode) is an opening target in m, published to the hand controller when it moved by > gripper_width_eps_m."""
        if self.cfg.get("gripper", {}).get("backend", "moveit") == "franka_move":
            # real Franka: franka_gripper Move action, in the gripper thread (the worker keeps its period)
            fut = self._grip_pool.submit(self._franka_move, arm, want)
            fut.add_done_callback(lambda f, a=arm, g=want: f.exception() and self.gripper_errors.append(
                {"arm": a, "cmd": g, "error": repr(f.exception())}))
            return
        if isinstance(want, float):
            self._gripper_width(arm, want)
            return
        if want != self.gripper_cmd[arm]:
            self.gripper_cmd[arm] = want
            fut = self._grip_pool.submit(self.moveit.gripper, arm, want, False)
            # a failed MoveIt gripper call is recorded (it does not stop the arm motion)
            fut.add_done_callback(lambda f, a=arm, g=want: f.exception() and self.gripper_errors.append(
                {"arm": a, "cmd": g, "error": repr(f.exception())}))

    def gripper(self, arm: str, state, wait: bool = True):
        """Open / close (or an opening in m) through the configured backend; wait=True blocks until it is done
        (MoveIt) or the Move action returned. Used by check_deploy and debug cells."""
        if self.cfg.get("gripper", {}).get("backend", "moveit") == "franka_move":
            return self._franka_move(arm, state, wait=wait, force=True)
        return self.moveit.gripper(arm, state, wait)

    def _franka_move(self, arm: str, want, wait: bool = False, force: bool = False):
        """franka_gripper Move action (width m, speed m/s): open = gripper.open_width_m, close = close_width_m, a
        float = that width (continuous mode). Skipped when the width is within gripper.width_eps_m of the last goal
        or (continuous) sent less than gripper.min_period_s ago; a new goal preempts the running one on the robot.
        Move stops where an object blocks the fingers and then reports failure, so a failed close on an object is
        expected and only recorded (gripper_errors)."""
        g = self.cfg["gripper"]
        width = {"open": float(g["open_width_m"]), "close": float(g["close_width_m"])}.get(want, want)
        width = float(np.clip(float(width), 0.0, float(g["open_width_m"])))
        last, now = self.gripper_cmd[arm], time.monotonic()
        if not force and isinstance(last, float):
            if abs(width - last) < float(g.get("width_eps_m", 0.002)):
                return None
            if isinstance(want, float) and now - self._grip_t.get(arm, 0.0) < float(g.get("min_period_s", 0.1)):
                return None
        try:
            from franka_msgs.action import Move
        except ImportError as e:
            raise ImportError("franka_msgs not importable: source ~/Projects/franka_ws/install/local_setup.bash "
                              "(ros_deploy/env/ros_env.sh does when it exists)") from e
        from rclpy.action import ActionClient
        if arm not in self._move_clients:
            name = g.get("move_action", "/{arm}_franka_gripper/move").format(arm=arm)
            self._move_clients[arm] = ActionClient(self.io.node, Move, name)
            if not self._move_clients[arm].wait_for_server(timeout_sec=float(g.get("server_timeout_s", 5.0))):
                raise RuntimeError(f"franka_gripper Move action {name} not available")
        self.gripper_cmd[arm], self._grip_t[arm] = width, now
        goal = Move.Goal(width=width, speed=float(g.get("speed_mps", 0.1)))
        fut = self._move_clients[arm].send_goal_async(goal)

        def _done(f, a=arm, w=width):
            # goal handle -> result; failures (rejected, aborted, success False) go into gripper_errors
            try:
                h = f.result()
                if not h.accepted:
                    self.gripper_errors.append({"arm": a, "cmd": w, "error": "Move goal rejected"}); return
                h.get_result_async().add_done_callback(lambda r: (not r.result().result.success) and
                    self.gripper_errors.append({"arm": a, "cmd": w, "error": r.result().result.error or "Move failed"}))
            except Exception as ex:                    # noqa: BLE001
                self.gripper_errors.append({"arm": a, "cmd": w, "error": repr(ex)})
        if not wait:
            fut.add_done_callback(_done)
            return None
        # blocking (check / debug): wait for acceptance and the result on the node's background executor
        t_end = time.monotonic() + float(g.get("result_timeout_s", 10.0))
        while not fut.done() and time.monotonic() < t_end:
            time.sleep(0.01)
        h = fut.result() if fut.done() else None
        if h is None or not h.accepted:
            return {"success": False, "error": "Move goal not accepted (timeout or rejected)", "width_m": width}
        rf = h.get_result_async()
        while not rf.done() and time.monotonic() < t_end:
            time.sleep(0.01)
        if not rf.done():
            return {"success": False, "error": "Move result timeout", "width_m": width}
        r = rf.result().result
        return {"success": bool(r.success), "error": r.error, "width_m": width}

    def _gripper_width(self, arm: str, width_m: float) -> None:
        """Continuous gripper: one-point JointTrajectory (finger_joint1 = width / 2, reached in step_dt_s) on
        /<arm>_hand_controller/joint_trajectory; skipped when within gripper_width_eps_m of the last one sent."""
        v = self.cfg["vla"]
        last = self.gripper_cmd[arm]
        if isinstance(last, float) and abs(width_m - last) < float(v.get("gripper_width_eps_m", 0.0005)):
            return
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        if not hasattr(self, "_hand_pub"):
            self._hand_pub = {}
        if arm not in self._hand_pub:
            topic = v.get("hand_trajectory_topic", "/{arm}_hand_controller/joint_trajectory").format(arm=arm)
            self._hand_pub[arm] = self.io.node.create_publisher(JointTrajectory, topic, 10)
        q = float(np.clip(width_m / 2.0, 0.0, float(v["max_opening_m"]) / 2.0))
        pt = JointTrajectoryPoint(positions=[q])
        ns = int(self.step_dt * 1e9)
        pt.time_from_start = Duration(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
        self._hand_pub[arm].publish(JointTrajectory(joint_names=[f"{arm}_fr3_finger_joint1"], points=[pt]))
        self.gripper_cmd[arm] = float(width_m)

    def wait_queue(self, arm: Optional[str] = None, timeout_s: float = 120.0) -> Dict:
        """Block (the cell, not the arm) until the worker has popped every queued action; re-raises a safety stop."""
        t0 = self.io.now()
        self.worker.wait_empty(arm, timeout_s)
        return {"exec_s": self.io.now() - t0}

    def queue_plan(self, arm: str, plan: Dict, source: str = "free", push: bool = True) -> Dict:
        """Coarse MoveIt joint trajectory -> cubic resampling every control_dt_s -> FK -> hand_tcp targets (queued
        when push=True; the worker starts popping them at once). The path is checked against the safety limits
        (scaled to the point spacing) before anything is queued. Returns the fine path (times, joints, poses), the
        largest step between points and the largest motion per step_dt_s (what the per-step limits mean)."""
        dt = self.control_dt
        names, t, q, qd = joint_trajectory_arrays(plan["trajectory"].joint_trajectory)
        t_fine, q_fine = cubic_resample(t, q, qd, dt)        # one joint vector per control_dt_s, last one = the goal
        poses = self.io.fk_path(arm, names, q_fine)          # hand_tcp in rail_link (URDF FK)
        T_now = self.io.tcp(arm)
        dp, dr = path_steps(T_now, poses)
        r = max(1, int(round(self.step_dt / dt)))            # points per step_dt
        P = np.concatenate([T_now[None, :3, 3], poses[:, :3, 3]])
        per_step = float(np.max(np.linalg.norm(P[r:] - P[:-r], axis=1))) if len(P) > r else float(np.linalg.norm(P[-1] - P[0]))
        check_path(T_now, poses, self.cfg["safety"], self._fine_scale())   # raises SafetyError before queuing
        if push:
            self.queue.push(arm, poses, gripper=None, source=source)
        self.prep = {"arm": arm, "names": names, "t_coarse": t, "q_coarse": q, "t": t_fine, "q": q_fine, "poses": poses}
        return {"arm": arm, "n_coarse": len(t), "n_fine": len(t_fine), "control_dt_s": dt, "duration_s": float(t_fine[-1]),
                "velocities_from_plan": qd is not None, "max_step_m": dp, "max_step_deg": float(np.degrees(dr)),
                "max_speed_m_s": dp / dt, "max_motion_per_step_dt_m": per_step, "queued": self.queue.pending(arm)}

    def _run_and_settle(self, arms) -> Dict:
        """Wait for the queue to drain; on a safety stop the arms already hold their measured pose. Then settle every
        arm (used by the retreat moves and the step-by-step mode, not between free motion and the VLA phase)."""
        try:
            run, err = self.wait_queue(), None
        except SafetyError as ex:
            run, err = None, str(ex)
            self.queue.clear()
        st = {a: self.settle(a) for a in arms}
        return {"run": run, "safety_stop": err, "settle": st}

    def settle(self, arm: Optional[str] = None) -> Dict:
        """Wait until the arm is still: joint speeds below settle_vel for settle_time (node clock), then flush.
        Not used between free motion and the VLA phase in handoff 'continuous' mode."""
        e = self.cfg["execution"]
        names = [f"{arm or self.arm}_fr3_joint{i}" for i in range(1, 8)]
        t0, still_since = self.io.now(), None
        while self.io.now() - t0 < float(e["settle_timeout_s"]):
            js = self.io.joints
            idx = [js.names.index(n) for n in names if n in js.names]
            v = float(np.abs(js.velocity[idx]).max()) if len(js.velocity) else 0.0
            if v < float(e["settle_vel_rad_s"]):
                still_since = still_since or self.io.now()
                if self.io.now() - still_since >= float(e["settle_time_s"]):
                    break
            else:
                still_since = None
            time.sleep(0.01)
        settled = still_since is not None and self.io.now() - still_since >= float(e["settle_time_s"])
        self.io.sleep(float(e["flush_s"]))           # newer camera / joint messages than the stop
        return {"settled": settled, "settle_s": self.io.now() - t0}

    # ------------------------------------------------------------ stage 1: observation
    def observe(self, wait_cameras_s: float = 15.0) -> Dict:
        self.io.wait_for("cameras", wait_cameras_s)
        now = self.io.now()
        cams = {}
        for k in self.cfg["cameras"]:
            c = self.io.camera(k)
            cams[k] = {"rgb": None if c.rgb is None else list(c.rgb.shape), "rgb_age_s": now - c.rgb_stamp,
                       "depth": None if c.depth is None else list(c.depth.shape),
                       "depth_valid_frac": None if c.valid is None else float(c.valid.mean()),
                       "depth_range_m": None if c.valid is None or not c.valid.any() else
                       [float(c.depth[c.valid].min()), float(c.depth[c.valid].max())],
                       "K_fx_fy": None if c.K is None else [float(c.K[0, 0]), float(c.K[1, 1])],
                       "frame_id": c.frame_id, "n_rgb": c.n_rgb, "n_rgb_undecoded": c.n_rgb_undecoded}
        arms = {}
        for a in ("left", "right"):
            T = self.io.tcp(a)
            w = self.io.opening(a)
            arms[a] = {"hand_tcp_rail_xyz": T[:3, 3], "rt_tcp_W_xyz": self.fm.rt_tcp_W(T)[:3, 3], "opening_m": w}
        rec = {"cameras": cams, "arms": arms, "joint_state_age_s": now - self.io.joints.stamp,
               "tcp_source": self.cfg["robot"]["tcp_source"]}
        return self.record("observe", rec)

    def benchmark_tcp(self, arm: str = "left", n: int = 200) -> Dict:
        return self.record("tcp_benchmark", {"arm": arm, "n": n, **self.io.benchmark_tcp(arm, n)})

    # ------------------------------------------------------------ stage 2: frame-0 RGB-D
    def frame0(self, name: str = "frame0") -> Dict:
        """Capture the RGB-D frame the next entry predictions use (all cameras, K, T_WC) -> <out>/<name>_rgbd.npz.
        Call it again before a later skill (e.g. name="frame0_S2") when the scene has changed since frame 0; the
        earlier capture stays on disk and predict_entry uses the latest one."""
        from .entry import capture_frame0, save_frame0
        arr = capture_frame0(self.io, self.fm, self.cfg)
        self.frame0_arrays = arr
        self.frame0_path = save_frame0(arr, os.path.join(self.out, f"{name}_rgbd.npz"))
        return self.record(name, {"path": self.frame0_path, "meta": json.loads(str(arr["meta_json"])),
                                  "cameras": [str(c) for c in arr["cameras"]]})

    # ------------------------------------------------------------ stage 3: entry prediction
    def predict_entry(self, skill_idx: Optional[int] = None, arm: Optional[str] = None) -> Dict:
        from .entry import EntryPredictor, candidates, perceived_side
        if skill_idx is not None:
            self.skill_idx = int(skill_idx)
        sk = self.skill
        want = arm or sk["arm"]
        if want == "same":
            want = self.arm
        pred_arm = "right" if want == "auto" else want            # the side rule needs one prediction first
        pred = EntryPredictor(self.cfg, os.path.join(self.out, "entry_predictions"))(
            self.frame0_path, pred_arm, sk, f"{sk['id']}_{pred_arm}")
        if want == "auto":
            side = perceived_side(pred, self.cfg["entry"]["side_rule"])
            if side != pred_arm:                                  # re-run with the arm on the object's side
                pred = EntryPredictor(self.cfg, os.path.join(self.out, "entry_predictions"))(
                    self.frame0_path, side, sk, f"{sk['id']}_{side}")
            pred_arm = side
        self.arm = pred_arm
        self.pred = pred                                   # kept for plot_entry
        self.cands = candidates(pred, self.fm, int(self.cfg["entry"]["max_candidates"]))
        rows = [{"rank": c["rank"], "rt_tcp_W_xyz": c["T_W_rttcp"][:3, 3], "hand_tcp_rail_xyz": c["T_rail_handtcp"][:3, 3],
                 "medoid_score": c["medoid_score"]} for c in self.cands]
        return self.record(f"entry_{sk['id']}", {"skill": sk["id"], "arm": self.arm, "source": pred.get("source"),
                                                 "centroid_world": pred.get("centroid_world"),
                                                 "n_object_points": pred.get("n_object_points"),
                                                 "wall_s": pred.get("wall_s"), "candidates": rows})

    def entry_points(self):
        """(object points in the RoboTwin world, source): the cloud the entry model saw when the prediction carries
        it (object_points_world), otherwise an approximation from the frame-0 depth inside the detector boxes."""
        from .entry import approx_object_points
        if self.pred.get("object_points_world"):
            return np.asarray(self.pred["object_points_world"], float), "model input (merged SAM 2.1 masks)"
        return approx_object_points(self.frame0_arrays, self.pred), \
            "approximation: frame-0 depth in the detector boxes minus the table (the prediction has no cloud)"

    def object_box(self, pts: np.ndarray):
        """(T_WB, size, label) of the object: the model's own pose estimate when the prediction has one (F2G-Pose:
        geo.T_WO + f2g_size_m), otherwise a gravity-aligned box fitted to the object cloud (PCA yaw)."""
        from .viz import upright_bbox
        geo = self.pred.get("geo") or {}
        if geo.get("T_WO") is not None and geo.get("f2g_size_m") is not None:
            if geo.get("box_size_m") is not None:          # pose refined to the cloud: its fitted size
                return (np.asarray(geo["T_WO"], float), np.asarray(geo["box_size_m"], float),
                        f"object pose (F2G-Pose, cloud fit, yaw {geo.get('yaw_correction_deg')} deg)")
            return np.asarray(geo["T_WO"], float), np.asarray(geo["f2g_size_m"], float), "object pose (F2G-Pose)"
        if len(pts) < 10:
            return None
        T, size = upright_bbox(pts)
        return T, size, "object box (upright, PCA of the cloud)"

    def plot_entry(self, chosen_rank: Optional[int] = None):
        """Figure: 3D egocentric scene with the object cloud highlighted, its box and the candidates; top and side view
        of the object cloud and the candidates. ``chosen_rank`` (default 0) is red, the other candidates grey."""
        from .entry import scene_points
        from .viz import plot_entry
        pts, src = self.entry_points()
        head = self.cfg["entry"]["frame0_cameras"].get("head", "head")
        cam = "head" if "depth/head" in self.frame0_arrays else head
        scene = scene_points(self.frame0_arrays, cam, center=self.pred.get("centroid_world"))
        sk = self.skill
        return plot_entry(pts, self.cands, self.fm.T_W_rail, chosen_rank=chosen_rank, scene=scene,
                          bbox=self.object_box(pts),
                          title=f"{sk['id']} {sk['skill']} ({sk['entry_object']}), {self.arm} arm: "
                                f"{len(self.cands)} candidates; object points: {src}")

    # ------------------------------------------------------------ stage 4: free motion (MoveIt)
    def plan_entry(self) -> Dict:
        """Plan (MoveIt, no execution) the candidates in rank order (first success wins; rejected ones stay in the
        record)."""
        tried = []
        self.plan = None
        for c in self.cands:
            r = self.moveit.plan_pose(self.arm, c["T_rail_handtcp"])
            tried.append({"rank": c["rank"], "ok": r["ok"], "error_code": r["error_code"],
                          "duration_s": r["duration_s"], "planning_time_s": r["planning_time_s"]})
            if r["ok"]:
                self.plan, self.plan_cand = r, c
                break
        return self.record(f"plan_{self.skill['id']}", {"arm": self.arm, "tried": tried, "planned": self.plan is not None})

    def prepare_entry(self) -> Dict:
        """Get everything ready for the skill, without moving: the interpolated entry path (cubic resampling at
        step_dt_s + FK), the entry frame of the policy, and the policy reset.

        Entry frame: with execution.handoff 'continuous' it is the commanded entry pose (FK of the plan's last
        point), known before the arm arrives; with 'settle' it is re-measured after the arm has stopped."""
        if self.plan is None:
            raise RuntimeError("no successful plan (plan_entry first)")
        if self.vla is None:
            raise RuntimeError("no SmolVLA client (connect(vla=True))")
        q = self.queue_plan(self.arm, self.plan, push=False)
        self.entry_path = self.prep["poses"]
        # FK of the plan's last point vs the candidate: what MoveIt's goal tolerance / IK left over
        dp, dr = pose_step(self.entry_path[-1], self.plan_cand["T_rail_handtcp"])
        self.T_W_entry = self.fm.rt_tcp_W(self.entry_path[-1])
        self.vla.reset(self.arm, int(self.cfg["seed"]))       # a fresh policy history for this skill
        self.vla_steps = []
        rec = {**q, "plan_end_vs_goal_m": dp, "plan_end_vs_goal_deg": float(np.degrees(dr)),
               "entry_rt_tcp_W_xyz": self.T_W_entry[:3, 3], "handoff": self.cfg["execution"].get("handoff", "continuous")}
        w = self.io.opening(self.arm)
        thr = float(self.cfg["vla"]["max_opening_m"]) - float(self.cfg["vla"]["closed_margin_m"])
        if w < thr and self.gripper_cmd[self.arm] != "close":
            rec["warning"] = SRDF_OPEN_WARNING.format(w=w, thr=thr, state=self.vla.state_gripper(w))
        return self.record(f"prepare_{self.skill['id']}", rec)

    # ------------------------------------------------------------ stage 5: entry motion + VLA phase, no stop
    def run_skill(self, n_calls: Optional[int] = None, progress=None) -> Dict:
        """Entry motion and VLA phase as one continuous stream of targets.

        1. The interpolated entry path goes into the queue (the worker starts popping it).
        2. handoff 'continuous' (default): no stop. The first policy query starts when `prefetch_steps` x step_dt_s
           of entry motion is left, so its latency is covered by the end of the entry motion; its chunk takes over
           from the target being sent when it arrives (the few entry targets still queued are superseded). handoff 'settle': the queue drains, the arm settles, the entry frame is re-measured and the
           policy reset (the evaluation protocol's stop / settle / flush), then the VLA phase starts.
        3. The VLA loop (see vla_run) keeps the queue fed for `n_calls` queries."""
        if self.entry_path is None:
            self.prepare_entry()
        arm, e = self.arm, self.cfg["execution"]
        mode = e.get("handoff", "continuous")
        self.worker.expect[arm] = True                 # from here an empty queue counts as a gap in the motion
        self.queue.clear(arm)
        self.queue.push(arm, self.entry_path, source="free")
        T_entry_cmd, path_len = self.entry_path[-1], len(self.entry_path)
        self.entry_path = None                         # used up; the next skill prepares its own
        trans: Dict = {"handoff": mode, "entry_targets": path_len}
        if mode == "settle":
            try:
                self.wait_queue(arm)
            except SafetyError as ex:
                self.worker.expect[arm] = False
                self.queue.clear()
                return self.record(f"run_{self.skill['id']}", {**trans, "safety_stop": {"query": None, "reason": str(ex)}})
            self.worker.expect[arm] = False            # the stop is intended here
            trans["settle"] = self.settle()
            self.T_W_entry = self.fm.rt_tcp_W(self.cart.hold(arm))
            self.vla.reset(arm, int(self.cfg["seed"]))
            self.worker.expect[arm] = True
        res = self._vla_loop(n_calls, progress, T_entry_cmd=T_entry_cmd)
        return self.record(f"run_{self.skill['id']}", {**trans, **res})

    def _chunk_fine(self, arm: str, ch: Dict, first: int, T_start: np.ndarray, v_start: np.ndarray,
                    t_first: float):
        """Waypoints first .. first + n_action_steps - 1 of a chunk -> fine targets every control_dt_s.

        Knot 0 is T_start (now) with velocity v_start; waypoint ``first`` is reached ``t_first`` seconds from now and
        each next one step_dt_s later. The waypoints are checked against the per-step limits first (as before the
        interpolation), then interpolated (rosdeploy.action_queue.interp_waypoints)."""
        n = int(self.cfg["execution"]["n_action_steps"])
        W = ch["T_rail_handtcp"][first:first + n]
        if self.cfg["vla"].get("gripper_command", "binary") == "continuous":
            # continuous: predicted closedness p (1 = closed), rescaled so p >= gripper_close_at is fully closed:
            # opening = (1 - min(p / close_at, 1)) x max opening; a negative prediction keeps the previous command
            w_max = float(self.cfg["vla"]["max_opening_m"])
            close_at = float(self.cfg["vla"].get("gripper_close_at", 1.0))
            grip = [None if p < 0 else float(w_max * (1.0 - min(float(p) / close_at, 1.0)))
                    for p in ch["gripper_pred"][first:first + n]]
        elif self.cfg["vla"].get("gripper_command", "binary") == "hysteresis":
            # two thresholds on the predicted gripper slot p (the policy's convention: 1 = closed, 0 = open):
            #   p >= gripper_close_above -> "close" (fully closed: MoveIt 'close' / Move to gripper.close_width_m)
            #   p <= gripper_open_below  -> "open"  (fully open:   MoveIt 'open'  / Move to gripper.open_width_m)
            #   in between               -> None    (keep the previous command: no flicker near one threshold)
            hi = float(self.cfg["vla"]["gripper_close_above"])
            lo = float(self.cfg["vla"]["gripper_open_below"])
            grip = ["close" if p >= hi else "open" if p <= lo else None
                    for p in ch["gripper_pred"][first:first + n]]
        else:
            grip = ["open" if g > 0.5 else "close" for g in ch["gripper_open"][first:first + n]]
        check_path(T_start, W, self.cfg["safety"])        # waypoint steps vs max_step_m / max_step_rad per step_dt
        t_knots = t_first + self.step_dt * np.arange(len(W))
        poses, g_fine, _ = interp_waypoints(T_start, W, t_knots, self.control_dt, v_start, grip)
        return poses, g_fine

    def _vla_loop(self, n_calls: Optional[int], progress=None, T_entry_cmd: Optional[np.ndarray] = None) -> Dict:
        """Query the policy `n_calls` times while the worker keeps popping (every control_dt_s).

        Each query starts when the arm's queue holds `prefetch_steps` x step_dt_s of motion or less (0 = when it is
        empty). Every chunk, the first included, is time-aligned to its observation: waypoint j is due (j + 1)
        step_dt_s after it, and e seconds ran while the policy was thinking, so it is queued from waypoint
        k = floor(e / step_dt_s) (k + 1 if waypoint k is due in less than step_dt_s / 2). It starts at the target being sent now with its current velocity (no kink) and
        replaces what is still queued (the rest of the previous chunk, or the last entry targets)."""
        arm, e = self.arm, self.cfg["execution"]
        n_calls = int(n_calls or e["vla_calls"])
        pre = int(e.get("prefetch_steps", 0))
        pre_pts = int(round(pre * self.step_dt / self.control_dt))   # prefetch in queued points
        self.worker.expect[arm] = True
        stop, first = None, {}
        i = -1
        try:
            for i in range(n_calls):
                # 1. let the queue run down to `pre` steps of motion: the policy's latency is hidden behind them
                self.worker.wait_until(lambda: self.queue.pending(arm) <= pre_pts)
                c0, s0, pend0 = self.queue.popped[arm], self.worker.starved[arm], self.queue.pending(arm)
                T_meas = self.io.tcp(arm)
                track = pose_step(T_meas, self.worker.last.get(arm, T_meas))
                if i == 0 and T_entry_cmd is not None:
                    # the arm's distance to the entry pose when the policy first looks (it may still be moving)
                    d = pose_step(T_meas, T_entry_cmd)
                    first = {"entry_err_at_first_query_m": d[0], "entry_err_at_first_query_deg": float(np.degrees(d[1]))}
                # 2. observation + policy call (the worker keeps popping meanwhile)
                ch = self.vla_query()
                self.worker.check()                             # a safety stop during the query ends the loop
                # 3. time-aligned to its observation: waypoint j is due (j + 1) step_dt after it, and `el` seconds
                #    ran during the query, so the chunk starts at waypoint k = floor(el / step_dt). It takes over from
                #    the target being sent now, with its current velocity, and replaces what is still queued: the rest
                #    of the previous chunk, or for the first query the last entry targets (the policy predicted from
                #    where it saw the arm, so appending behind the entry goal could send the arm back)
                H = len(ch["T_rail_handtcp"])
                c1 = self.queue.popped[arm]
                el = (c1 - c0) * self.control_dt                  # node time that ran during the query
                k = int(el // self.step_dt)
                if (k + 1) * self.step_dt - el < 0.5 * self.step_dt:
                    k += 1                                        # waypoint k is almost due: aim at the next one, so
                                                                  # the first segment lasts >= step_dt / 2 (no jump)
                k = min(k, H - 1)
                T0 = self.worker.last.get(arm, T_meas)
                poses, grip = self._chunk_fine(arm, ch, k, T0, self.worker.velocity(arm),
                                               max((k + 1) * self.step_dt - el, 0.5 * self.step_dt))
                # RViz: this chunk's waypoints (k .. k + n_action_steps - 1 executed) and the targets being queued
                self._viz_chunk(ch, k, poses, T_meas, f"query {len(self.vla_steps)}")
                m = self.queue.popped[arm] - c1                   # points popped while interpolating: skip them
                dropped = self.queue.pending(arm)                 # entry / previous-chunk points superseded
                self.queue.replace(arm, poses[m:], gripper=grip[m:], source="vla")
                row = {"query": len(self.vla_steps), "latency_s": ch["latency_s"], "steps_during_query": el / self.step_dt,
                       "queued_from_waypoint": k, "pending_at_query_s": pend0 * self.control_dt,
                       "superseded_s": dropped * self.control_dt,
                       "starved_s": (self.worker.starved[arm] - s0) * self.control_dt,
                       "track_err_m": track[0], "track_err_deg": float(np.degrees(track[1])),
                       "gripper_cmd": self.gripper_cmd[arm], "opening_m": ch["obs"]["opening_m"]}
                self.vla_steps.append(row)
                self._save_chunk(ch, row["query"])
                if progress:
                    progress(i, row)
            self.wait_queue(arm)                                # the last chunk runs to its end
        except SafetyError as ex:                               # the arms already hold their measured pose
            stop = {"query": i, "reason": str(ex)}
            self.queue.clear()
        finally:
            self.worker.expect[arm] = False
        return {"arm": arm, "n_calls": n_calls, "prefetch_steps": pre, "control_dt_s": self.control_dt, **first,
                "safety_stop": stop, "gripper_errors": list(self.gripper_errors),
                "starved_s_total": float(sum(r["starved_s"] for r in self.vla_steps)),
                "steps": self.vla_steps, "client_log": self.vla.log[-n_calls:]}

    def _save_chunk(self, ch: Dict, query: int) -> None:
        np.savez_compressed(os.path.join(self.out, f"vla_{self.skill['id']}_{query:03d}.npz"),
                            actions=ch["actions"], state=ch["state"], T_rail_handtcp=ch["T_rail_handtcp"],
                            wrist=ch["obs"]["wrist"], head=ch["obs"]["head"])

    def vla_run(self, n_calls: Optional[int] = None, progress=None) -> Dict:
        """Continuous VLA phase from wherever the arm is (e.g. after the step-by-step cells), same loop as run_skill."""
        return self.record(f"vla_{self.skill['id']}", self._vla_loop(n_calls, progress))

    # ------------------------------------------------------------ step-by-step debugging (stops between steps)
    def execute_entry(self) -> Dict:
        """Debug: queue the entry path, wait until it has been popped, settle, measure the arrival. With handoff
        'settle', the entry frame is then re-measured and the policy reset."""
        if self.entry_path is None:
            self.prepare_entry()
        self.queue.clear(self.arm)
        self.queue.push(self.arm, self.entry_path, source="free")
        T_goal = self.entry_path[-1]
        self.entry_path = None
        r = self._run_and_settle([self.arm])
        T = self.io.tcp(self.arm)
        dp, dr = pose_step(T, self.plan_cand["T_rail_handtcp"])
        rec = {**r, "arrival_err_m": dp, "arrival_err_deg": float(np.degrees(dr)),
               "arrival_vs_last_target_m": pose_step(T, T_goal)[0]}
        tol = self.cfg["execution"]
        if dp > float(tol["arrival_tol_m"]) or dr > float(tol["arrival_tol_rad"]):
            rec["warning"] = (f"arrival error {dp * 1e3:.1f} mm / {np.degrees(dr):.1f} deg above "
                              f"{float(tol['arrival_tol_m']) * 1e3:.0f} mm / {np.degrees(float(tol['arrival_tol_rad'])):.1f} deg")
        if self.cfg["execution"].get("handoff", "continuous") == "settle":
            self.T_W_entry = self.fm.rt_tcp_W(self.cart.hold(self.arm))
            self.vla.reset(self.arm, int(self.cfg["seed"]))
        self.record(f"execute_{self.skill['id']}", rec)
        if r["safety_stop"]:
            raise SafetyError(f"entry motion stopped: {r['safety_stop']} (record execute_{self.skill['id']})")
        return rec

    # ------------------------------------------------------------ stage 6 (debug): one VLA query at a time
    def observe_vla(self):
        v = self.cfg["vla"]
        wrist = self.io.camera(v["wrist_cameras"][self.arm]).rgb
        head = self.io.camera(v["head_camera"]).rgb
        T_W_now = self.fm.rt_tcp_W(self.io.tcp(self.arm))
        return wrist, head, T_W_now, self.io.opening(self.arm)

    def vla_query(self) -> Dict:
        """One policy query (no motion): the chunk, for inspection before executing it."""
        wrist, head, T_W_now, w = self.observe_vla()
        self.chunk = self.vla.act(self.arm, self.skill["instruction"], wrist, head, T_W_now, self.T_W_entry, w, self.fm)
        self.chunk["obs"] = {"wrist": wrist, "head": head, "T_W_now": T_W_now, "opening_m": w}
        # RViz: all H predicted waypoints as soon as the reply arrives (the loop / vla_execute republish it with the
        # executed range and the interpolated controller targets once they are known)
        self._viz_chunk(self.chunk, 0, None, self.fm.hand_tcp_rail(T_W_now), f"query {len(self.vla_steps)} (received)")
        return self.chunk

    def _viz_chunk(self, ch: Dict, first: int, poses: Optional[np.ndarray], T_now: Optional[np.ndarray],
                   label: str) -> None:
        """Publish the chunk's TCP markers (rosdeploy.tcp_markers). Visualization never stops the motion: errors are
        recorded on the session, not raised."""
        if self.tcp_viz is None:
            return
        try:
            n = int(self.cfg["execution"]["n_action_steps"])
            self.tcp_viz.publish(ch, first, n, poses, T_now, f"{self.arm} {label}")
        except Exception as ex:                         # noqa: BLE001  (RViz output only)
            self.viz_error = repr(ex)

    def preview_vla(self, chunk: Optional[Dict] = None) -> Dict:
        """Debug: publish a chunk's hand_tcp targets to RViz WITHOUT moving (viz.tcp_marker_topic). The targets are
        the ones vla_execute would queue: the first n_action_steps waypoints, interpolated every control_dt_s from the
        target being held, at rest, with the same per-step safety check. Returns a summary; a chunk that fails the
        safety check is still drawn (waypoints only) and the failure reported."""
        ch = chunk or self.chunk
        n = min(int(self.cfg["execution"]["n_action_steps"]), len(ch["T_rail_handtcp"]))
        T0 = self.worker.last.get(self.arm, self.io.tcp(self.arm)) if self.worker else self.io.tcp(self.arm)
        T_now = self.io.tcp(self.arm)
        try:
            poses, _ = self._chunk_fine(self.arm, ch, 0, T0, np.zeros(3), self.step_dt)
            safety = None
        except SafetyError as ex:                       # would be stopped by vla_execute: show the waypoints anyway
            poses, safety = None, str(ex)
        self._viz_chunk(ch, 0, poses, T_now, f"preview (query {len(self.vla_steps)})")
        W = ch["T_rail_handtcp"][:n]
        steps = np.linalg.norm(np.diff(np.r_[T0[None, :3, 3], W[:, :3, 3]], axis=0), axis=1)
        return {"topic": getattr(self.tcp_viz, "topic", None), "frame": self.cfg["robot"]["base_frame"],
                "n_executed": n, "n_predicted": len(ch["T_rail_handtcp"]), "n_fine_targets": 0 if poses is None else len(poses),
                "start_xyz": T0[:3, 3].round(4).tolist(), "end_xyz": W[-1, :3, 3].round(4).tolist(),
                "travel_m": float(steps.sum()), "max_step_m": float(steps.max()),
                "gripper_pred": np.asarray(ch["gripper_pred"][:n]).round(3).tolist(), "safety": safety,
                "viz_error": getattr(self, "viz_error", None)}

    def vla_execute(self, chunk: Optional[Dict] = None) -> Dict:
        """Debug: the first n_action_steps waypoints of a chunk, interpolated every control_dt_s (waypoints step_dt_s
        apart), each with its binary gripper command; wait until the worker has popped them (the arm then holds the
        last one)."""
        ch = chunk or self.chunk
        e = self.cfg["execution"]
        n = min(int(e["n_action_steps"]), len(ch["T_rail_handtcp"]))
        self.queue.clear(self.arm)
        t0 = self.io.now()
        try:
            # from the target being held, at rest; waypoint 0 one step_dt_s from now; interpolated every control_dt_s
            T0 = self.worker.last.get(self.arm, self.io.tcp(self.arm))
            poses, grip = self._chunk_fine(self.arm, ch, 0, T0, np.zeros(3), self.step_dt)
            self._viz_chunk(ch, 0, poses, self.io.tcp(self.arm), f"query {len(self.vla_steps)}")
            self.queue.push(self.arm, poses, gripper=grip, source="vla")
            self.wait_queue(self.arm)
            err = None
        except SafetyError as ex:                      # the arm already holds its measured pose
            err = str(ex)
            self.queue.clear()
        T_end = self.io.tcp(self.arm)
        dp, dr = pose_step(T_end, ch["T_rail_handtcp"][n - 1])
        row = {"query": len(self.vla_steps), "n_executed": n, "latency_s": ch["latency_s"], "exec_s": self.io.now() - t0,
               "track_err_m": dp, "track_err_deg": float(np.degrees(dr)), "gripper_cmd": self.gripper_cmd[self.arm],
               "opening_m": self.io.opening(self.arm), "safety_stop": err}
        self.vla_steps.append(row)
        self._save_chunk(ch, row["query"])
        if err:
            raise SafetyError(err)
        return row

    def end_vla(self) -> Dict:
        """End of the VLA phase: empty the queue and hold the measured pose (no controller switch)."""
        self.queue.clear(self.arm)
        T = self.cart.hold(self.arm)
        return self.record(f"end_vla_{self.skill['id']}", {"hold_hand_tcp_rail_xyz": T[:3, 3],
                                                            "controllers": self.switch.arm_states((self.arm,))})

    # ------------------------------------------------------------ stage 7: retreat
    def lift(self, dz: Optional[float] = None) -> Dict:
        """Straight-up TCP goal (rail z): MoveIt plan -> interpolated targets in the queue -> Cartesian controller."""
        dz = float(self.skill.get("lift_after_m", 0.0) if dz is None else dz)
        T = self.io.tcp(self.arm).copy()
        T[2, 3] += dz
        r = self.moveit.plan_pose(self.arm, T)
        rec = {"dz": dz, "planned": r["ok"], "error_code": r["error_code"]}
        if r["ok"]:
            self.queue.clear(self.arm)
            rec["queue"] = self.queue_plan(self.arm, r, source="lift")
            rec.update(self._run_and_settle([self.arm]))
            rec["arrival_err_m"] = pose_step(self.io.tcp(self.arm), T)[0]
        return self.record(f"lift_{self.skill['id']}", rec)

    def ready(self) -> Dict:
        """Both arms to the SRDF ready joints: one plan per arm (both from the current state), queued and popped
        together, so both arms move at the same time."""
        out = {}
        self.queue.clear()
        for a in ("left", "right"):
            r = self.moveit.plan_ready(a)
            out[a] = {"planned": r["ok"], "error_code": r["error_code"]}
            if r["ok"]:
                out[a]["queue"] = self.queue_plan(a, r, source="ready")
        out.update(self._run_and_settle([a for a in ("left", "right") if out[a]["planned"]]))
        return self.record("ready", out)

    def stop(self) -> Dict:
        """Emergency / reset: drop every queued action and hold both arms at their measured pose (the worker keeps
        running with an empty queue)."""
        self.queue.clear()
        return {a: self.cart.hold(a)[:3, 3].round(4).tolist() for a in ("left", "right")}

    def close(self):
        """Stop the worker, free the policy server (it serves one client at a time), stop the ROS node. Safe to call
        twice; the notebook's setup cell calls it on a previous session before creating a new one."""
        if self.worker is not None:
            self.worker.stop()                 # no more targets; the controllers keep the last one
            self.worker = None
        if self._grip_pool is not None:
            self._grip_pool.shutdown(wait=False)
            self._grip_pool = None
        if self.vla is not None:
            self.vla.close()                   # closes the socket: the server can accept the next client
            self.vla = None
        if self.moveit is not None:
            self.moveit.shutdown()             # moveit_py: stops its MoveItCpp node
            self.moveit = None
        if self.io is not None:
            self.io.shutdown()
            self.io = None

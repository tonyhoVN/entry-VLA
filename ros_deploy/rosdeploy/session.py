"""One deployment session: every stage is one method that stores its output, so a notebook can run, inspect and
re-run the stages one by one. Records go to <out_root>/<timestamp>/ (stage JSONs, frame-0 npz, VLA chunks).

Stages: connect (activates both arms' Cartesian controllers, once) -> observe (+ TCP source benchmark) -> frame0 ->
predict_entry -> plan_entry -> prepare_entry -> execute_entry -> handoff (stop, settle, flush, reset the policy) ->
vla_query / vla_execute / vla_run -> end_vla (hold) -> lift / ready.

Every arm motion goes through one ActionQueue (rosdeploy.action_queue) popped every execution.step_dt_s by the
operational-space controllers: interpolated MoveIt plans in free motion, the policy's waypoints in the VLA phase.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import yaml

from .action_queue import ActionQueue, cubic_resample, joint_trajectory_arrays, path_steps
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
    if cfg["entry"]["mode"] not in ("ssh", "local", "file"):
        raise ValueError("entry.mode must be ssh, local or file")
    for k in cfg["entry"]["frame0_cameras"].values():
        if k not in cfg["cameras"] or not cfg["cameras"][k].get("depth_topic"):
            raise ValueError(f"frame-0 camera {k} needs a cameras entry with a depth_topic")
    for k in [cfg["vla"]["head_camera"], *cfg["vla"]["wrist_cameras"].values()]:
        if k not in cfg["cameras"]:
            raise ValueError(f"VLA camera {k} not in cameras")
    e = cfg["execution"]
    if not (1 <= int(e["vla_calls"]) <= 200 and 1 <= int(e["n_action_steps"]) <= 50 and 0.01 <= float(e["step_dt_s"]) <= 1.0):
        raise ValueError("execution: vla_calls in [1, 200], n_action_steps in [1, 50], step_dt_s in [0.01, 1]")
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
        self.io = self.switch = self.moveit = self.cart = self.vla = None
        self.T_W_entry: Optional[np.ndarray] = None
        self.gripper_cmd: Dict[str, Optional[str]] = {"left": None, "right": None}
        self.queue = ActionQueue()                 # EE targets + gripper commands of both arms, popped every step_dt_s
        self.plan = None
        self.prep: Optional[Dict] = None           # the last interpolated plan (for plots)

    # ------------------------------------------------------------ bookkeeping
    def record(self, stage: str, data: Dict) -> Dict:
        self.records[stage] = data
        json.dump(_jsonable(data), open(os.path.join(self.out, f"{stage}.json"), "w"), indent=1)
        return data

    @property
    def skill(self) -> Dict:
        return self.cfg["skills"][self.skill_idx]

    # ------------------------------------------------------------ stage 0: connect
    def connect(self, timeout_s: float = 15.0) -> Dict:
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
        return self.record("connect", {"controllers": self.switch.states(), "operational": ops,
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
    def _gripper(self, arm: str, want: str) -> None:
        """Queue callback: MoveIt open / close only when the command flips (non-blocking, the queue keeps its period)."""
        if want != self.gripper_cmd[arm]:
            self.moveit.gripper(arm, want, wait=False)
            self.gripper_cmd[arm] = want

    def run_queue(self) -> Dict:
        """Pop the queued actions of both arms every step_dt_s (node clock) until the queue is empty."""
        return self.cart.run_queue(self.queue, float(self.cfg["execution"]["step_dt_s"]), self._gripper)

    def queue_plan(self, arm: str, plan: Dict, source: str = "free") -> Dict:
        """Coarse MoveIt joint trajectory -> cubic resampling every step_dt_s -> FK -> hand_tcp targets in the queue.
        Returns the fine path (times, joints, poses) and the largest step between targets (what the safety check
        will see; the first step is from the measured TCP)."""
        dt = float(self.cfg["execution"]["step_dt_s"])
        names, t, q, qd = joint_trajectory_arrays(plan["trajectory"].joint_trajectory)
        t_fine, q_fine = cubic_resample(t, q, qd, dt)        # one joint vector per step_dt_s, last one = the goal
        poses = self.io.fk_path(arm, names, q_fine)          # hand_tcp in rail_link (URDF FK)
        dp, dr = path_steps(self.io.tcp(arm), poses)
        self.queue.push(arm, poses, gripper=None, source=source)
        self.prep = {"arm": arm, "names": names, "t_coarse": t, "q_coarse": q, "t": t_fine, "q": q_fine, "poses": poses}
        return {"arm": arm, "n_coarse": len(t), "n_fine": len(t_fine), "duration_s": float(t_fine[-1]),
                "velocities_from_plan": qd is not None, "max_step_m": dp, "max_step_deg": float(np.degrees(dr)),
                "queued": self.queue.pending(arm)}

    def _run_and_settle(self, arms) -> Dict:
        """Run the queue; on a safety stop the arms already hold their measured pose. Then settle every arm."""
        try:
            run, err = self.run_queue(), None
        except SafetyError as ex:
            run, err = None, str(ex)
        st = {a: self.settle(a) for a in arms}
        return {"run": run, "safety_stop": err, "settle": st}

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
    def frame0(self) -> Dict:
        from .entry import capture_frame0, save_frame0
        arr = capture_frame0(self.io, self.fm, self.cfg)
        self.frame0_arrays = arr
        self.frame0_path = save_frame0(arr, os.path.join(self.out, "frame0_rgbd.npz"))
        return self.record("frame0", {"path": self.frame0_path, "meta": json.loads(str(arr["meta_json"])),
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
        self.cands = candidates(pred, self.fm, int(self.cfg["entry"]["max_candidates"]))
        rows = [{"rank": c["rank"], "rt_tcp_W_xyz": c["T_W_rttcp"][:3, 3], "hand_tcp_rail_xyz": c["T_rail_handtcp"][:3, 3],
                 "medoid_score": c["medoid_score"]} for c in self.cands]
        return self.record(f"entry_{sk['id']}", {"skill": sk["id"], "arm": self.arm, "source": pred.get("source"),
                                                 "centroid_world": pred.get("centroid_world"),
                                                 "n_object_points": pred.get("n_object_points"),
                                                 "wall_s": pred.get("wall_s"), "candidates": rows})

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
        """Interpolate the entry plan and fill the queue (no motion yet): cubic resampling at step_dt_s + FK."""
        if self.plan is None:
            raise RuntimeError("no successful plan (plan_entry first)")
        self.queue.clear(self.arm)
        q = self.queue_plan(self.arm, self.plan)
        # FK of the plan's last point vs the candidate: what MoveIt's goal tolerance / IK left over
        dp, dr = pose_step(self.prep["poses"][-1], self.plan_cand["T_rail_handtcp"])
        return self.record(f"prepare_{self.skill['id']}", {**q, "plan_end_vs_goal_m": dp,
                                                           "plan_end_vs_goal_deg": float(np.degrees(dr))})

    def execute_entry(self) -> Dict:
        """Pop the queued entry path every step_dt_s through the Cartesian controller, settle, measure the arrival."""
        if not self.queue.pending(self.arm):
            self.prepare_entry()
        r = self._run_and_settle([self.arm])
        T = self.io.tcp(self.arm)
        dp, dr = pose_step(T, self.plan_cand["T_rail_handtcp"])
        rec = {**r, "arrival_err_m": dp, "arrival_err_deg": float(np.degrees(dr))}
        tol = self.cfg["execution"]
        if dp > float(tol["arrival_tol_m"]) or dr > float(tol["arrival_tol_rad"]):
            rec["warning"] = (f"arrival error {dp * 1e3:.1f} mm / {np.degrees(dr):.1f} deg above "
                              f"{float(tol['arrival_tol_m']) * 1e3:.0f} mm / {np.degrees(float(tol['arrival_tol_rad'])):.1f} deg")
        self.record(f"execute_{self.skill['id']}", rec)
        if r["safety_stop"]:
            raise SafetyError(f"entry motion stopped: {r['safety_stop']} (record execute_{self.skill['id']})")
        return rec

    # ------------------------------------------------------------ stage 5: handoff
    def settle(self, arm: Optional[str] = None) -> Dict:
        """Stop and settle: arm joint speeds below settle_vel for settle_time (node clock), then flush."""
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

    def handoff(self) -> Dict:
        """Planner -> VLA: settle, empty the queue, hold the measured TCP (the same Cartesian controller keeps running),
        record the entry TCP, reset the policy history."""
        st = self.settle()
        self.queue.clear(self.arm)
        ctrl = self.switch.arm_states((self.arm,))
        cart = self.cfg["controllers"]["cartesian"].format(arm=self.arm)
        if ctrl.get(cart) != "active":
            raise RuntimeError(f"{cart} is {ctrl.get(cart)}: run s.activate_operational() (connect does it)")
        T_hold = self.cart.hold(self.arm)
        self.T_W_entry = self.fm.rt_tcp_W(T_hold)
        if self.vla is None:
            from .vla import SmolVLAClient
            self.vla = SmolVLAClient(self.cfg)
        self.vla.reset(self.arm, int(self.cfg["seed"]))
        self.vla_steps: List[Dict] = []
        w = self.io.opening(self.arm)
        rec = {**st, "controllers": ctrl, "entry_rt_tcp_W_xyz": self.T_W_entry[:3, 3], "opening_m": w,
               "vla_server": {k: self.vla.info.get(k) for k in ("checkpoint", "frame", "gripper_state")}}
        thr = float(self.cfg["vla"]["max_opening_m"]) - float(self.cfg["vla"]["closed_margin_m"])
        if w < thr and self.gripper_cmd[self.arm] != "close":
            rec["warning"] = SRDF_OPEN_WARNING.format(w=w, thr=thr, state=self.vla.state_gripper(w))
        return self.record(f"handoff_{self.skill['id']}", rec)

    # ------------------------------------------------------------ stage 6: VLA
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
        return self.chunk

    def vla_execute(self, chunk: Optional[Dict] = None) -> Dict:
        """Queue the first n_action_steps waypoints of a chunk as they are (already spaced by step_dt_s, no
        interpolation), each with its binary gripper command, and pop them every step_dt_s."""
        ch = chunk or self.chunk
        e = self.cfg["execution"]
        n = min(int(e["n_action_steps"]), len(ch["T_rail_handtcp"]))
        grip = ["open" if g > 0.5 else "close" for g in ch["gripper_open"][:n]]
        self.queue.clear(self.arm)
        self.queue.push(self.arm, ch["T_rail_handtcp"][:n], gripper=grip, source="vla")
        t0 = self.io.now()
        try:
            self.run_queue()
            err = None
        except SafetyError as ex:                      # the arm already holds its measured pose
            err = str(ex)
        T_end = self.io.tcp(self.arm)
        dp, dr = pose_step(T_end, ch["T_rail_handtcp"][n - 1])
        row = {"query": len(self.vla_steps), "n_executed": n, "latency_s": ch["latency_s"], "exec_s": self.io.now() - t0,
               "track_err_m": dp, "track_err_deg": float(np.degrees(dr)), "gripper_cmd": self.gripper_cmd[self.arm],
               "opening_m": self.io.opening(self.arm), "safety_stop": err}
        self.vla_steps.append(row)
        np.savez_compressed(os.path.join(self.out, f"vla_{self.skill['id']}_{row['query']:03d}.npz"),
                            actions=ch["actions"], state=ch["state"], T_rail_handtcp=ch["T_rail_handtcp"],
                            wrist=ch["obs"]["wrist"], head=ch["obs"]["head"])
        if err:
            raise SafetyError(err)
        return row

    def vla_run(self, n_calls: Optional[int] = None, progress=None) -> Dict:
        """Continuous execution: query + execute, n_calls times (TASK.md: 20, no termination check)."""
        n_calls = int(n_calls or self.cfg["execution"]["vla_calls"])
        stop = None
        for i in range(n_calls):
            self.vla_query()
            try:
                row = self.vla_execute()
            except SafetyError as ex:
                # the arm already holds its measured pose; end the loop but keep the record (and the next cells)
                stop = {"query": i, "reason": str(ex)}
                if progress:
                    progress(i, self.vla_steps[-1])
                break
            if progress:
                progress(i, row)
        return self.record(f"vla_{self.skill['id']}", {"arm": self.arm, "n_calls": n_calls, "safety_stop": stop,
                                                        "steps": self.vla_steps, "client_log": self.vla.log[-n_calls:]})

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
        """Emergency / reset: drop every queued action and hold both arms at their measured pose."""
        self.queue.clear()
        return {a: self.cart.hold(a)[:3, 3].round(4).tolist() for a in ("left", "right")}

    def close(self):
        if self.vla is not None:
            self.vla.close()
        if self.moveit is not None:
            self.moveit.shutdown()             # moveit_py: stops its MoveItCpp node
        if self.io is not None:
            self.io.shutdown()

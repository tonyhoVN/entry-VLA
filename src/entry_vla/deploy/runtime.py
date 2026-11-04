"""Deployment runtime: execute a TaskGraph on a SimBackend, both arms in one control loop.

Each control step the scheduler
  1. starts every node that is next in the sequence of each of its arms, whose arms are free and whose dependencies
     have succeeded (so independent skills of the two arms run in parallel, and skills of one arm run in order);
  2. asks every running skill for its arms' commands; free arms hold their last command;
  3. steps the backend once with the merged two-arm command and passes the observation to every running skill.

A skill (SkillRun) has two phases, recorded as rec['motion'] and rec['manipulation']:
  motion        entry: the entry predictor proposes the VLA entry pose(s) for the skill's arm(s);
                transit: the motion planner's waypoints drive the arm(s) there from wherever the previous skill
                ended, and the skill stays in transit while the backend still runs a stored planner path
                (backend_info['path_remaining']); the gripper keeps its current command (the last command of the
                arm's previous VLA phase);
                settle: hold the entry until arrived and stopped, then flush (command the measured pose); a two-arm
                skill waits here until both arms have settled, then both hand over in the same step;
  manipulation  the frozen VLA runs receding-horizon on the skill's VLA instruction (per arm:
                node['vla_instruction_by_arm'] when set, else node['vla_instruction']); the termination monitor
                decides success / failure; the VLA time budget comes from the library
                (node['library']['vla_timeout_s']);
  done          success, or failure with a reason (entry / planning / not arrived / monitor failure / timeout).
A failed skill stops the episode (re-execution is not implemented yet) unless ``continue_on_failure``: then the plan
runs to its end and a dependent skill starts once its dependencies have finished, whatever their outcome.
Open-loop mode (``vla_open_loop_steps`` > 0, no monitor): the VLA runs exactly that many control steps, then the skill
ends UNJUDGED (record success = None) and the arm goes on with its next skill. Success of the whole task is measured
separately from the simulator predicate (``success_key``) for labelling only; the monitor never reads it.
Optional parking (``park_finished_arms``, a fixed deployment rule, not learned): an arm whose skills are all done lifts
its TCP by ``park_lift_m`` and returns to its start pose while the other arm continues, as the RoboTwin demonstrations
do after a hand-off placement; with ``retreat_at_end`` the arm(s) of the last skill park too before the episode ends.
Parking never fails the episode; its arrival is recorded.
Optional lift after a grasp (``lift_after_grasp_m``, fixed rule): when a grasp skill ends, its arm lifts the TCP
straight up by that distance (gripper command kept) before its next skill can start, as the demonstrations lift a
picked object before carrying it. Recorded in 'parks' with kind 'lift_after_grasp'.
Optional retract wait (``wait_for_retract_same_object``, fixed rule): a skill does not start while another arm is
running a skill that shares an object or target with it (skill_decompose.plan_object_key of 'object' / 'target'), or is
parking after such a skill, so the second arm reaches for the object (or the shared container) only after the first
arm has finished and retracted to its start pose. Which arm goes first follows the plan order: a skill also waits for
an earlier, unfinished skill of another arm that shares an object or target with it.
If the backend puts ``obs.oracle['diagnostics']`` (privileged simulator state), it is copied into the skill record at
the handoff and at the end, for labelling only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ..geometry.rotations import geodesic_angle
from ..perception.skill_decompose import plan_object_key
from ..policies.base import CommandArbiter
from ..sim.contracts import ARMS, BimanualTcpCommand, Observation
from .components import ArmPlanner, ArmPolicy, EntryPredictor, describe_components
from .monitor import SkillMonitor
from .task_graph import TaskGraph

RUNTIME_VERSION = "deploy_runtime_v1"
SURFACES = {"table", "the table", "tabletop", "table top", "desk", "counter", "surface"}


@dataclass
class ExecConfig:
    n_action_steps: int = 8              # VLA waypoints executed per query
    max_total_steps: int = 3000          # episode budget (all skills, planner + VLA)
    pos_tol: float = 0.01                # arrival tolerance at the entry (m)
    rot_tol: float = 0.05                # rad
    vel_tol: float = 0.02                # joint speed for "stopped" (rad/s)
    settle_steps: int = 3                # consecutive arrived + stopped steps
    max_settle_steps: int = 30
    default_vla_timeout_s: Dict[str, float] = field(default_factory=lambda: {
        "grasp": 20.0, "place": 20.0, "contact": 20.0, "held": 25.0, "handover": 30.0})
    success_key: str = "success"         # simulator task predicate, LABELLING ONLY
    park_finished_arms: bool = False     # lift + return to the start pose once an arm has no skills left
    park_lift_m: float = 0.10
    park_max_steps: int = 40             # per park leg (lift, home)
    wait_for_retract_same_object: bool = False   # wait for the other arm's park when it last handled the same object
    vla_open_loop_steps: int = 0         # > 0: no monitor, the VLA runs this many control steps, outcome unjudged
    continue_on_failure: bool = False    # run the plan to its end; dependents start once dependencies have finished
    lift_after_grasp_m: float = 0.0      # > 0: after a grasp skill, lift the TCP this far (world z) before the arm's next skill
    retreat_at_end: bool = False         # with park_finished_arms: the arm(s) of the last skill also park before the end


def _executing(obs: Observation, arms) -> bool:
    """The backend is still running a stored planner path for one of ``arms`` (backend_info['path_remaining'])."""
    rem = (obs.backend_info or {}).get("path_remaining") or {}
    return any(rem.get(a, 0) > 0 for a in arms)


def _T(obs: Observation, a: str) -> np.ndarray:
    return obs.arms[a].T_WE


class SkillRun:
    def __init__(self, node: Dict[str, Any], entry: EntryPredictor, planner: ArmPlanner, policy: ArmPolicy,
                 monitor: SkillMonitor, cfg: ExecConfig, arbiter: CommandArbiter):
        self.node, self.arms = node, list(node["arms"])
        self.entry, self.planner, self.policy, self.monitor, self.cfg = entry, planner, policy, monitor, cfg
        self.arbiter = arbiter
        self.stage, self.result, self.reason = "entry", None, None
        self.vla_timeout_s = (node.get("library") or {}).get("vla_timeout_s") or cfg.default_vla_timeout_s[node["kind"]]
        self.instruction = {a: (node.get("vla_instruction_by_arm") or {}).get(a, node["vla_instruction"])
                            for a in self.arms}
        self.motion: Dict[str, Any] = {}
        self.manip: Dict[str, Any] = {"vla_instruction": self.instruction,
                                      "vla_instruction_source": node.get("vla_instruction_source", "plan"),
                                      "vla_timeout_s": self.vla_timeout_s}
        self.rec: Dict[str, Any] = {"id": node["id"], "skill": node["skill"], "object": node["object"],
                                    "target": node.get("target"), "library_skill": node.get("library_skill"),
                                    "arms": self.arms, "motion": self.motion, "manipulation": self.manip,
                                    "stages": []}

    # -------------------------------------------------------------- stage bookkeeping
    def _enter(self, stage: str, obs: Observation) -> None:
        self.stage = stage
        phase = {"vla": "manipulation", "done": "end"}.get(stage, "motion")
        self.rec["stages"].append({"phase": phase, "stage": stage, "step": obs.step, "t_s": round(obs.time, 4)})

    def _finish(self, ok: bool, reason: str, obs: Observation, judged: bool = True) -> None:
        for who in (f"planner:{self.node['id']}", f"vla:{self.node['id']}"):
            self.arbiter.release(who, self.arms)
        self.result, self.reason = ok, reason
        if self.stage == "vla":
            self.manip["end_step"] = obs.step
        elif "end_step" not in self.motion:
            self.motion["end_step"] = obs.step
        self._enter("done", obs)
        self.rec.update({"success": ok if judged else None, "terminated_by": reason, "end_step": obs.step,
                         "end_t_s": round(obs.time, 4)})
        if "diagnostics" in obs.oracle:
            self.rec["oracle_diagnostics_at_end"] = obs.oracle["diagnostics"]

    # -------------------------------------------------------------- lifecycle
    def begin(self, obs: Observation, gripper_now: Dict[str, float]) -> None:
        self.rec.update({"start_step": obs.step, "start_t_s": round(obs.time, 4)})
        self.motion["start_step"] = obs.step
        self._enter("entry", obs)
        t0 = time.perf_counter()
        try:
            prop = self.entry.predict(obs, self.node, gripper_now)
        except Exception as e:                                          # recorded as a skill failure, not swallowed
            self.motion["entry"] = {"error": repr(e)}
            return self._finish(False, "entry:error", obs)
        self.goal, self.grip = prop.T_WE, prop.gripper
        self.motion["entry"] = {"source": prop.source, "T_WE": {a: prop.T_WE[a].tolist() for a in self.arms},
                                "info": prop.info, "wall_s": round(time.perf_counter() - t0, 4)}
        self.motion["gripper"] = prop.gripper                          # kept from the previous VLA phase
        self.paths, plans, tried = {}, {}, {}
        for a in self.arms:
            # ranked candidates (EntryProposal.candidates): the first that plans is taken; the others stay recorded
            cands = prop.candidates.get(a) or [self.goal[a]]
            tried[a] = []
            for rank, T in enumerate(cands):
                path, info = self.planner.plan(obs, a, T)
                tried[a].append({"rank": rank, "ok": path is not None, "reason": info.get("reason")})
                plans[a] = info
                if path is not None:
                    self.goal[a] = np.asarray(T, np.float64)
                    break
            if path is None:
                self.motion["plan"], self.motion["candidates_tried"] = plans, tried
                why = info.get("reason") if len(cands) == 1 else f"all_{len(cands)}_candidates_rejected"
                return self._finish(False, f"planning:{a}:{why}", obs)
            self.paths[a] = list(path)
        self.motion["plan"] = plans
        if prop.candidates:
            self.motion["candidates_tried"] = tried
            self.motion["entry"]["selected_rank"] = {a: tried[a][-1]["rank"] for a in self.arms}
            self.motion["entry"]["T_WE_selected"] = {a: self.goal[a].tolist() for a in self.arms}
        self.arbiter.acquire(f"planner:{self.node['id']}", self.arms)
        self.settled = {a: 0 for a in self.arms}
        self.settle_steps = 0
        self._enter("transit", obs)

    def commands(self, obs: Observation) -> Dict[str, tuple]:
        if self.stage == "transit":
            return {a: (self.paths[a].pop(0) if self.paths[a] else self.goal[a], self.grip[a]) for a in self.arms}
        if self.stage == "settle":
            return {a: (self.goal[a], self.grip[a]) for a in self.arms}
        if self.stage == "flush":
            return {a: (_T(obs, a).copy(), self.grip[a]) for a in self.arms}
        if self.stage == "vla":
            if not all(self.queue[a] for a in self.arms):
                q0 = time.perf_counter()
                for a in self.arms:
                    T, g = self.policy.act(obs, a, self.instruction[a], self.entry_T[a])
                    n = min(self.cfg.n_action_steps, len(T))
                    self.queue[a] = [(T[k], float(g[k])) for k in range(n)]
                self.queries += 1
                self.query_latency.append(time.perf_counter() - q0)
            out = {a: self.queue[a].pop(0) for a in self.arms}
            self.last_grip = {a: out[a][1] for a in self.arms}
            return out
        raise RuntimeError(f"{self.node['id']}: no commands in stage {self.stage!r}")

    def after_step(self, obs: Observation) -> None:
        if self.stage == "transit":
            if any(self.paths.values()) or _executing(obs, self.arms):
                return
            self._enter("settle", obs)                                   # this step already counts for settling
        if self.stage == "settle":
            self.settle_steps += 1
            for a in self.arms:
                dq = obs.arms[a].dq
                ok = (np.linalg.norm(_T(obs, a)[:3, 3] - self.goal[a][:3, 3]) < self.cfg.pos_tol
                      and float(geodesic_angle(_T(obs, a)[:3, :3], self.goal[a][:3, :3])) < self.cfg.rot_tol
                      and dq is not None and float(np.max(np.abs(dq))) < self.cfg.vel_tol)
                self.settled[a] = self.settled[a] + 1 if ok else 0
            if all(v >= self.cfg.settle_steps for v in self.settled.values()):    # both arms of a dual skill at once
                self._enter("flush", obs)
            elif self.settle_steps >= self.cfg.max_settle_steps:
                self.motion["arrival"] = self._arrival(obs)
                self._finish(False, "transit:not_arrived", obs)
        elif self.stage == "flush":
            self.motion["arrival"] = self._arrival(obs)
            self.motion["end_step"] = self.manip["start_step"] = obs.step
            self.arbiter.release(f"planner:{self.node['id']}", self.arms)
            self.arbiter.acquire(f"vla:{self.node['id']}", self.arms)
            self.entry_T = {a: _T(obs, a).copy() for a in self.arms}       # measured handoff pose
            for a in self.arms:
                self.policy.reset(a)                                         # history reset at the handoff
            self.queue = {a: [] for a in self.arms}
            self.queries, self.query_latency, self.vla_steps = 0, [], 0
            self.last_grip = dict(self.grip)
            if not self.cfg.vla_open_loop_steps:
                self.monitor.start(self.node, obs)
            self.vla_t0 = obs.time
            if "diagnostics" in obs.oracle:
                self.rec["oracle_diagnostics_at_handoff"] = obs.oracle["diagnostics"]
            self._enter("vla", obs)
        elif self.stage == "vla" and self.cfg.vla_open_loop_steps:
            self.vla_steps += 1
            if self.vla_steps >= self.cfg.vla_open_loop_steps:
                self._close_vla(obs)
                self._finish(True, "vla:open_loop_steps", obs, judged=False)
        elif self.stage == "vla":
            d = self.monitor.update(obs)
            if d.status in ("success", "failure"):
                self._close_vla(obs)
                self._finish(d.status == "success", f"monitor:{d.status}", obs)
            elif obs.time - self.vla_t0 >= self.vla_timeout_s:
                self._close_vla(obs)
                self._finish(False, "vla:timeout", obs)

    def _close_vla(self, obs: Observation) -> None:
        self.manip["vla"] = {"sim_time_s": round(obs.time - self.vla_t0, 4), "queries": self.queries,
                             "mean_query_latency_s": float(np.mean(self.query_latency)) if self.query_latency else 0.0,
                             "steps": self.vla_steps if self.cfg.vla_open_loop_steps else None,
                             "backend_info_at_end": dict(obs.backend_info)}
        self.manip["gripper_at_end"] = {a: float(v) for a, v in self.last_grip.items()}   # carried into the next motion
        self.manip["monitor_queries"] = len(self.monitor.log())

    def _arrival(self, obs: Observation) -> Dict[str, Any]:
        return {a: {"pos_err_m": float(np.linalg.norm(_T(obs, a)[:3, 3] - self.goal[a][:3, 3])),
                    "rot_err_rad": float(geodesic_angle(_T(obs, a)[:3, :3], self.goal[a][:3, :3]))} for a in self.arms}


class ParkRun:
    """Moves one arm with no skills left out of the way: lift by ``park_lift_m`` (world z), then back to its pose at
    the episode start, each leg planned by the motion planner. Keeps the gripper command. Never fails the episode.
    ``home=None``: only the lift (by ``lift_m``), e.g. after a grasp (kind 'lift_after_grasp')."""

    def __init__(self, arm: str, home: Optional[np.ndarray], grip: float, planner: ArmPlanner, cfg: ExecConfig,
                 arbiter: CommandArbiter, obs: Observation, lift_m: Optional[float] = None, kind: str = "park"):
        self.arm, self.grip, self.planner, self.cfg, self.arbiter = arm, float(grip), planner, cfg, arbiter
        lift = _T(obs, arm).copy()
        lift[2, 3] += cfg.park_lift_m if lift_m is None else lift_m
        self.legs = [("lift", lift)] + ([("home", np.asarray(home, np.float64))] if home is not None else [])
        self.done = False
        self.rec: Dict[str, Any] = {"arm": arm, "kind": kind, "start_step": obs.step, "legs": []}
        arbiter.acquire(f"park:{arm}", [arm])
        self._next(obs)

    def _next(self, obs: Observation) -> None:
        while self.legs:
            self.leg, self.goal = self.legs.pop(0)
            path, info = self.planner.plan(obs, self.arm, self.goal)
            if path is not None:
                self.path, self.leg_steps = list(path), 0
                return
            self.rec["legs"].append({"leg": self.leg, "arrived": False, "plan": info, "step": obs.step})
        self._close(obs)

    def _close(self, obs: Observation) -> None:
        self.done = True
        self.arbiter.release(f"park:{self.arm}", [self.arm])
        self.rec["end_step"] = obs.step

    def commands(self, obs: Observation) -> Dict[str, tuple]:
        return {self.arm: (self.path.pop(0) if self.path else self.goal, self.grip)}

    def after_step(self, obs: Observation) -> None:
        if _executing(obs, [self.arm]):                                 # the backend is still running the leg's path
            return
        self.leg_steps += 1
        T = _T(obs, self.arm)
        arrived = (not self.path and np.linalg.norm(T[:3, 3] - self.goal[:3, 3]) < self.cfg.pos_tol
                   and float(geodesic_angle(T[:3, :3], self.goal[:3, :3])) < self.cfg.rot_tol)
        if arrived or self.leg_steps >= self.cfg.park_max_steps:
            self.rec["legs"].append({"leg": self.leg, "arrived": bool(arrived), "steps": self.leg_steps,
                                     "step": obs.step})
            self._next(obs)


class Scheduler:
    """Runs one episode of a TaskGraph. ``policy`` is shared by all skills (frozen weights; ``reset(arm)`` at every
    handoff must clear only that arm's history). ``make_monitor()`` gives every skill its own monitor, since two
    skills may run at the same time."""

    def __init__(self, graph: TaskGraph, entry: EntryPredictor, planner: ArmPlanner, policy: ArmPolicy,
                 make_monitor: Callable[[], SkillMonitor], cfg: ExecConfig):
        missing = [a for a in graph.arms if a not in ARMS]
        if missing:
            raise ValueError(f"graph arms {missing} are not backend arms {ARMS}")
        self.graph, self.entry, self.planner, self.policy, self.cfg = graph, entry, planner, policy, cfg
        self.make_monitor = make_monitor

    @staticmethod
    def _things(n: Dict[str, Any]) -> set:
        """Objects and target a skill handles; the work surface itself is shared by everything and does not count."""
        return {plan_object_key(x) for x in (n["object"], n.get("target")) if x} - SURFACES

    def retracting(self, node: Dict[str, Any], done: Dict[str, bool], active: List[Dict[str, Any]],
                   parks: Dict[str, "ParkRun"]) -> List[str]:
        """Other arms running (``active`` nodes) or still due to run (earlier in the plan, unfinished) a skill that
        shares an object or target with ``node``, or parking after their last finished skill shared one."""
        mine, out = self._things(node), []
        earlier = [m for m in self.graph.nodes if m["order"] < node["order"] and m["id"] not in done]
        for m in active + earlier:
            out += [b for b in m["arms"] if b not in node["arms"] and b not in out and self._things(m) & mine]
        for b in parks:
            last = [x for x in self.graph.arm_sequence(b) if x in done]
            if b not in node["arms"] and b not in out and last and self._things(self.graph.by_id[last[-1]]) & mine:
                out.append(b)
        return out

    def ready(self, done: Dict[str, bool], running: Dict[str, SkillRun], busy: Dict[str, Optional[str]],
              parks: Optional[Dict[str, "ParkRun"]] = None, waits: Optional[Dict[str, Any]] = None,
              step: int = 0) -> List[str]:
        out = []
        active = [r.node for r in running.values()]
        for n in self.graph.nodes:
            nid = n["id"]
            if nid in done or nid in running:
                continue
            nxt = all(next((x for x in self.graph.arm_sequence(a) if x not in done), None) == nid for a in n["arms"])
            deps = all((d in done) if self.cfg.continue_on_failure else done.get(d) for d in n["depends_on"])
            if nxt and all(busy[a] is None and a not in (parks or {}) for a in n["arms"]) and deps:
                wait = self.retracting(n, done, active, parks or {}) if self.cfg.wait_for_retract_same_object else []
                if wait:
                    if waits is not None:
                        waits.setdefault(nid, {"node": nid, "for_arms": wait, "from_step": step})
                    continue
                if waits is not None and nid in waits:
                    waits[nid]["to_step"] = step
                out.append(nid)
                active.append(n)
                for a in n["arms"]:
                    busy[a] = nid
        return out

    def run(self, backend, obs: Observation) -> Dict[str, Any]:
        t_wall = time.perf_counter()
        arbiter = CommandArbiter()
        hold = {a: (_T(obs, a).copy(), 1.0 if (obs.arms[a].gripper_width or 0.0) > 0.04 else 0.0) for a in ARMS}
        home = {a: _T(obs, a).copy() for a in ARMS}
        done: Dict[str, bool] = {}
        running: Dict[str, SkillRun] = {}
        parks: Dict[str, ParkRun] = {}
        busy: Dict[str, Optional[str]] = {a: None for a in ARMS}
        records: List[Dict[str, Any]] = []
        park_records: List[Dict[str, Any]] = []
        self.runs: List[SkillRun] = []
        steps, reason, info = 0, None, {}
        waits: Dict[str, Any] = {}

        def retire(nid):
            run = running.pop(nid)
            why = self._retire(run, done, busy, records, hold, obs, self.cfg.continue_on_failure)
            if why is not None:
                return why
            last = len(done) == len(self.graph.nodes)
            for a in run.arms:
                finished = all(x in done for x in self.graph.arm_sequence(a))
                if self.cfg.park_finished_arms and finished and (not last or self.cfg.retreat_at_end):
                    p = ParkRun(a, home[a], hold[a][1], self.planner, self.cfg, arbiter, obs)
                elif self.cfg.lift_after_grasp_m > 0 and run.node["kind"] == "grasp" and not finished:
                    p = ParkRun(a, None, hold[a][1], self.planner, self.cfg, arbiter, obs,
                                lift_m=self.cfg.lift_after_grasp_m, kind="lift_after_grasp")
                else:
                    continue
                park_records.append(p.rec)
                if not p.done:                                   # every leg may fail to plan at once
                    parks[a] = p
            return None

        while reason is None:
            for nid in self.ready(done, running, busy, parks, waits, steps):
                run = SkillRun(self.graph.by_id[nid], self.entry, self.planner, self.policy, self.make_monitor(),
                               self.cfg, arbiter)
                running[nid] = run
                self.runs.append(run)
                run.begin(obs, {a: hold[a][1] for a in ARMS})
            for nid in [k for k, r in running.items() if r.stage == "done"]:   # failed before moving
                reason = retire(nid) or reason
            if reason or (len(done) == len(self.graph.nodes) and not parks):
                break
            if not running and not parks and not self.ready(done, running, dict(busy)):
                reason = "plan:blocked"                                 # nothing can start (a dependency failed)
                break
            if steps >= self.cfg.max_total_steps:
                reason = "episode:timeout"
                break
            cmd = dict(hold)
            for p in parks.values():
                cmd.update(p.commands(obs))
            for r in running.values():
                cmd.update(r.commands(obs))
            for a in ARMS:
                hold[a] = (cmd[a][0], cmd[a][1])
            res = backend.step(BimanualTcpCommand({a: cmd[a][0] for a in ARMS},
                                                  {a: float(np.clip(cmd[a][1], 0, 1)) for a in ARMS}), obs)
            obs, info, steps = res.obs, res.info, steps + 1
            for r in list(running.values()):
                r.after_step(obs)
            for a, p in list(parks.items()):
                p.after_step(obs)
                if p.done:
                    del parks[a]
                    hold[a] = (_T(obs, a).copy(), hold[a][1])
            for nid in [k for k, r in running.items() if r.stage == "done"]:
                reason = retire(nid) or reason
            if reason is None and (res.terminated or res.truncated) and len(done) < len(self.graph.nodes):
                reason = "env_terminated" if res.terminated else "env_truncated"
        for r in running.values():                                     # interrupted skills stay in the record
            r.rec.update({"success": False, "terminated_by": f"interrupted:{reason}", "end_step": obs.step})
            records.append(r.rec)
        for p in parks.values():
            p.rec.update({"interrupted": True, "end_step": obs.step})
        monitor_log = [q for r in self.runs for q in r.monitor.log()]
        key = self.cfg.success_key
        task_success = bool(info.get(key, obs.oracle.get(key, False)))
        all_ok = len(done) == len(self.graph.nodes) and all(done.values())
        if all_ok and any(r.get("success") is None for r in records):
            all_ok = None                                               # open loop: finished, not judged
        return {"format": RUNTIME_VERSION, "instruction": self.graph.instruction,
                "all_skills_succeeded": all_ok,
                "terminated_by": reason or ("all_skills_succeeded" if all_ok else "plan_finished"),
                "steps": steps, "sim_time_s": round(obs.time, 4), "retract_waits": list(waits.values()),
                "wall_time_s": round(time.perf_counter() - t_wall, 3),
                "task_success_predicate": {"key": key, "value": task_success, "use": "labelling only"},
                "skills": records, "not_started": [n["id"] for n in self.graph.nodes
                                                   if n["id"] not in done and n["id"] not in running
                                                   and n["id"] not in [r["id"] for r in records]],
                "parks": park_records, "monitor_log": monitor_log, "arbiter_log": arbiter.log,
                "components": describe_components(entry=self.entry, planner=self.planner, policy=self.policy,
                                                  monitor=self.make_monitor()), "exec_config": self.cfg.__dict__}

    @staticmethod
    def _retire(run: SkillRun, done, busy, records, hold, obs, continue_on_failure=False) -> Optional[str]:
        records.append(run.rec)
        for a in run.arms:
            busy[a] = None
            hold[a] = (_T(obs, a).copy(), hold[a][1])          # hold the measured pose, keep the gripper command
        if run.result or continue_on_failure:
            done[run.node["id"]] = bool(run.result)
            return None
        return f"skill_failed:{run.node['id']}:{run.reason}"

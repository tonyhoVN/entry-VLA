"""Deployment runtime: execute a TaskGraph on a SimBackend, both arms in one control loop.

Each control step the scheduler
  1. starts every node that is next in the sequence of each of its arms, whose arms are free and whose dependencies
     have succeeded (so independent skills of the two arms run in parallel, and skills of one arm run in order);
  2. asks every running skill for its arms' commands; free arms hold their last command;
  3. steps the backend once with the merged two-arm command and passes the observation to every running skill.

A skill (SkillRun) goes through
  entry    the entry predictor proposes the VLA entry pose(s) for the skill's arm(s);
  transit  the motion planner's waypoints drive the arm(s) to the entry (gripper as entry_gripper);
  settle   hold the entry until arrived and stopped, then flush (command the measured pose); a two-arm skill waits
           here until both arms have settled, then both hand over in the same step;
  vla      the frozen VLA runs receding-horizon on the skill's vla_instruction; the termination monitor decides
           success / failure; the VLA time budget comes from the library (node['library']['vla_timeout_s']);
  done     success, or failure with a reason (entry / planning / not arrived / monitor failure / timeout).
A failed skill stops the episode (re-execution is not implemented yet). Success of the whole task is measured
separately from the simulator predicate (``success_key``) for labelling only; the monitor never reads it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ..geometry.rotations import geodesic_angle
from ..policies.base import CommandArbiter
from ..sim.contracts import ARMS, BimanualTcpCommand, Observation
from .components import ArmPlanner, ArmPolicy, EntryPredictor, describe_components
from .monitor import SkillMonitor
from .task_graph import TaskGraph

RUNTIME_VERSION = "deploy_runtime_v1"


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
        self.rec: Dict[str, Any] = {"id": node["id"], "skill": node["skill"], "object": node["object"],
                                    "arms": self.arms, "vla_instruction": node["vla_instruction"],
                                    "vla_timeout_s": self.vla_timeout_s, "stages": []}

    # -------------------------------------------------------------- stage bookkeeping
    def _enter(self, stage: str, obs: Observation) -> None:
        self.stage = stage
        self.rec["stages"].append({"stage": stage, "step": obs.step, "t_s": round(obs.time, 4)})

    def _finish(self, ok: bool, reason: str, obs: Observation) -> None:
        for who in (f"planner:{self.node['id']}", f"vla:{self.node['id']}"):
            self.arbiter.release(who, self.arms)
        self.result, self.reason = ok, reason
        self._enter("done", obs)
        self.rec.update({"success": ok, "terminated_by": reason, "end_step": obs.step, "end_t_s": round(obs.time, 4)})

    # -------------------------------------------------------------- lifecycle
    def begin(self, obs: Observation, gripper_now: Dict[str, float]) -> None:
        self.rec.update({"start_step": obs.step, "start_t_s": round(obs.time, 4)})
        self._enter("entry", obs)
        t0 = time.perf_counter()
        try:
            prop = self.entry.predict(obs, self.node, gripper_now)
        except Exception as e:                                          # recorded as a skill failure, not swallowed
            self.rec["entry"] = {"error": repr(e)}
            return self._finish(False, "entry:error", obs)
        self.goal, self.grip = prop.T_WE, prop.gripper
        self.rec["entry"] = {"source": prop.source, "T_WE": {a: prop.T_WE[a].tolist() for a in self.arms},
                             "gripper": prop.gripper, "info": prop.info, "wall_s": round(time.perf_counter() - t0, 4)}
        self.paths, plans = {}, {}
        for a in self.arms:
            path, info = self.planner.plan(obs, a, self.goal[a])
            plans[a] = info
            if path is None:
                self.rec["plan"] = plans
                return self._finish(False, f"planning:{a}:{info.get('reason')}", obs)
            self.paths[a] = list(path)
        self.rec["plan"] = plans
        self.arbiter.acquire(f"planner:{self.node['id']}", self.arms)
        self.settled = {a: 0 for a in self.arms}
        self.settle_steps = 0
        self._enter("transit", obs)

    def commands(self, obs: Observation) -> Dict[str, tuple]:
        if self.stage == "transit":
            out = {a: (self.paths[a].pop(0) if self.paths[a] else self.goal[a], self.grip[a]) for a in self.arms}
            if not any(self.paths.values()):
                self._enter("settle", obs)
            return out
        if self.stage == "settle":
            return {a: (self.goal[a], self.grip[a]) for a in self.arms}
        if self.stage == "flush":
            return {a: (_T(obs, a).copy(), self.grip[a]) for a in self.arms}
        if self.stage == "vla":
            if not all(self.queue[a] for a in self.arms):
                q0 = time.perf_counter()
                for a in self.arms:
                    T, g = self.policy.act(obs, a, self.node["vla_instruction"], self.entry_T[a])
                    n = min(self.cfg.n_action_steps, len(T))
                    self.queue[a] = [(T[k], float(g[k])) for k in range(n)]
                self.queries += 1
                self.query_latency.append(time.perf_counter() - q0)
            return {a: self.queue[a].pop(0) for a in self.arms}
        raise RuntimeError(f"{self.node['id']}: no commands in stage {self.stage!r}")

    def after_step(self, obs: Observation) -> None:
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
                self.rec["arrival"] = self._arrival(obs)
                self._finish(False, "transit:not_arrived", obs)
        elif self.stage == "flush":
            self.rec["arrival"] = self._arrival(obs)
            self.arbiter.release(f"planner:{self.node['id']}", self.arms)
            self.arbiter.acquire(f"vla:{self.node['id']}", self.arms)
            self.entry_T = {a: _T(obs, a).copy() for a in self.arms}       # measured handoff pose
            for a in self.arms:
                self.policy.reset(a)                                         # history reset at the handoff
            self.queue = {a: [] for a in self.arms}
            self.queries, self.query_latency = 0, []
            self.monitor.start(self.node, obs)
            self.vla_t0 = obs.time
            self._enter("vla", obs)
        elif self.stage == "vla":
            d = self.monitor.update(obs)
            if d.status in ("success", "failure"):
                self._close_vla(obs)
                self._finish(d.status == "success", f"monitor:{d.status}", obs)
            elif obs.time - self.vla_t0 >= self.vla_timeout_s:
                self._close_vla(obs)
                self._finish(False, "vla:timeout", obs)

    def _close_vla(self, obs: Observation) -> None:
        self.rec["vla"] = {"sim_time_s": round(obs.time - self.vla_t0, 4), "queries": self.queries,
                           "mean_query_latency_s": float(np.mean(self.query_latency)) if self.query_latency else 0.0}
        self.rec["monitor_queries"] = len(self.monitor.log())

    def _arrival(self, obs: Observation) -> Dict[str, Any]:
        return {a: {"pos_err_m": float(np.linalg.norm(_T(obs, a)[:3, 3] - self.goal[a][:3, 3])),
                    "rot_err_rad": float(geodesic_angle(_T(obs, a)[:3, :3], self.goal[a][:3, :3]))} for a in self.arms}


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

    def ready(self, done: Dict[str, bool], running: Dict[str, SkillRun], busy: Dict[str, Optional[str]]) -> List[str]:
        out = []
        for n in self.graph.nodes:
            nid = n["id"]
            if nid in done or nid in running:
                continue
            nxt = all(next((x for x in self.graph.arm_sequence(a) if x not in done), None) == nid for a in n["arms"])
            if nxt and all(busy[a] is None for a in n["arms"]) and all(done.get(d) for d in n["depends_on"]):
                out.append(nid)
                for a in n["arms"]:
                    busy[a] = nid
        return out

    def run(self, backend, obs: Observation) -> Dict[str, Any]:
        t_wall = time.perf_counter()
        arbiter = CommandArbiter()
        hold = {a: (_T(obs, a).copy(), 1.0 if (obs.arms[a].gripper_width or 0.0) > 0.04 else 0.0) for a in ARMS}
        done: Dict[str, bool] = {}
        running: Dict[str, SkillRun] = {}
        busy: Dict[str, Optional[str]] = {a: None for a in ARMS}
        records: List[Dict[str, Any]] = []
        self.runs: List[SkillRun] = []
        steps, reason, info = 0, None, {}
        while reason is None:
            for nid in self.ready(done, running, busy):
                run = SkillRun(self.graph.by_id[nid], self.entry, self.planner, self.policy, self.make_monitor(),
                               self.cfg, arbiter)
                running[nid] = run
                self.runs.append(run)
                run.begin(obs, {a: hold[a][1] for a in ARMS})
            for nid in [k for k, r in running.items() if r.stage == "done"]:   # failed before moving
                reason = self._retire(running.pop(nid), done, busy, records, hold, obs) or reason
            if reason or len(done) == len(self.graph.nodes):
                break
            if steps >= self.cfg.max_total_steps:
                reason = "episode:timeout"
                break
            cmd = dict(hold)
            for r in running.values():
                cmd.update(r.commands(obs))
            for a in ARMS:
                hold[a] = (cmd[a][0], cmd[a][1])
            res = backend.step(BimanualTcpCommand({a: cmd[a][0] for a in ARMS},
                                                  {a: float(np.clip(cmd[a][1], 0, 1)) for a in ARMS}), obs)
            obs, info, steps = res.obs, res.info, steps + 1
            for r in list(running.values()):
                r.after_step(obs)
            for nid in [k for k, r in running.items() if r.stage == "done"]:
                reason = self._retire(running.pop(nid), done, busy, records, hold, obs) or reason
            if reason is None and (res.terminated or res.truncated) and len(done) < len(self.graph.nodes):
                reason = "env_terminated" if res.terminated else "env_truncated"
        for r in running.values():                                     # interrupted skills stay in the record
            r.rec.update({"success": False, "terminated_by": f"interrupted:{reason}", "end_step": obs.step})
            records.append(r.rec)
        monitor_log = [q for r in self.runs for q in r.monitor.log()]
        key = self.cfg.success_key
        task_success = bool(info.get(key, obs.oracle.get(key, False)))
        return {"format": RUNTIME_VERSION, "instruction": self.graph.instruction,
                "all_skills_succeeded": len(done) == len(self.graph.nodes) and all(done.values()),
                "terminated_by": reason or "all_skills_succeeded", "steps": steps, "sim_time_s": round(obs.time, 4),
                "wall_time_s": round(time.perf_counter() - t_wall, 3),
                "task_success_predicate": {"key": key, "value": task_success, "use": "labelling only"},
                "skills": records, "not_started": [n["id"] for n in self.graph.nodes
                                                   if n["id"] not in done and n["id"] not in running
                                                   and n["id"] not in [r["id"] for r in records]],
                "monitor_log": monitor_log, "arbiter_log": arbiter.log,
                "components": describe_components(entry=self.entry, planner=self.planner, policy=self.policy,
                                                  monitor=self.make_monitor()), "exec_config": self.cfg.__dict__}

    @staticmethod
    def _retire(run: SkillRun, done, busy, records, hold, obs) -> Optional[str]:
        records.append(run.rec)
        for a in run.arms:
            busy[a] = None
            hold[a] = (_T(obs, a).copy(), hold[a][1])          # hold the measured pose, keep the gripper command
        if run.result:
            done[run.node["id"]] = True
            return None
        return f"skill_failed:{run.node['id']}:{run.reason}"

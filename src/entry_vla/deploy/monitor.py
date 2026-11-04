"""Skill termination monitors for deployment.

VideoMonitor is the video-reasoning agent: while a skill's VLA phase runs, it keeps the latest camera frames (the ego /
exo views and the wrist camera of each arm in the skill) and every ``period_s`` asks a vision-language model whether
the skill's success or failure condition (from the task graph) is visible. A status counts only after ``confirm``
consecutive answers agree, so one optimistic answer does not end a skill. Invalid answers count as in_progress.
In simulation the query blocks the control loop (simulated time does not advance); its wall latency is recorded.

OracleMonitor reads a privileged simulator predicate. It is for labelled diagnostics and tests only and is never
reported as a monitor result.
"""

from __future__ import annotations

import abc
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from ..perception.video_segment import extract_json
from ..sim.contracts import Observation

STATUSES = ("in_progress", "success", "failure")

MONITOR_PROMPT = """You watch a robot with two arms execute ONE skill and decide whether that skill has finished.
{context}
Skill ({arms}): {instruction}
SUCCESS when: {success}
FAILURE when: {failure}
The images above are the latest camera frames, oldest first, each labelled with its time and camera.
Judge only the end state visible in the most recent frames: answer "success" only when the success condition already
holds there, not when it is about to happen; "failure" only when the failure condition holds; otherwise "in_progress".
Return one JSON object and nothing else:
{{"status": "in_progress" | "success" | "failure", "evidence": "<what you see in the latest frames that decides it>"}}"""


@dataclass
class MonitorDecision:
    status: str                      # in_progress | success | failure (debounced)
    raw_status: str = "in_progress"  # this query's answer (or "none" when no query ran)
    queried: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


class SkillMonitor(abc.ABC):
    name = "abstract"
    is_oracle = False

    @abc.abstractmethod
    def start(self, node: Dict[str, Any], obs: Observation) -> None: ...

    @abc.abstractmethod
    def update(self, obs: Observation) -> MonitorDecision: ...

    def log(self) -> List[Dict[str, Any]]:
        return []

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "oracle": self.is_oracle}


class VideoMonitor(SkillMonitor):
    """``views``: {"ego": [camera names], "wrist": {arm: camera name}}. Frames are buffered at
    ``window_s / frames_per_view`` spacing; each query sends the last ``frames_per_view`` frames of every view."""

    name = "video_monitor"

    def __init__(self, backend, views: Dict[str, Any], period_s: float = 1.0, window_s: float = 2.0,
                 frames_per_view: int = 4, max_side: Optional[int] = 640, confirm_success: int = 2,
                 confirm_failure: int = 2, context: str = "", retries: int = 1):
        self.backend, self.views = backend, views
        self.period_s, self.window_s, self.k = float(period_s), float(window_s), int(frames_per_view)
        self.max_side, self.context, self.retries = max_side, context, int(retries)
        self.confirm = {"success": int(confirm_success), "failure": int(confirm_failure)}
        self._log: List[Dict[str, Any]] = []

    def start(self, node: Dict[str, Any], obs: Observation) -> None:
        self.node = node
        wrist = self.views.get("wrist") or {}
        if wrist and any(a not in wrist for a in node["arms"]):
            raise KeyError(f"monitor views name no wrist camera for arm(s) {[a for a in node['arms'] if a not in wrist]}")
        cams = list(self.views.get("ego", [])) + [wrist[a] for a in node["arms"] if wrist]
        missing = [c for c in cams if c not in obs.cameras or obs.cameras[c].rgb is None]
        if missing:
            raise KeyError(f"monitor cameras without RGB in the observation: {missing} (have {sorted(obs.cameras)})")
        self.cams = cams
        self.buf: Dict[str, Deque[Tuple[float, np.ndarray]]] = {c: deque(maxlen=self.k) for c in cams}
        self.t0, self.last_query, self.last_frame = obs.time, obs.time, -np.inf
        self.streak = ("in_progress", 0)
        self._push(obs)

    def _push(self, obs: Observation) -> None:
        if obs.time - self.last_frame < self.window_s / max(self.k, 1) - 1e-9:
            return
        for c in self.cams:
            self.buf[c].append((obs.time, _resize(obs.cameras[c].rgb, self.max_side)))
        self.last_frame = obs.time

    def prompt(self) -> str:
        n = self.node
        arms = " and ".join(f"{a} arm" + (f" ({n['roles'][a]})" if n.get("roles") else "") for a in n["arms"])
        return MONITOR_PROMPT.format(context=self.context, arms=arms, instruction=n["vla_instruction"],
                                     success=n["success_condition"], failure=n["failure_condition"])

    def update(self, obs: Observation) -> MonitorDecision:
        self._push(obs)
        if obs.time - self.last_query < self.period_s - 1e-9:
            return MonitorDecision(self.streak[0] if self.streak[1] >= self.confirm.get(self.streak[0], 1)
                                   else "in_progress", "none")
        self.last_query = obs.time
        parts = []
        for c in self.cams:
            for t, img in self.buf[c]:
                parts += [("text", f"t={t - self.t0:.2f}s camera={c}"), ("image", img)]
        parts.append(("text", self.prompt()))
        turns = [{"role": "user", "parts": parts}]
        js, attempts = None, []
        for _ in range(1 + self.retries):
            t0 = time.time()
            raw, meta = self.backend.generate(turns)
            attempts.append({"raw_text": raw, "latency_s": round(time.time() - t0, 3), **meta})
            js = extract_json(raw)
            if isinstance(js, dict):
                break
            turns = turns + [{"role": "assistant", "parts": [("text", raw)]},
                             {"role": "user", "parts": [("text", "Return only the JSON object described above.")]}]
        st = str((js or {}).get("status", "")).strip().lower().replace(" ", "_")
        st = st if st in STATUSES else "in_progress"
        self.streak = (st, self.streak[1] + 1 if st == self.streak[0] else 1)
        decided = st if st != "in_progress" and self.streak[1] >= self.confirm[st] else "in_progress"
        rec = {"node": self.node["id"], "sim_t_s": round(obs.time, 4), "skill_t_s": round(obs.time - self.t0, 4),
               "answer": js, "status": st, "decided": decided, "frames": {c: len(self.buf[c]) for c in self.cams},
               "attempts": attempts}
        self._log.append(rec)
        return MonitorDecision(decided, st, True, {"evidence": (js or {}).get("evidence"),
                                                   "latency_s": sum(a["latency_s"] for a in attempts)})

    def log(self) -> List[Dict[str, Any]]:
        return self._log

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "oracle": False, "backend": self.backend.describe(), "views": self.views,
                "period_s": self.period_s, "window_s": self.window_s, "frames_per_view": self.k,
                "confirm": self.confirm, "prompt_template": MONITOR_PROMPT}


class OracleMonitor(SkillMonitor):
    """LABELLED ORACLE: success when ``obs.oracle[key]`` is truthy. Diagnostics and pipeline tests only."""

    name = "oracle_monitor"
    is_oracle = True

    def __init__(self, key: str = "success"):
        self.key = key

    def start(self, node: Dict[str, Any], obs: Observation) -> None:
        self.node = node

    def update(self, obs: Observation) -> MonitorDecision:
        ok = bool(obs.oracle.get(self.key, False))
        return MonitorDecision("success" if ok else "in_progress", "success" if ok else "in_progress", True)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "oracle": True, "key": self.key}


class NoMonitor(SkillMonitor):
    """No termination judgement: for open-loop runs (ExecConfig.vla_open_loop_steps), where a fixed step count ends
    every VLA phase. Never decides."""

    name = "none"

    def start(self, node: Dict[str, Any], obs: Observation) -> None:
        pass

    def update(self, obs: Observation) -> MonitorDecision:
        return MonitorDecision("in_progress", "none", False)


class GripperEventMonitor(SkillMonitor):
    """Proprioceptive termination, no vision-language model: reads only the measured finger opening
    (``obs.arms[arm].gripper_width``, m) of the skill's arm(s). Not privileged (no simulator state).

    grasp-kind skill: the gripper has closed (opening fell by more than ``close_delta_m`` since the handoff) and stayed
      still (|change| < ``still_m`` per step) for ``still_steps`` steps -> success if the opening is above
      ``empty_m`` (something is between the fingers), failure ("closed on nothing") otherwise.
    place-kind skill: the gripper has opened (opening rose by more than ``open_delta_m``) and stayed still -> success.
    Other kinds never decide (the runtime's VLA time budget ends them). ``post_event_steps`` extra control steps run
    after the event before the decision is returned, so the policy can finish its motion (0 = stop at once).
    Two-arm skills decide when every arm has its event. The decision is debounced by construction (still_steps)."""

    name = "gripper_event"

    def __init__(self, close_delta_m: float = 0.01, open_delta_m: float = 0.01, still_m: float = 5e-4,
                 still_steps: int = 5, empty_m: float = 0.004, post_event_steps: int = 0):
        self.close_delta, self.open_delta, self.still = float(close_delta_m), float(open_delta_m), float(still_m)
        self.still_steps, self.empty, self.post = int(still_steps), float(empty_m), int(post_event_steps)
        self._log: List[Dict[str, Any]] = []

    def start(self, node: Dict[str, Any], obs: Observation) -> None:
        self.node, self.arms, self.kind = node, list(node["arms"]), node.get("kind")
        w = {a: obs.arms[a].gripper_width for a in self.arms}
        if any(v is None for v in w.values()):
            raise ValueError(f"gripper_event monitor needs the measured gripper width of {self.arms}")
        self.w0, self.prev = dict(w), dict(w)
        self.still_n = {a: 0 for a in self.arms}
        self.event: Dict[str, Optional[int]] = {a: None for a in self.arms}
        self.decided: Optional[Tuple[str, int, Dict[str, Any]]] = None

    def update(self, obs: Observation) -> MonitorDecision:
        if self.kind not in ("grasp", "place"):
            return MonitorDecision("in_progress", "none", False)
        info = {}
        for a in self.arms:
            w = float(obs.arms[a].gripper_width)
            self.still_n[a] = self.still_n[a] + 1 if abs(w - self.prev[a]) < self.still else 0
            self.prev[a] = w
            moved = (self.w0[a] - w > self.close_delta) if self.kind == "grasp" else (w - self.w0[a] > self.open_delta)
            if self.event[a] is None and moved and self.still_n[a] >= self.still_steps:
                self.event[a] = obs.step
            info[a] = {"width_m": round(w, 5), "width_at_handoff_m": round(self.w0[a], 5), "event_step": self.event[a]}
        if self.decided is None and all(v is not None for v in self.event.values()):
            empty = [a for a in self.arms if self.kind == "grasp" and self.prev[a] <= self.empty]
            status = "failure" if empty else "success"
            info["reason"] = f"closed on nothing ({empty})" if empty else f"{self.kind} event on {self.arms}"
            self.decided = (status, obs.step, info)
            self._log.append({"node": self.node["id"], "step": obs.step, "status": status, "info": info})
        if self.decided is not None and obs.step - self.decided[1] >= self.post:
            return MonitorDecision(self.decided[0], self.decided[0], True, self.decided[2])
        return MonitorDecision("in_progress", "in_progress", False, info)

    def log(self) -> List[Dict[str, Any]]:
        return list(self._log)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "oracle": False, "vlm": False, "input": "measured finger opening only",
                "close_delta_m": self.close_delta, "open_delta_m": self.open_delta, "still_m": self.still,
                "still_steps": self.still_steps, "empty_m": self.empty, "post_event_steps": self.post}


def _resize(img: np.ndarray, max_side: Optional[int]) -> np.ndarray:
    if max_side is None or max(img.shape[:2]) <= max_side:
        return np.ascontiguousarray(img)
    import cv2
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)

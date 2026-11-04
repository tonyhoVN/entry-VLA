"""LABELLED ORACLE entry poses taken from a demonstration of the same scene (stand-in until the entry model is trained).

For a RoboTwin demo episode, the skill library (data curation, ``skill_library.json``) gives each skill's arm and
phases, and the replayed simulator states (``states.npz``, scripts/robotwin/replay_object_states.py) give the TCP and
the gripper command at every frame. A skill's dataset entry is the measured TCP at one demo frame, chosen by one of two
rules:

- ``pre_contact_stop`` (deployment default): where the demo arm stops before it picks up or places the object. The
  scripted demos move to a pose above the object, stop, approach, stop again and then close (pick) or open (place)
  the gripper. Within the skill's last motion-planner phase and its first VLA phase, up to the first change of the
  gripper command, the stops are runs of >= ``min_len`` frames with TCP speed below ``vel_tol`` per frame. The stop
  that ends right before the gripper change is the contact stop; the entry is the stop before it (its latest
  slowest frame). Skills without such a stop fall back to the first VLA frame, and the record says so.
- ``library_entry``: the frame Stage 2 wrote into the skill's ``entry`` field (the label of the RoboTwin entry-pose
  model and the start of the SmolVLA skill segments; data.robotwin_entry.library_entry_frames, its TCP checked against
  states.npz within 2 mm).
- ``first_vla_frame``: the first frame of the first VLA phase, the pose the pi0.5 skill export uses as its entry
  frame (scripts/pi05/export_pi05_skill_lerobot.py). For a place this frame can be mid-carry (the arm still moving).

Matching a task-graph node to a library skill: per arm, by skill kind (grasp, place, contact, handover, held) and order.
The k-th grasp of the left arm in the graph takes the k-th grasp of the left arm in the demo. Kinds rather than names,
because Stage 0 of curation sometimes names the same physical event differently ("insert" or "place" for the hang);
library skills of a kind the graph does not use for that arm (e.g. a "rotate" the deployment plan leaves out) are
skipped. The demo was recorded in the same scene (same seed), so its entry is privileged information: every proposal is
labelled ``oracle:dataset_entry``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..geometry.rotations import quat_to_matrix
from ..perception.skill_decompose import SKILLS
from ..sim.contracts import Observation
from .components import EntryPredictor
from .task_graph import TaskGraph


def first_vla_frame(skill: Dict[str, Any]) -> Optional[int]:
    frames = [p["start_frame"] for p in skill.get("phases", []) if p.get("executor") == "vla"]
    return int(min(frames)) if frames else None


FRAME_RULES = ("pre_contact_stop", "first_vla_frame", "library_entry")


def pre_contact_stop(pos: np.ndarray, grip: np.ndarray, skill: Dict[str, Any], vel_tol: float = 1.5e-3,
                     min_len: int = 2, contact_gap: int = 3) -> Optional[int]:
    """Demo frame where the arm stops before it picks up or places (module doc), or None. ``pos``: (T, 3) TCP position
    (m), ``grip``: (T,) gripper command of the skill's arm."""
    ph = skill.get("phases", [])
    vi = next((i for i, p in enumerate(ph) if p.get("executor") == "vla"), None)
    if vi is None:
        return None
    v0, v1 = int(ph[vi]["start_frame"]), min(int(ph[vi]["end_frame"]), len(pos) - 1)
    mp = [p for p in ph[:vi] if p.get("executor") == "motion_planner"]
    w0 = int(mp[-1]["start_frame"]) if mp else v0
    g = next((f for f in range(v0 + 1, v1 + 1) if abs(grip[f] - grip[v0]) > 0.05), None)
    if g is None:
        return None
    speed = np.r_[np.inf, np.linalg.norm(np.diff(pos, axis=0), axis=1)]
    runs, f = [], w0 + 1                                    # a stop the window starts in is a hold, not an arrival
    while f < g:
        if speed[f] < vel_tol and speed[f - 1] >= vel_tol:
            e = f
            while e + 1 < g and speed[e + 1] < vel_tol:
                e += 1
            if e - f + 1 >= min_len:
                runs.append((f, e))
            f = e + 1
        else:
            f += 1
    if runs and g - runs[-1][1] <= contact_gap:            # the contact stop right before the gripper change
        runs = runs[:-1]
    if not runs:
        return None
    f, e = runs[-1]
    seg = speed[f:e + 1]
    return int(f + np.flatnonzero(seg <= seg.min() + 1e-12)[-1])


def library_entries(library: Dict[str, Any], tcp_wxyz: Dict[str, np.ndarray],
                    grip: Optional[Dict[str, np.ndarray]] = None,
                    frame_rule: str = "first_vla_frame") -> Dict[str, List[Dict[str, Any]]]:
    """{arm: [{id, skill, kind, label, frame, frame_rule, vla_frame, T_WE, vla_instruction}] in time order} for library
    skills with an arm and a VLA phase. ``tcp_wxyz[arm]``: (T, 7) TCP per frame, xyz + quaternion wxyz, world;
    ``grip[arm]``: (T,) gripper command (needed by ``pre_contact_stop``)."""
    if frame_rule not in FRAME_RULES:
        raise ValueError(f"frame_rule {frame_rule!r} not in {FRAME_RULES}")
    if frame_rule == "library_entry":
        from ..data.robotwin_entry import library_entry_frames          # lazy: that module imports this one
        ents, bad = library_entry_frames(library, tcp_wxyz)
        if bad:
            raise ValueError(f"library entries disagree with the replayed states: {bad}")
        vf = {s["id"]: first_vla_frame(s) for s in library["skills"]}
        for v in ents.values():
            for e in v:
                e["vla_frame"] = vf.get(e["id"])
        return ents
    out: Dict[str, List[Dict[str, Any]]] = {a: [] for a in tcp_wxyz}
    for s in library["skills"]:
        vf = first_vla_frame(s)
        if vf is None or s.get("arm") not in tcp_wxyz or s.get("skill") not in SKILLS:
            continue
        f, rule = vf, "first_vla_frame"
        if frame_rule == "pre_contact_stop":
            if grip is None or s["arm"] not in grip:
                raise ValueError("frame_rule pre_contact_stop needs the gripper command per frame (gripper_cmd/<arm>)")
            stop = pre_contact_stop(np.asarray(tcp_wxyz[s["arm"]])[:, :3], np.asarray(grip[s["arm"]]), s)
            f, rule = (stop, "pre_contact_stop") if stop is not None else (vf, "first_vla_frame:fallback")
        x = np.asarray(tcp_wxyz[s["arm"]][f], np.float64)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_to_matrix(x[3:7], "wxyz"), x[:3]
        out[s["arm"]].append({"id": s["id"], "skill": s["skill"], "kind": SKILLS[s["skill"]]["kind"],
                              "label": s.get("label"), "frame": f, "frame_rule": rule, "vla_frame": vf, "T_WE": T,
                              "vla_instruction": s.get("vla_instruction") or ""})
    for v in out.values():
        v.sort(key=lambda e: e["frame"])
    return out


def match_node(graph: TaskGraph, node: Dict[str, Any], arm: str,
               entries: Dict[str, List[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """The library entry of ``arm`` with the node's kind and the same order among that arm's graph nodes of that kind."""
    same = [n["id"] for n in graph.nodes if arm in n["arms"] and n["kind"] == node["kind"]]
    k = same.index(node["id"])
    cands = [e for e in entries.get(arm, []) if e["kind"] == node["kind"]]
    return cands[k] if k < len(cands) else None


class DatasetEntryPredictor(EntryPredictor):
    """LABELLED ORACLE: entry of the matching skill in the demo of this scene (see module doc)."""

    name = "dataset_entry"
    is_oracle = True

    def __init__(self, graph: TaskGraph, library_path: str, states_npz: str, frame_rule: str = "first_vla_frame"):
        self.graph, self.library_path, self.states_npz, self.frame_rule = graph, library_path, states_npz, frame_rule
        with open(library_path) as fh:
            lib = json.load(fh)
        S = np.load(states_npz)
        arms = [a for a in ("left", "right") if f"tcp_pose/{a}" in S]
        self.entries = library_entries(lib, {a: S[f"tcp_pose/{a}"] for a in arms},
                                       {a: S[f"gripper_cmd/{a}"] for a in arms if f"gripper_cmd/{a}" in S}, frame_rule)

    def poses(self, obs: Observation, node: Dict[str, Any]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        T, info = {}, {}
        for a in node["arms"]:
            m = match_node(self.graph, node, a, self.entries)
            if m is None:
                raise ValueError(f"no {node['kind']} skill of the {a} arm in {self.library_path} for {node['id']}")
            T[a] = m["T_WE"]
            info[a] = {k: m[k] for k in ("id", "skill", "kind", "label", "frame", "frame_rule", "vla_frame")}
        return T, {"library_skill": info, "library": self.library_path}

    def instructions(self, node: Dict[str, Any]) -> Dict[str, str]:
        """{arm: VLA instruction of the demo skill that gives this node's entry}: the command the pi0.5 skill export
        trained on for this scene (it names this scene's object appearance, e.g. 'the left dark shoe with grooves')."""
        out = {}
        for a in node["arms"]:
            m = match_node(self.graph, node, a, self.entries)
            if m is None or not m["vla_instruction"]:
                raise ValueError(f"no VLA instruction for {node['id']} ({a}) in {self.library_path}")
            out[a] = m["vla_instruction"]
        return out

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "oracle": True, "library": self.library_path, "states": self.states_npz,
                "frame_rule": self.frame_rule,
                "rule": "per arm, k-th graph node of a kind <- k-th demo skill of that kind; entry = TCP at the frame "
                        "the frame rule picks in that skill (module doc)"}

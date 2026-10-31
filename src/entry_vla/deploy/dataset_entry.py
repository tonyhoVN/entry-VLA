"""LABELLED ORACLE entry poses taken from a demonstration of the same scene (stand-in until the entry model is trained).

For a RoboTwin demo episode, the skill library (data curation, ``skill_library.json``) gives each skill's arm and
phases, and the replayed simulator states (``states.npz``, scripts/robotwin/replay_object_states.py) give the TCP at
every frame. A skill's dataset entry is the measured TCP at the first frame of its first VLA phase: the pose the pi0.5
skill export uses as the entry frame (scripts/pi05/export_pi05_skill_lerobot.py).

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


def library_entries(library: Dict[str, Any], tcp_wxyz: Dict[str, np.ndarray]) -> Dict[str, List[Dict[str, Any]]]:
    """{arm: [{id, skill, kind, label, frame, T_WE, vla_instruction}] in time order} for library skills with an arm and a VLA phase.
    ``tcp_wxyz[arm]``: (T, 7) TCP per frame, xyz + quaternion wxyz, world."""
    out: Dict[str, List[Dict[str, Any]]] = {a: [] for a in tcp_wxyz}
    for s in library["skills"]:
        f = first_vla_frame(s)
        if f is None or s.get("arm") not in tcp_wxyz or s.get("skill") not in SKILLS:
            continue
        x = np.asarray(tcp_wxyz[s["arm"]][f], np.float64)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_to_matrix(x[3:7], "wxyz"), x[:3]
        out[s["arm"]].append({"id": s["id"], "skill": s["skill"], "kind": SKILLS[s["skill"]]["kind"],
                              "label": s.get("label"), "frame": f, "T_WE": T,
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

    def __init__(self, graph: TaskGraph, library_path: str, states_npz: str):
        self.graph, self.library_path, self.states_npz = graph, library_path, states_npz
        with open(library_path) as fh:
            lib = json.load(fh)
        S = np.load(states_npz)
        self.entries = library_entries(lib, {a: S[f"tcp_pose/{a}"] for a in ("left", "right") if f"tcp_pose/{a}" in S})

    def poses(self, obs: Observation, node: Dict[str, Any]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        T, info = {}, {}
        for a in node["arms"]:
            m = match_node(self.graph, node, a, self.entries)
            if m is None:
                raise ValueError(f"no {node['kind']} skill of the {a} arm in {self.library_path} for {node['id']}")
            T[a] = m["T_WE"]
            info[a] = {k: m[k] for k in ("id", "skill", "kind", "label", "frame")}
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
                "rule": "per arm, k-th graph node of a kind <- k-th demo skill of that kind; entry = TCP at its first "
                        "VLA frame"}

"""Deployment Stage 0: user instruction -> skill graph with termination conditions (one finite-state machine per arm).

A language model writes the ordered core skills (the vocabulary of the skill library, skill_decompose.SKILLS), with
cross-skill dependencies and an observable success / failure condition for each skill. Validation reuses the
data-curation plan rules (skill_decompose.validate_plan: vocabulary, missing pick-ups, tool use) and then
  - maps the model's dependency ids onto the validated ids (inserted pick-ups shift them),
  - adds object dependencies (a skill on an object waits for the previous skill on that object, on any arm),
  - allocates a concrete arm to every "any" skill (an object stays with the arm that holds it; handovers swap it),
  - fills missing termination conditions from per-kind templates.
Library-grounded planning (plan_graph with a catalog, library_catalog): the prompt lists the skills the library can
execute (one entry per skill name and object actor) and the model picks every step from that list; the step's skill name
and VLA instruction then come from the chosen entry, not from the model (the model still names objects, arms,
dependencies and termination conditions).
Each arm then executes its skills in plan order; a skill starts when its arm(s) are free and its dependencies have
succeeded. Dependencies only point to earlier skills, so the graph is acyclic and the lowest unfinished skill can
always start (no deadlock).
"""

from __future__ import annotations

import glob
import os
import re
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..perception import skill_decompose as sd
from ..perception.video_segment import CORRECTION_TEMPLATE, extract_json, make_backend

GRAPH_VERSION = "deploy_graph_v1"

GRAPH_PROMPT = """You plan robot tasks for {robot}.
Break the task instruction into the ordered list of CORE SKILLS the robot must execute, say which skills must wait
for others, and say how a camera observer can tell that each skill has finished.

A core skill is one arm doing one skill on one object, including the motion to get there. Skills:
{skills}

Rules:
- A pick-and-place is two skills: pick_up the object, then place / hang / insert / stack it, by the same arm.
- Repeated steps on different objects are separate skills; name each object so it can be told apart (colour, shape, position).
- Opening or closing a door, lid or drawer is one skill (open / close), even if the gripper grasps a handle.
- "arm": "left" or "right" only when the instruction says which arm does the step; "both" when the step needs BOTH arms on the same object at the same time (lifting a pot by its two handles, carrying a large tray); otherwise "any".
- Passing an object from one arm to the other is a "handover" skill with "arm": "both", between the giving arm's pick_up and the receiving arm's place.
- Using a held object as a tool (beat with a hammer, stamp with a seal): "object" is the TOOL in the hand, "target" is what the tool acts on.
- Do not add skills for steps the instruction does not need, and do not add low-level motions (reach, retreat, open the gripper).
- "vla_instruction": a short imperative command for this skill alone, e.g. "pick up the red block".
- "depends_on": ids of EARLIER skills that must have finished before this one may start because the task needs it (the instruction says "then" / "after", a container must be opened before something goes in, a stack needs the block below). Skills on the same object are ordered automatically. Leave it empty when the skill could run at the same time as earlier skills of the other arm.
- "success_condition": one sentence describing the end state that a camera sees when this skill has succeeded (e.g. "the red block is held in the gripper above the table"). Describe the scene, not the motion.
- "failure_condition": one sentence describing what a camera sees when this skill has failed (e.g. "the red block fell or was knocked away").
- Order the skills in the order they must happen. If two arms can work at the same time, list them in the order they start.

TASK INSTRUCTION: "{instruction}"

Return one JSON object and nothing else:
{{"skills": [{{"id": "S1", "skill": "pick_up", "arm": "any", "object": "red block", "target": null, "vla_instruction": "pick up the red block", "depends_on": [], "success_condition": "the red block is held in the gripper above the table", "failure_condition": "the red block fell or was knocked away"}}]}}"""

LIBRARY_GRAPH_PROMPT = """You plan robot tasks for {robot}.
Break the task instruction into the ordered list of skills the robot must execute, choosing every skill from the
SKILL LIBRARY below (the skills the robot has learned), say which skills must wait for others, and say how a camera
observer can tell that each skill has finished.

SKILL LIBRARY (id: skill | object | example command from a demonstration):
{catalog}

Rules:
- Every step is one library skill: "library_skill" is its id (e.g. "L1"). Use only ids from the list; the same id may be used more than once.
- "object" and "target": short names as the TASK INSTRUCTION calls them (e.g. "left shoe", "box"); "target" is null when the skill has none.
- A pick-and-place is two skills: pick up the object, then place it, by the same arm.
- "arm": "left" or "right" only when the instruction says which arm does the step; otherwise "any".
- Do not add steps the instruction does not need.
- "depends_on": ids of EARLIER steps that must have finished before this one may start because the task needs it. Steps on the same object are ordered automatically. Leave it empty when the step could run at the same time as earlier steps of the other arm.
- "success_condition": one sentence describing the end state that a camera sees when this step has succeeded. Describe the scene, not the motion.
- "failure_condition": one sentence describing what a camera sees when this step has failed.
- Order the steps in the order they must happen. If two arms can work at the same time, list them in the order they start.

TASK INSTRUCTION: "{instruction}"

Return one JSON object and nothing else:
{{"skills": [{{"id": "S1", "library_skill": "L1", "arm": "any", "object": "red block", "target": null, "depends_on": [], "success_condition": "the red block is held in the gripper above the table", "failure_condition": "the red block fell or was knocked away"}}]}}"""

PAST = {"push": "pushed", "pull": "pulled", "press": "pressed", "open": "open", "close": "closed",
        "rotate": "rotated", "slide": "slid along the surface", "wipe": "wiped", "flip": "flipped over"}


def default_conditions(node: Dict[str, Any]) -> Tuple[str, str]:
    """Template (success, failure) conditions from the skill kind, used when the model leaves one out."""
    o, t, k, sk = node["object"], node.get("target") or "the target", node["kind"], node["skill"]
    if k == "grasp":
        ok = f"the {o} is held between the gripper fingers and lifted clear of its support"
    elif k == "place":
        ok = f"the {o} rests {'in' if sk == 'insert' else 'on'} {t} and the gripper has let go of it"
    elif k == "handover":
        ok = f"the {o} is held by the receiving gripper and the giving gripper has let go of it"
    elif k == "held":
        ok = f"the {o} in the gripper has been used to {sk} {t}"
    else:
        ok = f"the {o} is visibly {PAST.get(sk, sk)}"
    return ok, f"the {o} was dropped, knocked over or pushed out of reach, or the arm is stuck"


def _parse_raw(obj: Any) -> List[Dict[str, Any]]:
    raw = obj.get("skills") if isinstance(obj, dict) else None
    return raw if isinstance(raw, list) else []


def validate_graph(obj: Any) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """(nodes, errors, warnings). Plan rules from skill_decompose.validate_plan, then dependency ids, object
    dependencies and termination conditions. Arms are allocated separately (allocate_arms)."""
    skills, errs, warns = sd.validate_plan(obj)
    if errs:
        return [], errs, warns
    raw = [r for r in _parse_raw(obj) if isinstance(r, dict)]
    ids, k = {}, 0
    for s in skills:                                # validated skills keep the model's order; inserts are extra
        if s.get("inserted"):
            continue
        r = raw[k]
        k += 1
        s["llm_id"] = str(r.get("id") or "")
        if r.get("library_skill"):
            s["library_skill"] = r["library_skill"]
        s["_raw"] = r
        if s["llm_id"]:
            ids[s["llm_id"]] = s["id"]
    for s in skills:
        r = s.pop("_raw", {})
        s["depends_on"], s["depends_source"] = [], {}
        dep_raw = r.get("depends_on") or []
        for d in dep_raw if isinstance(dep_raw, list) else [dep_raw]:
            m = ids.get(str(d))
            if m is None or int(m[1:]) >= s["order"]:
                warns.append(f"{s['id']}: dependency {d!r} dropped (unknown or not earlier)")
                continue
            s["depends_on"].append(m)
            s["depends_source"][m] = "llm"
        for key, i in (("success_condition", 0), ("failure_condition", 1)):
            v = r.get(key)
            if isinstance(v, str) and v.strip():
                s[key], s[key + "_source"] = v.strip(), "llm"
            else:
                s[key], s[key + "_source"] = default_conditions(s)[i], "template"
                if not s.get("inserted"):
                    warns.append(f"{s['id']}: {key} missing, template used")
    last_on: Dict[str, str] = {}
    for s in skills:                                # object chain: the previous skill on the same object
        prev = last_on.get(s["object"].lower())
        if prev and prev not in s["depends_on"]:
            s["depends_on"].append(prev)
            s["depends_source"][prev] = "object"
        last_on[s["object"].lower()] = s["id"]
    return skills, [], warns


def side_from_name(node: Dict[str, Any]) -> Optional[str]:
    """'left' / 'right' when the object description names exactly one side ('the left shoe'), else None."""
    sides = {"left", "right"} & set(re.findall(r"[a-z]+", node["object"].lower()))
    return sides.pop() if len(sides) == 1 else None


def allocate_arms(nodes: List[Dict[str, Any]], side_of: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
                  arms: Sequence[str] = sd.ARMS, name_side: bool = False) -> List[Dict[str, Any]]:
    """Give every node its physical arm(s) (in place): ``arms`` (list), ``arm_source`` and, for handovers, ``roles``.
    An object held by an arm stays with that arm until it is placed or handed over. A free "any" skill goes to
    ``side_of(node)`` (e.g. the workspace side of the detected object) when it answers, else, with ``name_side``, to the
    side the object description names (side_from_name; a stand-in when no detector gives the side), else to the arm
    with fewer skills so far (ties: right). One-arm robots get every skill on their arm."""
    holder: Dict[str, str] = {}
    load = {a: 0 for a in arms}
    for n in nodes:
        o = n["object"].lower()
        if n["arm"] == "both" or n["kind"] == "handover":
            if len(arms) < 2:
                raise ValueError(f"{n['id']} needs two arms; the robot has {list(arms)}")
            n["arms"], n["arm_source"] = list(arms), "both"
            if n["kind"] == "handover":
                giver = holder.get(o)
                if giver is None:
                    raise ValueError(f"{n['id']} hands over {n['object']!r}, which no arm holds")
                taker = next(a for a in arms if a != giver)
                n["roles"] = {giver: "giver", taker: "taker"}
                holder[o] = taker
            for a in arms:
                load[a] += 1
            continue
        if n["arm"] in arms:
            arm, src = n["arm"], "instruction"
        elif o in holder:
            arm, src = holder[o], "holding"
        else:
            side = side_of(n) if side_of is not None else None
            if side in arms:
                arm, src = side, "object_side"
            elif name_side and side_from_name(n) in arms:
                arm, src = side_from_name(n), "object_name"
            else:
                arm, src = min(reversed(arms), key=lambda a: load[a]), "balance"
        if len(arms) == 1 and arm != arms[0]:
            arm, src = arms[0], "single_arm"
        n["arms"], n["arm_source"] = [arm], src
        load[arm] += 1
        if n["kind"] == "grasp":
            holder[o] = arm
        elif n["kind"] == "place":
            holder.pop(o, None)
    return nodes


class TaskGraph:
    """Validated skill nodes plus the per-arm execution order (finite-state machines)."""

    def __init__(self, instruction: str, nodes: List[Dict[str, Any]], arms: Sequence[str] = sd.ARMS,
                 metadata: Optional[Dict[str, Any]] = None):
        self.instruction, self.nodes, self.arms = instruction, nodes, tuple(arms)
        self.by_id = {n["id"]: n for n in nodes}
        self.metadata = metadata or {}
        for n in nodes:
            if "arms" not in n:
                raise ValueError(f"{n['id']} has no allocated arms (run allocate_arms)")
            for d in n["depends_on"]:
                if d not in self.by_id or self.by_id[d]["order"] >= n["order"]:
                    raise ValueError(f"{n['id']} depends on {d}, which is not an earlier node")

    def arm_sequence(self, arm: str) -> List[str]:
        return [n["id"] for n in self.nodes if arm in n["arms"]]

    def fsm(self) -> Dict[str, List[Dict[str, Any]]]:
        """Per arm: states in order. A state is left on its skill's success; it may start once the previous state is
        done and every node in ``wait_for`` has succeeded. Any failure goes to the shared 'failed' state."""
        out = {}
        for a in self.arms:
            seq, states = self.arm_sequence(a), []
            for i, nid in enumerate(seq):
                n = self.by_id[nid]
                states.append({"state": nid, "skill": n["skill"], "object": n["object"],
                               "after": seq[i - 1] if i else "start",
                               "wait_for": [d for d in n["depends_on"] if a not in self.by_id[d]["arms"]],
                               "sync_with": [x for x in n["arms"] if x != a],
                               "on_success": seq[i + 1] if i + 1 < len(seq) else "done", "on_failure": "failed"})
            out[a] = states
        return out

    def to_mermaid(self) -> str:
        lines = ["flowchart LR"]
        for a in self.arms:
            seq = self.arm_sequence(a)
            lines.append(f"  subgraph {a}[{a} arm]")
            lines.append(f"    {a}_start((start)) --> " + (f"{a}_{seq[0]}" if seq else f"{a}_done((done))"))
            for i, nid in enumerate(seq):
                n = self.by_id[nid]
                nxt = f"{a}_{seq[i + 1]}" if i + 1 < len(seq) else f"{a}_done((done))"
                label = f"{nid} {n['skill']} {n['object']}".replace('"', "'")
                lines.append(f'    {a}_{nid}["{label}"] -->|success| {nxt}')
            lines.append("  end")
        for n in self.nodes:
            for d in n["depends_on"]:
                for a in n["arms"]:
                    for b in self.by_id[d]["arms"]:
                        if a != b:
                            lines.append(f"  {b}_{d} -.->|{_dep_source(n, d)}| {a}_{n['id']}")
            if len(n["arms"]) == 2:
                lines.append(f"  {n['arms'][0]}_{n['id']} <==>|sync| {n['arms'][1]}_{n['id']}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {"format": GRAPH_VERSION, "instruction": self.instruction, "arms": list(self.arms),
                "nodes": self.nodes, "fsm": self.fsm(), "metadata": self.metadata}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TaskGraph":
        if d.get("format") != GRAPH_VERSION:
            raise ValueError(f"not a {GRAPH_VERSION} graph: {d.get('format')!r}")
        return cls(d["instruction"], d["nodes"], d["arms"], d.get("metadata"))


def _dep_source(n: Dict[str, Any], d: str) -> str:
    return n["depends_source"].get(d, "dep")


def plan_graph(instruction: str, backend: Any, retries: int = 1, arms: Sequence[str] = sd.ARMS,
               side_of: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None, name_side: bool = False,
               catalog: Optional[List[Dict[str, Any]]] = None) -> TaskGraph:
    """Ask the language model for the graph, validate it (with format-correction retries) and allocate arms.
    With ``catalog`` (library_catalog) the model picks every step from the library list; the step's skill name and
    VLA instruction then come from the chosen library entry (bind_catalog), not from the model.
    Raises RuntimeError if no attempt validates."""
    be = make_backend(backend) if isinstance(backend, str) else backend
    robot = sd.TWO_ARMS if len(arms) == 2 else sd.ONE_ARM
    if catalog is not None:
        prompt = LIBRARY_GRAPH_PROMPT.format(robot=robot, catalog=catalog_text(catalog),
                                             instruction=instruction.replace('"', "'"))
    else:
        prompt = GRAPH_PROMPT.format(robot=robot, skills=sd._skill_list(), instruction=instruction.replace('"', "'"))
    turns = [{"role": "user", "parts": [("text", prompt)]}]
    attempts = []
    for k in range(1 + retries):
        t0 = time.time()
        text, meta = be.generate(turns)
        js = extract_json(text)
        errs = from_catalog(js, catalog) if js is not None and catalog is not None else []
        nodes, errs, warns = (([], errs, []) if errs else validate_graph(js)) if js is not None \
            else ([], ["no JSON object found"], [])
        if nodes and catalog is not None:
            try:
                warns += bind_catalog(nodes, catalog)
            except ValueError as e:
                nodes, errs = [], [str(e)]
        if nodes:
            try:
                allocate_arms(nodes, side_of, arms, name_side)
            except ValueError as e:
                nodes, errs = [], [str(e)]
        attempts.append({"attempt": k, "latency_s": round(time.time() - t0, 3), "raw_text": text, "errors": errs, **meta})
        if nodes:
            meta = {"stage": "deploy_plan", "version": GRAPH_VERSION, "prompt": prompt, "backend": be.describe(),
                    "warnings": warns, "attempts": attempts}
            if catalog is not None:
                meta["skill_source"], meta["catalog"] = "library", catalog
            return TaskGraph(instruction, nodes, arms, meta)
        turns += [{"role": "assistant", "parts": [("text", text)]},
                  {"role": "user", "parts": [("text", CORRECTION_TEMPLATE.replace("OUTPUT SCHEMA and FIELD VALUES",
                                                                                   "JSON format").format(
                      errors="\n".join(f"- {e}" for e in errs[:20])))]}]
    raise RuntimeError(f"task graph failed after {len(attempts)} attempts: {attempts[-1]['errors'][:3]}")


# ---------------------------------------------------------------------------------------------- library selection

def _tokens(s: str) -> set:
    return set(re.findall(r"[a-z]+", (s or "").lower())) - {"the", "a", "an", "with", "of", "on", "in", "to"}


class SkillLibraryIndex:
    """Skill-library records (skill_library.json from data curation) indexed by skill name. ``select`` names the
    library skills a graph node composes from and sets its VLA time budget from their VLA phase durations."""

    def __init__(self, records: List[Dict[str, Any]]):
        self.records = records
        self.by_skill: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            self.by_skill.setdefault(r["skill"], []).append(r)

    @classmethod
    def from_glob(cls, pattern: str) -> "SkillLibraryIndex":
        import json
        recs = []
        for path in sorted(glob.glob(pattern)):
            lib = json.load(open(path))
            for s in lib.get("skills", []):
                vla = [p for p in s.get("phases") or [] if p.get("executor") == "vla"]
                if not vla or s.get("status") == "no_physical_event":
                    continue
                recs.append({"source": path, "task": path.split(os.sep)[-4] if path.count(os.sep) >= 3 else "",
                             "id": s["id"], "skill": s["skill"], "kind": s.get("kind"), "arm": s.get("arm"),
                             "object": s.get("object") or "", "object_actor": s.get("object_actor") or "",
                             "target": s.get("target"), "vla_instruction": s.get("vla_instruction") or "",
                             "label": s.get("label"),
                             "vla_duration_s": sum(p["end_time_s"] - p["start_time_s"] for p in vla)})
        return cls(recs)

    def select(self, node: Dict[str, Any], timeout_factor: float = 2.0, min_s: float = 5.0,
               max_s: float = 60.0) -> Dict[str, Any]:
        same = self.by_skill.get(node["skill"], [])
        tok = _tokens(node["object"])
        obj = [r for r in same if tok & (_tokens(r["object"]) | _tokens(r["object_actor"]))]
        use = obj or same
        dur = np.array([r["vla_duration_s"] for r in use], float)
        out = {"n_same_skill": len(same), "n_object_match": len(obj),
               "n_accepted": sum(r["label"] == "accepted" for r in use),
               "examples": [f"{r['source']}#{r['id']}" for r in use[:3]]}
        if len(dur):
            p90 = float(np.percentile(dur, 90))
            out.update({"vla_duration_s_median": round(float(np.median(dur)), 3), "vla_duration_s_p90": round(p90, 3),
                        "vla_timeout_s": round(float(np.clip(timeout_factor * p90, min_s, max_s)), 3)})
        return out


def attach_library(graph: TaskGraph, index: SkillLibraryIndex, require_support: bool = True,
                   **select_kw) -> TaskGraph:
    """Store ``node['library']`` for every node. A node whose skill never occurs in the library has no trained VLA
    behaviour behind it: error when ``require_support``, else a warning in the graph metadata."""
    missing = []
    for n in graph.nodes:
        n["library"] = index.select(n, **select_kw)
        if n["library"]["n_same_skill"] == 0:
            missing.append(f"{n['id']} {n['skill']}")
    if missing and require_support:
        raise ValueError(f"skills absent from the library (no VLA data): {missing}")
    graph.metadata.setdefault("warnings", []).extend(f"{m}: not in the library" for m in missing)
    return graph


# ---------------------------------------------------------------------------------------------- library-grounded plan

def library_catalog(index: SkillLibraryIndex, task: Optional[str] = None, min_accepted: int = 1) -> List[Dict[str, Any]]:
    """The skills the library can execute, one entry per (skill name, object actor), most demonstrated first:
    {id "L<k>", skill, kind, object, object_actor, n, n_accepted, arms {arm: count}, targets (most common first),
    vla_instruction (an example command from an accepted demonstration), example}. ``task`` keeps the records of one
    task folder; entries with fewer than ``min_accepted`` accepted records are left out (curation noise)."""
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in index.records:
        if (task and r.get("task") != task) or r["skill"] not in sd.SKILLS:
            continue
        groups.setdefault((r["skill"], r.get("object_actor") or r["object"].lower()), []).append(r)
    out = []
    for (skill, obj), rs in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        acc = [r for r in rs if r.get("label") == "accepted"]
        if len(acc) < min_accepted:
            continue
        ex = (acc or rs)[0]                  # example command: an accepted record if any (min_accepted 0: any record)
        arms_c, tgt_c = Counter(r.get("arm") for r in rs), Counter(r.get("target") for r in rs if r.get("target"))
        out.append({"id": f"L{len(out) + 1}", "skill": skill, "kind": sd.SKILLS[skill]["kind"],
                    "object": obj.replace("_", " "), "object_actor": obj, "n": len(rs), "n_accepted": len(acc),
                    "arms": dict(arms_c), "targets": [t for t, _ in tgt_c.most_common(3)],
                    "vla_instruction": ex.get("vla_instruction") or f"{skill.replace('_', ' ')} the {obj}",
                    "example": f"{ex['source']}#{ex['id']}"})
    return out


def catalog_text(catalog: List[Dict[str, Any]]) -> str:
    return "\n".join(f"- {c['id']}: {c['skill']} | {c['object']}"
                     + (f" -> {' / '.join(c['targets'][:2])}" if c["targets"] else "")
                     + f" | e.g. \"{c['vla_instruction']}\"" for c in catalog)


def from_catalog(obj: Any, catalog: List[Dict[str, Any]]) -> List[str]:
    """Fill each raw step's skill from its library_skill id (in place) before plan validation. Errors for steps without
    a known id."""
    by_id, errs = {c["id"]: c for c in catalog}, []
    for i, r in enumerate(_parse_raw(obj)):
        if not isinstance(r, dict):
            continue
        c = by_id.get(str(r.get("library_skill") or "").strip())
        if c is None:
            errs.append(f"skills[{i}].library_skill {r.get('library_skill')!r} is not a library id {sorted(by_id)}")
            continue
        r["library_skill"], r["skill"] = c["id"], c["skill"]
    return errs


def bind_catalog(nodes: List[Dict[str, Any]], catalog: List[Dict[str, Any]]) -> List[str]:
    """Give every node its library entry (``library_skill``) and take the VLA instruction from it
    (``vla_instruction_source`` = "library"). A pick-up the plan validation inserted has no id yet: it takes the entry
    with the same skill and the library object of the step it was inserted for (else the most words shared with the
    node's object). Warnings for chosen entries whose object shares no word with the node's object; ValueError when an
    inserted step has no entry."""
    by_id, warns = {c["id"]: c for c in catalog}, []
    for i, n in enumerate(nodes):
        c = by_id.get(n.get("library_skill") or "")
        if c is None:
            later = next((by_id[m["library_skill"]]["object_actor"] for m in nodes[i + 1:]
                          if m["object"] == n["object"] and m.get("library_skill") in by_id), None)
            same = [c for c in catalog if c["skill"] == n["skill"]]
            c = next((c for c in same if c["object_actor"] == later), None) or max(
                same, key=lambda c: len(_tokens(c["object"]) & _tokens(n["object"])), default=None)
            if c is not None and not (c["object_actor"] == later or _tokens(c["object"]) & _tokens(n["object"])):
                c = None
            if c is None:
                raise ValueError(f"{n['id']} {n['skill']} {n['object']!r}: no library skill")
            warns.append(f"{n['id']}: inserted {n['skill']} bound to {c['id']}")
        elif not _tokens(c["object"]) & _tokens(n["object"]):
            warns.append(f"{n['id']}: library {c['id']} object {c['object']!r} shares no word with {n['object']!r}")
        n["library_skill"], n["library_object"] = c["id"], c["object_actor"]
        n["vla_instruction"], n["vla_instruction_source"] = c["vla_instruction"], "library"
    return warns


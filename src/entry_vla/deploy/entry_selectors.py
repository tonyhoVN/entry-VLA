"""Entry selectors for the RoboTwin deployment that do NOT read the scene's demonstration (deploy/dataset_entry.py is
the labelled ground-truth one).

``PredictedEntryPredictor`` (main condition): the entry-pose diffusion model (scripts/entry_model/predict_robotwin_entry.py,
owned by the entry-model work; consumed here only through its command line and JSON output). Inputs, all from the
live frame-0 RGB-D of this trial (RoboTwinDeployBackend.live_rgbd_at_reset, written as frame0_rgbd.npz): Qwen3-VL box
+ SAM mask of the entry object per camera, merged cloud of head + both wrists (not filtered), head + skill-wrist
crops, and the skill instruction; the predictor turns it into the model text with the checkpoint's own
text_template (e.g. "<arm> arm: <instruction>" or the bare instruction), so no prefix is added here. Output: ranked world-frame candidates (quaternion order xyzw), medoid
first. All ranked candidates go to the runtime, which plans them in order with the same motion planner and takes the
first that plans (runtime.SkillRun.begin); rejected candidates and an all-rejected skill stay in the record and in the
trial denominator.

``NearestDemoEntryPredictor`` (baseline, "nearest demo entry"): same perception (the predictor's frame-0 object
centroid); the entry of the TRAIN demo of the same group (task/kind/arm) whose object centroid is nearest, re-applied
relative to the query object (p_W = c_query + p_C(demo), R = R(demo)); the next-nearest demos are the ranked
alternatives. Train demos come from the entry model's training cache (index.json split == "train") only.

Entry object (data.robotwin_entry.entry_object): the manipulated object for grasp-kind skills, the place target for
place-kind skills. The predictor runs once per (node, arm) and trial; the entry is computed from frame 0 whatever the
skill's start time, exactly as the model was trained.

``perceived_side``: arm allocation from perception (no demo): the side of the robot (world x sign) where the first
grasp object's frame-0 cloud centroid lies (place_mug_cardbox: right arm iff the mug's x > 0, as the task's expert).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..geometry.rotations import quat_to_matrix
from ..sim.contracts import Observation
from .components import CANDIDATES_KEY, EntryPredictor

PREDICTION_FORMAT = "entry_vla.entry_prediction/1"
PLACE_KINDS = ("place",)


def entry_object_of(node: Dict[str, Any]) -> Tuple[str, str]:
    """(name, role): the place target for place-kind nodes, else the object (data.robotwin_entry.entry_object)."""
    if node.get("kind") in PLACE_KINDS and node.get("target"):
        return str(node["target"]), "target"
    return str(node["object"]), "object"


def node_instruction(node: Dict[str, Any], arm: str) -> str:
    return (node.get("vla_instruction_by_arm") or {}).get(arm, node["vla_instruction"])


def candidate_T(c: Dict[str, Any]) -> np.ndarray:
    """One ranked candidate of the predictor JSON (pos_world, quat_xyzw) -> 4x4 T_WE."""
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(np.asarray(c["quat_xyzw"], np.float64), "xyzw")
    T[:3, 3] = np.asarray(c["pos_world"], np.float64)
    return T


def check_prediction(pred: Dict[str, Any]) -> None:
    if pred.get("format") != PREDICTION_FORMAT:
        raise ValueError(f"entry prediction format {pred.get('format')!r} != {PREDICTION_FORMAT}")
    if pred.get("quaternion_order") != "xyzw":
        raise ValueError(f"entry prediction quaternion order {pred.get('quaternion_order')!r} != xyzw")
    if not pred.get("candidates"):
        raise ValueError("entry prediction has no candidates")


class SubprocessEntryModel:
    """Runs predict_robotwin_entry.py (in its own env, e.g. entrytrain) per request and returns its JSON.

    The child loads the detector, the VLM and the diffusion model on every call, so ``wall_s`` includes model loading
    (reported separately from the predictor's own ``elapsed_s``)."""

    def __init__(self, python: str, script: str, config: str, ckpt: Optional[str], out_dir: str, device: str,
                 samples: int = 32, top: int = 8, seed: int = 0, timeout_s: float = 900.0,
                 cuda_visible_devices: Optional[str] = None, cwd: Optional[str] = None,
                 runner: Callable[..., Any] = subprocess.run):
        self.python, self.script, self.config, self.ckpt = python, script, config, ckpt
        self.out_dir, self.device, self.samples, self.top = out_dir, device, int(samples), int(top)
        self.seed, self.timeout, self.cvd, self.cwd, self.runner = int(seed), float(timeout_s), cuda_visible_devices, cwd, runner
        self.calls: List[Dict[str, Any]] = []

    def command(self, frame0: str, arm: str, skill: str, instruction: str, obj: str, out: str) -> List[str]:
        cmd = [self.python, self.script, "--config", self.config, "--frame0", frame0, "--arm", arm, "--skill", skill,
               "--instruction", instruction, "--object", obj, "--out", out, "--samples", str(self.samples),
               "--top", str(self.top), "--device", self.device, "--seed", str(self.seed)]
        return cmd + (["--ckpt", self.ckpt] if self.ckpt else [])

    def __call__(self, frame0: str, arm: str, skill: str, instruction: str, obj: str, tag: str) -> Dict[str, Any]:
        os.makedirs(self.out_dir, exist_ok=True)
        out = os.path.join(self.out_dir, f"{tag}.json")
        cmd = self.command(frame0, arm, skill, instruction, obj, out)
        env = dict(os.environ)
        if self.cvd is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.cvd)
        t0 = time.perf_counter()
        res = self.runner(cmd, cwd=self.cwd, env=env, capture_output=True, text=True, timeout=self.timeout)
        wall = time.perf_counter() - t0
        self.calls.append({"tag": tag, "returncode": res.returncode, "wall_s": round(wall, 2)})
        if res.returncode != 0:
            raise RuntimeError(f"entry predictor failed ({res.returncode}): {(res.stderr or res.stdout)[-800:]}")
        pred = json.load(open(out))
        check_prediction(pred)
        pred["wall_s"] = round(wall, 2)
        pred["prediction_file"] = out
        return pred

    def describe(self) -> Dict[str, Any]:
        return {"script": self.script, "config": self.config, "ckpt": self.ckpt, "samples": self.samples,
                "top": self.top, "seed": self.seed, "device": self.device, "python": self.python}


class _FramePerception:
    """Shared by the learned and the nearest-demo selector: one predictor call per (node, arm) and trial, cached."""

    def __init__(self, predict: Callable[..., Dict[str, Any]], frame0: Callable[[], str]):
        self.predict, self.frame0 = predict, frame0
        self.cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    def new_trial(self) -> None:
        self.cache = {}

    def query(self, node: Dict[str, Any], arm: str) -> Dict[str, Any]:
        f0 = self.frame0()
        key = (f0, node["id"], arm)
        if key not in self.cache:
            obj, _ = entry_object_of(node)
            tag = f"{os.path.splitext(os.path.basename(f0))[0]}_{node['id']}_{arm}"
            self.cache[key] = self.predict(f0, arm, node["skill"], node_instruction(node, arm), obj, tag)
        return self.cache[key]


class PredictedEntryPredictor(EntryPredictor):
    """Learned entry (module doc). Not an oracle: inputs are the live frame-0 RGB-D and the instruction only."""

    name = "entry_diffusion"
    is_oracle = False

    def __init__(self, predict: Callable[..., Dict[str, Any]], frame0: Callable[[], str], max_candidates: int = 8,
                 describe_model: Optional[Dict[str, Any]] = None):
        self.perception = _FramePerception(predict, frame0)
        self.max_candidates = int(max_candidates)
        self.model_info = describe_model or {}

    def new_trial(self) -> None:
        self.perception.new_trial()

    def poses(self, obs: Observation, node: Dict[str, Any]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        T, cands, info = {}, {}, {}
        for a in node["arms"]:
            p = self.perception.query(node, a)
            cands[a] = [candidate_T(c) for c in p["candidates"][:self.max_candidates]]
            T[a] = cands[a][0]
            info[a] = {"object": p.get("object"), "model_text": p.get("model_text"), "text_template": p.get("text_template"), "centroid_world": p.get("centroid_world"),
                       "n_object_points": p.get("n_object_points"), "sample_spread_m": p.get("sample_spread_m"),
                       "n_candidates": len(cands[a]), "predictor_elapsed_s": p.get("elapsed_s"),
                       "predictor_wall_s": p.get("wall_s"), "predictor_server_s": p.get("server_s"),
                       "prediction_file": p.get("prediction_file"),
                       "inputs": "live frame-0 RGB-D (head + both wrists), instruction"}
        return T, {"predicted": info, CANDIDATES_KEY: cands}

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "oracle": False, "max_candidates": self.max_candidates, "model": self.model_info,
                "selection": "ranked by medoid score; first candidate that the motion planner accepts"}


def load_train_demos(cache_dir: str) -> Dict[str, np.ndarray]:
    """Train-split entries of the entry model's cache: group, centroid (W), tgt_pos_C, tgt_rot, episode."""
    index = json.load(open(os.path.join(cache_dir, "index.json")))
    rows = [e for e in index["episodes"] if e["split"] == "train"]
    if not rows:
        raise ValueError(f"{cache_dir}: no train samples")
    out = {"group": [], "centroid": [], "tgt_pos_C": [], "tgt_rot": [], "episode": []}
    for e in rows:
        z = np.load(os.path.join(cache_dir, e["file"]))
        out["group"].append(e["group"])
        out["episode"].append(e["episode"])
        for k in ("centroid", "tgt_pos_C", "tgt_rot"):
            out[k].append(np.asarray(z[k], np.float64))
    return {k: np.asarray(v) for k, v in out.items()}


def nearest_demo_ranked(train: Dict[str, np.ndarray], centroid: np.ndarray, group: str, k: int) -> List[Dict[str, Any]]:
    """Up to k train demos of ``group`` (all groups if it has none), nearest object centroid first."""
    cand = np.flatnonzero(train["group"] == group)
    if not len(cand):
        cand = np.arange(len(train["group"]))
    d = np.linalg.norm(train["centroid"][cand] - np.asarray(centroid, np.float64), axis=1)
    out = []
    for j in cand[np.argsort(d, kind="stable")][:k]:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = train["tgt_rot"][j], np.asarray(centroid, np.float64) + train["tgt_pos_C"][j]
        out.append({"T_WE": T, "demo_episode": str(train["episode"][j]), "group": str(train["group"][j]),
                    "centroid_dist_m": float(np.linalg.norm(train["centroid"][j] - centroid))})
    return out


class NearestDemoEntryPredictor(EntryPredictor):
    """Baseline (module doc). Uses train demos and the frame-0 perception only; not an oracle."""

    name = "nearest_demo"
    is_oracle = False

    def __init__(self, predict: Callable[..., Dict[str, Any]], frame0: Callable[[], str], train: Dict[str, np.ndarray],
                 task: str, max_candidates: int = 8, cache_dir: Optional[str] = None):
        self.perception = _FramePerception(predict, frame0)
        self.train, self.task, self.max_candidates, self.cache_dir = train, task, int(max_candidates), cache_dir

    def new_trial(self) -> None:
        self.perception.new_trial()

    def poses(self, obs: Observation, node: Dict[str, Any]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        T, cands, info = {}, {}, {}
        for a in node["arms"]:
            p = self.perception.query(node, a)
            c = np.asarray(p["centroid_world"], np.float64)
            ranked = nearest_demo_ranked(self.train, c, f"{self.task}/{node['kind']}/{a}", self.max_candidates)
            cands[a] = [r["T_WE"] for r in ranked]
            T[a] = cands[a][0]
            info[a] = {"object": p.get("object"), "centroid_world": c.tolist(), "predictor_wall_s": p.get("wall_s"),
                       "predictor_server_s": p.get("server_s"),
                       "demos": [{k: r[k] for k in ("demo_episode", "group", "centroid_dist_m")} for r in ranked]}
        return T, {"nearest_demo": info, CANDIDATES_KEY: cands}

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "oracle": False, "train_demos": int(len(self.train["group"])), "cache": self.cache_dir,
                "rule": "train demo of the same task/kind/arm with the nearest frame-0 object centroid; its entry "
                        "offset re-applied to the query centroid; next-nearest demos are the alternatives"}


def side_of_point(p_world, axis: int = 0, positive: str = "right") -> str:
    other = {"left": "right", "right": "left"}[positive]
    return positive if float(np.asarray(p_world)[axis]) > 0 else other


def perceived_side(perception_query: Callable[[Dict[str, Any], str], Dict[str, Any]], graph, axis: int = 0,
                   positive: str = "right") -> Optional[Dict[str, Any]]:
    """Side of the first grasp node's entry object from the frame-0 perception, queried with the plan's arm (the
    cloud merges head + both wrists, so its centroid does not depend on the arm). None if the graph has no grasp."""
    node = next((n for n in graph.nodes if n.get("kind") == "grasp" and len(n["arms"]) == 1), None)
    if node is None:
        return None
    p = perception_query(node, node["arms"][0])
    c = p["centroid_world"]
    return {"node": node["id"], "plan_arm": node["arms"][0], "centroid_world": list(map(float, c)),
            "side": side_of_point(c, axis, positive), "rule": f"world axis {axis} > 0 -> {positive} arm"}

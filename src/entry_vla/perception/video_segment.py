"""Stage 1 of demonstration segmentation: coarse, object-centric actions from a video-language model.

``segment_video(video_path, instruction, backend, **options)`` asks a VLM (Cosmos 3 or Qwen3-VL) what
object-level actions a demonstration video shows, then parses and validates the JSON answer. Stage 2
(contact / distance / object-state keyframe refinement) is not here.

Time: every time is in seconds on the video's own timebase (container PTS, relative to the first
frame's PTS). Timestamps are read per frame (PyAV, else OpenCV POS_MSEC), never derived as index/fps.
A recording's mp4 timebase can differ from simulation time (RoboTwin writes its mp4 at a fixed 30 fps).

Input modes:
- ``frames``: frames sampled at ``sample_fps`` (nearest real frame per target time, the last frame always
  kept), each preceded by its text timestamp ``t=<s>s`` (interleaved image/text, all backends);
- ``video``: the original file as a video data URL (OpenAI-compatible backends only); the server
  samples frames and the model sees the container timebase.

Backends: ``cosmos3`` / ``qwen38`` / ``vllm`` (OpenAI-compatible vLLM server, perception/vlm_client.py;
scripts/phase_split/serve_vlm.sh starts one) and
``qwen3vl`` (local transformers via perception/grounding.Qwen3VLGrounder, local files only).
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .vlm_client import parse_answer

log = logging.getLogger(__name__)

PROMPT_VERSION = "coarse_v1"

# docs/Video_language_segment.md, verbatim
PROMPT_TEMPLATE = """You are an expert in robot manipulation video understanding.

Your task is to decompose a robot demonstration video into a sequence of high-level manipulation actions.

TASK INSTRUCTION:
"{task_instruction}"

INPUT:
- Demonstration video with timestamps.
- Natural-language task instruction.

GOAL:
Identify WHAT actions are performed, WHICH objects are involved, and their approximate chronological order.

INSTRUCTIONS:
1. Identify each major manipulation action visible in the demonstration.
2. Each action should represent a meaningful object-level goal, such as "pick up mug", "rotate mug", "place mug on table", or "hang mug on rack".
3. Identify the primary manipulated object, other interacting objects, and active robot arm.
4. Estimate approximate start and end timestamps only when supported by video timestamps.
5. Use the task instruction to understand the intended goal, but do not assume every instructed action was successfully performed.
6. Do not decompose into low-level movement primitives such as approach, retreat, grasp onset, or contact release.
7. Do not attempt precise contact detection or exact keyframe identification.
8. If actions overlap, report their approximate overlap rather than forcing sequential boundaries.
9. Keep action descriptions concise, grounded in the video, and object-centric.
10. Return valid JSON only.

OUTPUT SCHEMA:
{
  "task_instruction": "...",
  "coarse_actions": [
    {
      "id": "A1",
      "action": "pick_up",
      "description": "Pick up the mug using the left gripper.",
      "active_arm": "left",
      "manipulated_object": "mug",
      "interacting_objects": ["mug", "table"],
      "approx_start_time": 0.0,
      "approx_end_time": 3.0,
      "expected_object_state_change": "mug moves from resting on table to being held above table",
      "observed_result": "unknown"
    }
  ]
}"""

# Appended so that the validator only rejects values the model was told about.
CONSTRAINTS_TEMPLATE = """

VIDEO TIMING:
- {timing}
- The video spans 0.00 to {duration:.2f} seconds. approx_start_time and approx_end_time are seconds in this range, or null when the timestamps do not support an estimate.

FIELD VALUES:
- "action" is one of: {actions}.
- "active_arm" is one of: {arms}.
- "observed_result" is one of: {results}.
- "id" values are distinct ("A1", "A2", ...), and actions are listed in chronological order of their start."""

TIMING_FRAMES = ("The video is given as {n} frames sampled from it; each frame is preceded by its timestamp "
                 "in seconds, written as t=<seconds>s.")
TIMING_VIDEO = "The video is given as a single clip; use its playback time in seconds."

# coarse_v2: task-agnostic, evidence-first. The instruction is a hint; a per-arm timeline is written before the
# actions and every action cites it; instructed steps that are not visible go to instruction_discrepancies.
PROMPT_V2 = """You are annotating a robot demonstration video for a benchmark on long-horizon task decomposition.
Your annotation must describe what the video shows, not what the instruction says.

SETUP:
{context}
The robot's arms are called "left" and "right" from the robot's own point of view.

TASK INSTRUCTION (a hint about the goal only: it may be incomplete, name the wrong arm or object, or list steps that do not happen):
"{task_instruction}"

VIDEO:
- {timing}
- The video spans 0.00 to {duration} seconds.

PROCEDURE:
Step 1, timeline. Go through the frames in order. About every second, and whenever something changes, write one timeline entry with the time and, for EACH arm separately: is its gripper empty or holding an object (look at that arm's own wrist view if there is one), what the arm is doing, and which objects move.
Step 2, actions. Using only the timeline, list the object-level actions. An action is one arm changing the state of one object toward a goal, for example picking an object up (from first touch until it is lifted), placing it (from carrying it until it is released at its new location), hanging, inserting, stacking, pushing, opening, pouring.
Rules:
- One action = one arm and one main object. When both arms act at the same time, list one action per arm, with overlapping times.
- A pick-and-place is two actions: pick_up, then place (or hang / insert / stack).
- Repeated steps on different objects are separate actions. Name each object so it can be told apart from similar ones (colour, side, position).
- Do not list low-level motions: reaching, approaching, retreating, or opening / closing the gripper by itself.
- Do not list an instructed step that the timeline does not show. Put it in "instruction_discrepancies" instead, together with every step the video shows differently from the instruction (other arm, other object, other order, missing).
- Take times from the timeline; use null when the frames do not show when it happens.
- observed_result is "success" only when the resulting object state is visible.
Step 3. Return one JSON object and nothing else.

OUTPUT SCHEMA:
{
  "task_instruction": "...",
  "timeline": [
    {"t": 0.0, "left_arm": "empty, not moving", "right_arm": "empty, moving toward the cup", "objects": "cup and tray on the table"}
  ],
  "coarse_actions": [
    {
      "id": "A1",
      "action": "pick_up",
      "description": "The right arm grasps the cup and lifts it.",
      "active_arm": "right",
      "manipulated_object": "cup",
      "interacting_objects": ["table"],
      "approx_start_time": 1.5,
      "approx_end_time": 3.0,
      "expected_object_state_change": "cup goes from resting on the table to held above it",
      "observed_result": "success",
      "evidence": "t=1.5-3.0: the right wrist view shows the cup between the fingers; the fixed view shows it rising"
    }
  ],
  "instruction_discrepancies": ["..."]
}"""

# coarse_v2_arm: one query per arm, on a video with the fixed view and only that arm's wrist camera. The arm's name
# is given by the caller (which video was sent), so the model never has to tell the robot's left from its right.
PROMPT_V2_ARM = """You are annotating ONE robot arm in a demonstration video, for a benchmark on long-horizon task decomposition.
Your annotation must describe what the video shows, not what the instruction says.

SETUP:
{context}

TASK INSTRUCTION (a hint about the goal of the whole robot only: it may be incomplete or wrong, and some of its steps may be done by the other arm, which you do not annotate):
"{task_instruction}"

VIDEO:
- {timing}
- The video spans 0.00 to {duration} seconds.

PROCEDURE:
Step 1, timeline. Go through the frames in order. About every second, and whenever something changes, write one timeline entry: the time; whether THIS arm's gripper is empty or holding an object, and which object (look at the WRIST panel); what THIS arm is doing; which objects move.
Step 2, actions of THIS arm only, using only the timeline. An action is this arm changing the state of one object toward a goal, for example picking an object up (from first touch until it is lifted), placing it (from carrying it until it is released at its new location), hanging, inserting, stacking, pushing, opening, pouring.
Rules:
- A pick-and-place is two actions: pick_up, then place (or hang / insert / stack).
- Repeated steps on different objects are separate actions. Name each object so it can be told apart from similar ones (colour, side, position).
- Do not list low-level motions: reaching, approaching, retreating, or opening / closing the gripper by itself.
- Use "active_arm": "{arm}" for every action; "{arm}" is the name of the arm you annotate.
- If this arm changes no object, return an empty "coarse_actions" list.
- In "instruction_discrepancies", list instructed steps that this arm should do according to the instruction but that the video shows differently or not at all. Steps done by the other arm are not discrepancies.
- Take times from the timeline; use null when the frames do not show when it happens.
- observed_result is "success" only when the resulting object state is visible.
Step 3. Return one JSON object and nothing else.

OUTPUT SCHEMA:
{
  "task_instruction": "...",
  "timeline": [
    {"t": 0.0, "gripper": "empty", "arm": "moving toward the cup", "objects": "cup and tray on the table"}
  ],
  "coarse_actions": [
    {
      "id": "A1",
      "action": "pick_up",
      "description": "The arm grasps the cup and lifts it.",
      "active_arm": "{arm}",
      "manipulated_object": "cup",
      "interacting_objects": ["table"],
      "approx_start_time": 1.5,
      "approx_end_time": 3.0,
      "expected_object_state_change": "cup goes from resting on the table to held above it",
      "observed_result": "success",
      "evidence": "t=1.5-3.0: the WRIST panel shows the cup between the fingers; HEAD shows it rising"
    }
  ],
  "instruction_discrepancies": ["..."]
}"""

PROMPT_VERSIONS = ("coarse_v1", "coarse_v2", "coarse_v2_arm")

CORRECTION_TEMPLATE = """Your previous answer could not be used:
{errors}

Answer again with one JSON object that follows the OUTPUT SCHEMA and FIELD VALUES above. Return valid JSON only, without code fences or any other text."""

DEFAULT_ACTIONS = ("pick_up", "place", "rotate", "hang", "insert", "push", "pull", "open", "close", "press",
                   "pour", "stack", "lift", "handover", "slide", "wipe", "flip")
ARMS = ("left", "right", "both", "unknown")
RESULTS = ("success", "failure", "partial", "unknown")
FIELDS = ("id", "action", "description", "active_arm", "manipulated_object", "interacting_objects",
          "approx_start_time", "approx_end_time", "expected_object_state_change", "observed_result")


# ---------------------------------------------------------------------------------------------- video

@dataclass
class VideoInfo:
    path: str
    timestamps: np.ndarray  # (N,) seconds, relative to the first frame's PTS
    pts_offset_s: float     # PTS of the first frame
    duration: float         # last timestamp + median frame interval
    width: int
    height: int
    container_fps: Optional[float]
    timebase_source: str    # "pyav_pts" | "opencv_pos_msec"

    @property
    def num_frames(self) -> int:
        return len(self.timestamps)

    def meta(self) -> Dict[str, Any]:
        dt = np.diff(self.timestamps)
        return {"path": os.path.abspath(self.path), "num_frames": self.num_frames,
                "duration_s": round(self.duration, 4), "width": self.width, "height": self.height,
                "container_fps": self.container_fps, "timebase_source": self.timebase_source,
                "pts_offset_s": self.pts_offset_s,
                "frame_interval_s": {"min": float(dt.min()), "max": float(dt.max())} if len(dt) else None}


def _iter_pyav(path):
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else None
        for f in c.decode(s):
            if f.pts is None:
                raise RuntimeError("frame without PTS")
            yield fps, float(f.pts * f.time_base), f


def _iter_cv2(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or None
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield fps, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, img
    finally:
        cap.release()


def _backend_iter(path, prefer):
    """PyAV when importable (exact PTS); OpenCV otherwise."""
    if prefer in ("auto", "pyav"):
        try:
            import av  # noqa: F401
            return "pyav_pts", _iter_pyav
        except ImportError:
            if prefer == "pyav":
                raise
    return "opencv_pos_msec", _iter_cv2


def probe_video(path: str, reader: str = "auto") -> VideoInfo:
    """Read every frame's timestamp (decodes the stream once, keeps no pixels)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    source, it = _backend_iter(path, reader)
    ts, fps, size = [], None, None
    for fps, t, f in it(path):
        ts.append(t)
        if size is None:
            size = (f.width, f.height) if source == "pyav_pts" else (f.shape[1], f.shape[0])
    if not ts:
        raise ValueError(f"{path}: no decodable frames")
    ts = np.asarray(ts, float)
    if np.any(np.diff(ts) <= 0):
        raise ValueError(f"{path}: frame timestamps are not strictly increasing ({source}; old OpenCV builds report "
                         "0 ms for every frame, install PyAV); cannot place frames in time")
    t0 = float(ts[0])
    rel = ts - t0
    step = float(np.median(np.diff(rel))) if len(rel) > 1 else 0.0
    return VideoInfo(path=path, timestamps=rel, pts_offset_s=t0, duration=float(rel[-1] + step),
                     width=int(size[0]), height=int(size[1]), container_fps=fps, timebase_source=source)


def sample_indices(timestamps: np.ndarray, sample_fps: Optional[float], max_frames: int) -> np.ndarray:
    """Frame indices nearest to t = 0, 1/fps, 2/fps, ... on the real timestamps; the last frame always kept;
    thinned uniformly to ``max_frames``. ``sample_fps`` None/0 -> every frame (then thinned)."""
    ts = np.asarray(timestamps, float)
    n = len(ts)
    if sample_fps:
        targets = np.arange(ts[0], ts[-1] + 1e-9, 1.0 / float(sample_fps))
        j = np.clip(np.searchsorted(ts, targets), 1, n - 1) if n > 1 else np.zeros(len(targets), int)
        if n > 1:
            j = np.where(np.abs(ts[j - 1] - targets) <= np.abs(ts[j] - targets), j - 1, j)
        idx = np.unique(np.append(j, n - 1))
    else:
        idx = np.arange(n)
    if len(idx) > max_frames:
        idx = np.unique(idx[np.round(np.linspace(0, len(idx) - 1, max_frames)).astype(int)])
    return idx


def read_frames(info: VideoInfo, indices: Sequence[int], max_side: Optional[int] = None) -> List[np.ndarray]:
    """RGB uint8 frames at the given indices (same decode order as ``probe_video``)."""
    import cv2
    want = set(int(i) for i in indices)
    source, it = _backend_iter(info.path, "pyav" if info.timebase_source == "pyav_pts" else "opencv")
    out = {}
    for k, (_, t, f) in enumerate(it(info.path)):
        if k in want:
            img = f.to_ndarray(format="rgb24") if source == "pyav_pts" else cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if abs((t - info.pts_offset_s) - info.timestamps[k]) > 1e-6:
                raise RuntimeError(f"frame {k}: timestamp changed between decodes")
            if max_side and max(img.shape[:2]) > max_side:
                s = max_side / max(img.shape[:2])
                img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            out[k] = np.ascontiguousarray(img)
            if len(out) == len(want):
                break
    missing = want - set(out)
    if missing:
        raise RuntimeError(f"frames not decoded: {sorted(missing)[:5]}")
    return [out[int(i)] for i in indices]


# ---------------------------------------------------------------------------------------------- prompt

def build_prompt(instruction: str, duration: float, input_mode: str, n_frames: int = 0,
                 actions: Sequence[str] = DEFAULT_ACTIONS, version: str = "coarse_v1",
                 context: Optional[str] = None, arm: Optional[str] = None) -> str:
    """Stage 1 prompt. coarse_v1 = the spec prompt + timing / field-value block; coarse_v2 = evidence-first prompt
    with a camera/scene ``context`` (e.g. which panel shows which arm) and the same field-value block."""
    timing = TIMING_FRAMES.format(n=n_frames) if input_mode == "frames" else TIMING_VIDEO
    values = CONSTRAINTS_TEMPLATE.format(timing=timing, duration=duration, actions=", ".join(actions),
                                         arms=", ".join(ARMS), results=", ".join(RESULTS))
    if version == "coarse_v1":
        return PROMPT_TEMPLATE.replace("{task_instruction}", instruction) + values
    if version not in ("coarse_v2", "coarse_v2_arm"):
        raise ValueError(f"unknown prompt version {version!r}; available {PROMPT_VERSIONS}")
    if version == "coarse_v2_arm" and arm not in ("left", "right"):
        raise ValueError("coarse_v2_arm needs arm='left' or 'right'")
    fields = values[values.index("FIELD VALUES:"):]
    template = PROMPT_V2_ARM.replace("{arm}", arm) if version == "coarse_v2_arm" else PROMPT_V2
    return (template.replace("{context}", context or "One or more camera views of a robot workspace.")
            .replace("{task_instruction}", instruction).replace("{timing}", timing)
            .replace("{duration}", f"{duration:.2f}") + "\n\n" + fields)


# A conversation is a list of turns {"role": "user"|"assistant", "parts": [part, ...]}, where a part is
# ("text", str) | ("image", np.ndarray RGB uint8) | ("video", path). Backends convert it to their API.
Turn = Dict[str, Any]


def first_turn(prompt: str, input_mode: str, frames: Sequence[np.ndarray] = (), times: Sequence[float] = (),
               video_path: Optional[str] = None) -> Turn:
    parts: List[Tuple[str, Any]] = []
    if input_mode == "frames":
        for t, img in zip(times, frames):
            parts += [("text", f"t={t:.2f}s"), ("image", img)]
    elif input_mode == "video":
        parts.append(("video", video_path))
    else:
        raise ValueError(f"input_mode must be frames|video, got {input_mode!r}")
    parts.append(("text", prompt))
    return {"role": "user", "parts": parts}


# ---------------------------------------------------------------------------------------------- parsing

_THINK = re.compile(r"<think>.*?(</think>|$)", re.S)
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Optional[Any]:
    """JSON object from a model answer: drops <think> blocks, tries fenced blocks, then <answer>/first {...}."""
    body = text or ""
    if "</think>" in body and "<think>" not in body.split("</think>")[0]:  # template opened <think> in the prompt
        body = body.rsplit("</think>", 1)[1]
    body = _THINK.sub("", body)
    for block in _FENCE.findall(body):
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            continue
    return parse_answer(body)


# ---------------------------------------------------------------------------------------------- schema

class SegmentationValidationError(ValueError):
    def __init__(self, errors: List[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass
class CoarseAction:
    id: str
    action: str
    description: str
    active_arm: str
    manipulated_object: str
    interacting_objects: List[str]
    approx_start_time: Optional[float]
    approx_end_time: Optional[float]
    expected_object_state_change: str
    observed_result: str
    evidence: Optional[str] = None           # coarse_v2: timeline citation


@dataclass
class CoarseSegmentation:
    task_instruction: str
    coarse_actions: List[CoarseAction]
    warnings: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)  # coarse_v2: timeline, instruction_discrepancies

    def to_dict(self) -> Dict[str, Any]:
        return {"task_instruction": self.task_instruction, "coarse_actions": [asdict(a) for a in self.coarse_actions],
                **self.extra}


def _norm_name(v: str) -> str:
    return re.sub(r"[\s\-]+", "_", v.strip().lower())


def validate_segmentation(obj: Any, instruction: str, duration: float,
                          actions: Sequence[str] = DEFAULT_ACTIONS, time_tolerance: float = 0.25) -> CoarseSegmentation:
    """Typed check of a parsed answer. Raises SegmentationValidationError listing every problem.

    Times must be numbers or null, within [0, duration] (± ``time_tolerance``, then clipped), start <= end
    when both are known, and known starts non-decreasing in list order. Overlaps and gaps are kept as given.
    The output's task_instruction is always the given instruction."""
    errs: List[str] = []
    warns: List[str] = []
    if not isinstance(obj, dict):
        raise SegmentationValidationError([f"top level must be a JSON object, got {type(obj).__name__}"])
    if "task_instruction" in obj and not isinstance(obj["task_instruction"], str):
        errs.append("task_instruction must be a string")
    extra = {}
    if isinstance(obj.get("timeline"), list):
        extra["timeline"] = obj["timeline"]
    if isinstance(obj.get("instruction_discrepancies"), list):
        extra["instruction_discrepancies"] = [str(x) for x in obj["instruction_discrepancies"]]
    extra_top = sorted(set(obj) - {"task_instruction", "coarse_actions", "timeline", "instruction_discrepancies"})
    if extra_top:
        warns.append(f"ignored top-level keys: {extra_top}")
    raw = obj.get("coarse_actions")
    if not isinstance(raw, list):
        raise SegmentationValidationError(errs + ["coarse_actions must be a list"])
    if not raw:
        warns.append("coarse_actions is empty")
    vocab = set(actions)
    out: List[CoarseAction] = []
    seen_ids = set()
    for i, a in enumerate(raw):
        where = f"coarse_actions[{i}]"
        if not isinstance(a, dict):
            errs.append(f"{where} must be an object")
            continue
        missing = [k for k in FIELDS if k not in a]
        if missing:
            errs.append(f"{where} missing keys {missing}")
            continue
        extra_k = sorted(set(a) - set(FIELDS) - {"evidence"})
        if extra_k:
            warns.append(f"{where}: ignored keys {extra_k}")
        ok = True

        def text(k, enum=None):
            nonlocal ok
            v = a[k]
            if not isinstance(v, str) or not v.strip():
                errs.append(f"{where}.{k} must be a non-empty string")
                ok = False
                return None
            if enum is None:
                return v.strip()
            n = _norm_name(v)
            if n not in enum:
                errs.append(f"{where}.{k}={v!r} not in {sorted(enum)}")
                ok = False
            return n

        def seconds(k):
            nonlocal ok
            v = a[k]
            if v is None:
                return None
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                errs.append(f"{where}.{k} must be a number of seconds or null, got {v!r}")
                ok = False
                return None
            if not -time_tolerance <= v <= duration + time_tolerance:
                errs.append(f"{where}.{k}={v} outside the video [0, {duration:.2f}] s")
                ok = False
                return None
            return float(min(max(v, 0.0), duration))

        aid = text("id")
        if aid is not None:
            if aid in seen_ids:
                errs.append(f"{where}.id {aid!r} is not unique")
                ok = False
            seen_ids.add(aid)
        act, desc, arm = text("action", vocab), text("description"), text("active_arm", set(ARMS))
        obj_name, change, result = text("manipulated_object"), text("expected_object_state_change"), \
            text("observed_result", set(RESULTS))
        inter = a["interacting_objects"]
        if not isinstance(inter, list) or not all(isinstance(s, str) and s.strip() for s in inter):
            errs.append(f"{where}.interacting_objects must be a list of non-empty strings")
            ok = False
        t0, t1 = seconds("approx_start_time"), seconds("approx_end_time")
        if t0 is not None and t1 is not None and t0 > t1:
            errs.append(f"{where}: approx_start_time {t0} > approx_end_time {t1}")
            ok = False
        if ok:
            ev_ = a.get("evidence")
            out.append(CoarseAction(aid, act, desc, arm, obj_name, [s.strip() for s in inter], t0, t1, change, result,
                                    ev_.strip() if isinstance(ev_, str) and ev_.strip() else None))
    starts = [(a.id, a.approx_start_time) for a in out if a.approx_start_time is not None]
    for (ia, ta), (ib, tb) in zip(starts, starts[1:]):
        if tb < ta:
            errs.append(f"actions not in chronological order: {ib} starts at {tb} before {ia} at {ta}")
    if errs:
        raise SegmentationValidationError(errs)
    return CoarseSegmentation(instruction, out, warns, extra)


# ---------------------------------------------------------------------------------------------- backends

def _jpeg_data_url(img: np.ndarray, quality: int) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


class OpenAICompatBackend:
    """VLM served by vLLM's OpenAI-compatible API (Cosmos 3 Reasoner, Qwen3-VL), or a hosted one (DeepSeek: key from
    the environment variable api_key_env, never from a config file). Frames mode sends one image per frame: the
    server needs an image limit >= the frame count (vLLM --limit-mm-per-prompt)."""

    supports = ("frames", "video")

    def __init__(self, name: str = "vllm", base_url: str = "http://localhost:8000/v1", model: Optional[str] = None,
                 temperature: float = 0.0, top_p: float = 1.0, repetition_penalty: float = 1.0, max_tokens: int = 4096,
                 seed: int = 0, timeout: float = 600, jpeg_quality: int = 90,
                 extra_body: Optional[Dict[str, Any]] = None, api_key_env: Optional[str] = None,
                 supports: Sequence[str] = ("frames", "video")):
        self.name, self.base_url, self.model, self.timeout, self.jpeg_quality = name, base_url, model, timeout, jpeg_quality
        self.api_key_env, self.supports = api_key_env, tuple(supports)
        self.gen = {"temperature": temperature, "top_p": top_p, "repetition_penalty": repetition_penalty,
                    "max_tokens": max_tokens, "seed": seed, **(extra_body or {})}

    def _content(self, parts):
        out = []
        for kind, v in parts:
            if kind == "text":
                out.append({"type": "text", "text": v})
            elif kind == "image":
                out.append({"type": "image_url", "image_url": {"url": _jpeg_data_url(v, self.jpeg_quality)}})
            elif kind == "video":
                with open(v, "rb") as f:
                    out.append({"type": "video_url",
                                "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(f.read()).decode()}})
            else:
                raise ValueError(kind)
        return out

    def payload(self, turns: List[Turn]) -> Dict[str, Any]:
        msgs = [{"role": t["role"], "content": self._content(t["parts"])} for t in turns]
        return {"messages": msgs, **self.gen}

    def generate(self, turns: List[Turn]) -> Tuple[str, Dict[str, Any]]:
        from .vlm_client import post, served_model
        key = None
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(f"{self.name}: set the API key in ${self.api_key_env}")
        if self.model is None:
            self.model = served_model(self.base_url)
        rep = post(self.base_url, {"model": self.model, **self.payload(turns)}, self.timeout, api_key=key)
        ch = rep["choices"][0]
        return ch["message"]["content"] or "", {"finish_reason": ch.get("finish_reason"), "usage": rep.get("usage")}

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": "openai_compatible", "base_url": self.base_url, "model": self.model,
                "generation": dict(self.gen)}


class Qwen3VLBackend:
    """Qwen3-VL through transformers, reusing grounding.Qwen3VLGrounder's loading (local files only:
    the checkpoint must already be in the HF cache). Frames mode only."""

    supports = ("frames",)

    def __init__(self, name: str = "qwen3vl", model_id: str = "Qwen/Qwen3-VL-4B-Instruct", device: str = "cuda:1",
                 dtype: str = "bfloat16", max_new_tokens: int = 2048, do_sample: bool = False):
        self.name, self.model_id, self.device, self.dtype = name, model_id, device, dtype
        self.max_new_tokens, self.do_sample = max_new_tokens, do_sample
        self._vlm = None

    def generate(self, turns: List[Turn]) -> Tuple[str, Dict[str, Any]]:
        from PIL import Image
        if self._vlm is None:
            from .grounding import Qwen3VLGrounder
            self._vlm = Qwen3VLGrounder(self.model_id, device=self.device, dtype=self.dtype,
                                        max_new_tokens=self.max_new_tokens)
        msgs = []
        for t in turns:
            content = []
            for kind, v in t["parts"]:
                if kind == "text":
                    content.append({"type": "text", "text": v})
                elif kind == "image":
                    content.append({"type": "image", "image": Image.fromarray(v)})
                else:
                    raise NotImplementedError(f"{self.name}: {kind} parts are not supported (use input_mode=frames)")
            msgs.append({"role": t["role"], "content": content})
        text = self._vlm.generate(msgs, do_sample=self.do_sample)
        return text, {"finish_reason": None, "usage": None}

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": "transformers_local", "model": self.model_id, "device": self.device,
                "dtype": self.dtype, "generation": {"max_new_tokens": self.max_new_tokens, "do_sample": self.do_sample}}


class CallableBackend:
    """Wraps ``fn(turns) -> str``: mocked responses in tests."""

    def __init__(self, fn: Callable[[List[Turn]], str], name: str = "mock", supports=("frames", "video")):
        self.fn, self.name, self.supports = fn, name, tuple(supports)

    def generate(self, turns):
        return self.fn(turns), {"finish_reason": None, "usage": None}

    def describe(self):
        return {"name": self.name, "kind": "callable"}


# Cosmos 3 defaults follow scripts/phase_split/cosmos_phase_split.py (greedy can loop in long <think> output).
BACKENDS: Dict[str, Callable[..., Any]] = {
    "cosmos3": lambda **kw: OpenAICompatBackend(**{"name": "cosmos3", "temperature": 0.6, "top_p": 0.95,
                                                   "repetition_penalty": 1.05, **kw}),
    "vllm": lambda **kw: OpenAICompatBackend(**{"name": "vllm", **kw}),
    # Qwen3.8 (Qwen3.5 architecture) model-card instruct sampling; thinking off so the answer is the JSON
    "qwen38": lambda **kw: OpenAICompatBackend(**{
        "name": "qwen38", "temperature": 0.7, "top_p": 0.8, "max_tokens": 8192,
        **kw, "extra_body": {"top_k": 20, "presence_penalty": 1.5,
                             "chat_template_kwargs": {"enable_thinking": False}, **(kw.get("extra_body") or {})}}),
    "qwen3vl": lambda **kw: Qwen3VLBackend(**kw),
    # hosted DeepSeek V4.1-Flash (text + images, no video input): key in $DEEPSEEK_API_KEY
    "deepseek": lambda **kw: OpenAICompatBackend(**{"name": "deepseek", "base_url": "https://api.deepseek.com/v1",
                                                    "model": "deepseek-flash", "api_key_env": "DEEPSEEK_API_KEY",
                                                    "supports": ("frames",), **kw}),
}


def make_backend(name: str, **kwargs):
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; available: {sorted(BACKENDS)}")
    return BACKENDS[name](**kwargs)


# ---------------------------------------------------------------------------------------------- main entry

class SegmentationFailed(RuntimeError):
    def __init__(self, msg: str, record: Dict[str, Any]):
        super().__init__(msg)
        self.record = record


def default_output_path(video_path: str) -> str:
    return os.path.splitext(video_path)[0] + ".coarse_actions.json"


def _nearest_frame(ts: np.ndarray, t: Optional[float]) -> Optional[int]:
    return None if t is None else int(np.argmin(np.abs(ts - t)))


def segment_video(video_path: str, instruction: str, backend: Union[str, Any] = "cosmos3", *,
                  input_mode: str = "frames", sample_fps: Optional[float] = 2.0, max_frames: int = 48,
                  max_side: Optional[int] = 640, retries: int = 1, actions: Sequence[str] = DEFAULT_ACTIONS,
                  time_tolerance: float = 0.25, video_reader: str = "auto",
                  backend_options: Optional[Dict[str, Any]] = None, prompt_version: str = "coarse_v1",
                  context: Optional[str] = None, arm: Optional[str] = None) -> Dict[str, Any]:
    """Coarse actions of one demonstration video, validated. Returns
    ``{"task_instruction", "coarse_actions", "metadata"}``; raises SegmentationFailed (with the attempts in
    ``.record``) when no attempt validates. ``retries`` extra attempts reuse the conversation plus a
    format-correction message."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    be = make_backend(backend, **(backend_options or {})) if isinstance(backend, str) else backend
    if input_mode not in getattr(be, "supports", ("frames",)):
        raise NotImplementedError(f"backend {be.name!r} does not support input_mode={input_mode!r}")
    info = probe_video(video_path, video_reader)
    if input_mode == "frames":
        idx = sample_indices(info.timestamps, sample_fps, max_frames)
        frames, times = read_frames(info, idx, max_side), info.timestamps[idx]
        sampling = {"input_mode": "frames", "sample_fps": sample_fps, "max_frames": max_frames, "max_side": max_side,
                    "frame_indices": idx.tolist(), "frame_times_s": [round(float(t), 4) for t in times],
                    "frame_size": list(frames[0].shape[1::-1])}
    else:
        idx, frames, times = np.array([], int), [], []
        sampling = {"input_mode": "video", "note": "original file sent; frame sampling done by the server"}
    prompt = build_prompt(instruction, info.duration, input_mode, len(idx), actions, prompt_version, context, arm)
    turns = [first_turn(prompt, input_mode, frames, times, video_path)]
    log.info("segment %s | backend %s | prompt %s | %s", video_path, be.name, prompt_version,
             {k: v for k, v in sampling.items() if k not in ("frame_indices", "frame_times_s")})

    attempts: List[Dict[str, Any]] = []
    result = None
    for k in range(1 + max(0, int(retries))):
        t0 = time.time()
        text, meta = be.generate(turns)
        att = {"attempt": k, "latency_s": round(time.time() - t0, 3), "raw_text": text, **meta}
        parsed = extract_json(text)
        try:
            if parsed is None:
                raise SegmentationValidationError(["no JSON object found in the answer"])
            result = validate_segmentation(parsed, instruction, info.duration, actions, time_tolerance)
            att["errors"] = []
        except SegmentationValidationError as e:
            att["errors"] = e.errors
        attempts.append(att)
        log.info("attempt %d: %.2f s, finish %s, %d validation errors", k, att["latency_s"], meta.get("finish_reason"),
                 len(att["errors"]))
        if result is not None:
            break
        turns = turns + [{"role": "assistant", "parts": [("text", text)]},
                         {"role": "user", "parts": [("text", CORRECTION_TEMPLATE.format(
                             errors="\n".join(f"- {e}" for e in att["errors"][:20])))]}]

    metadata = {"stage": "coarse", "prompt_version": prompt_version, "prompt": prompt, "context": context,
                "backend": be.describe(), "video": info.meta(), "sampling": sampling,
                "time_convention": "seconds on the video container timebase, relative to the first frame PTS",
                "action_vocabulary": list(actions), "time_tolerance_s": time_tolerance,
                "attempts": attempts, "created_unix": round(time.time(), 3)}
    if result is None:
        raise SegmentationFailed(f"no valid answer after {len(attempts)} attempt(s): {attempts[-1]['errors'][:3]}",
                                 {"task_instruction": instruction, "coarse_actions": None, "metadata": metadata})
    metadata["warnings"] = result.warnings
    out = result.to_dict()
    if arm is not None:  # per-arm query: the arm is the one whose video was sent
        for a in out["coarse_actions"]:
            if a["active_arm"] != arm:
                a["model_active_arm"] = a["active_arm"]
                metadata["warnings"].append(f"{a['id']}: model wrote active_arm={a['active_arm']!r}; set to {arm!r}")
            a["active_arm"] = arm
        metadata["arm"] = arm
    for a in out["coarse_actions"]:  # nearest real frame to each time (derived, for Stage 2)
        a["approx_start_frame"] = _nearest_frame(info.timestamps, a["approx_start_time"])
        a["approx_end_frame"] = _nearest_frame(info.timestamps, a["approx_end_time"])
    out["metadata"] = metadata
    return out


# ---------------------------------------------------------------------------------------------- clips

CLIP_CODECS = {  # codec -> (container extension, ffmpeg encoder arguments)
    # H.264/mp4 (moov atom first) is what VS Code's media preview plays here; VP9/WebM is kept for browsers
    "h264": (".mp4", ["-c:v", "libx264", "-preset", "veryfast", "-movflags", "+faststart"]),
    "vp9": (".webm", ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "32", "-deadline", "realtime", "-cpu-used", "8"]),
}


class _ClipWriter:
    """ffmpeg (``codec`` in CLIP_CODECS) when available; else OpenCV H.264 (avc1) / VP9 by extension, else OpenCV
    mp4v (MPEG-4 Part 2, which VS Code cannot play). ``self.codec`` records what was written."""

    def __init__(self, path: str, fps: float, size: Tuple[int, int], ffmpeg: Optional[str], codec: str = "h264"):
        self.path, self.proc, self.cv = path, None, None
        w, h = size
        if ffmpeg:
            import subprocess
            self.codec = codec
            self.proc = subprocess.Popen(
                [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                 "-r", f"{fps:.6f}", "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", *CLIP_CODECS[codec][1],
                 "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
            return
        import cv2
        for fourcc, name in (("avc1", "h264"), ("VP90", "vp9"), ("mp4v", "mp4v")):
            if name != "mp4v" and (name == "vp9") != path.endswith(".webm"):
                continue
            if name == "mp4v" and path.endswith(".webm"):
                path = self.path = path[:-5] + ".mp4"
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
            if self.cv.isOpened():
                self.codec = name
                return
        raise RuntimeError(f"cannot open {path} for writing (no ffmpeg, OpenCV has no VP9 / mp4v writer)")

    def write(self, rgb: np.ndarray):
        if self.proc:
            self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        else:
            import cv2
            self.cv.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed for {self.path}")
        else:
            self.cv.release()


def shutil_which_ffmpeg() -> Optional[str]:
    """ffmpeg on PATH, else the one installed next to the running Python (conda env bin/)."""
    import shutil
    import sys
    return shutil.which("ffmpeg") or shutil.which("ffmpeg", path=os.path.dirname(sys.executable))


def _label(img: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    """Text in a black band stacked above the frame, so it never covers the video."""
    import cv2
    scale = min(max(0.35, img.shape[1] / 900), 0.8)
    lh = int(22 * scale / 0.5)
    band = np.zeros((lh * len(lines) + 6, img.shape[1], 3), np.uint8)
    for k, s in enumerate(lines):
        cv2.putText(band, s, (4, lh * (k + 1) - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([band, img], 0)


def write_action_clips(result: Dict[str, Any], video_path: str, out_dir: str, label: bool = True,
                       ffmpeg: Optional[str] = "auto", video_reader: str = "auto", codec: str = "h264") -> Dict[str, Any]:
    """One clip (H.264 mp4 by default, ``codec``) per coarse action: the original frames whose real timestamps lie in [start, end], at the
    video's own frame rate (1 / median frame interval), so a clip plays at the demo's speed. Overlapping
    actions share frames; actions with an unknown start or end are listed as skipped, not guessed.
    With ``label``, a text band above each frame shows the action id/name/arm/object, its interval and the frame's time.
    Writes ``index.json`` in ``out_dir`` and returns it."""
    info = probe_video(video_path, video_reader)
    ff = shutil_which_ffmpeg() if ffmpeg == "auto" else ffmpeg
    fps = 1.0 / float(np.median(np.diff(info.timestamps))) if info.num_frames > 1 else 1.0
    os.makedirs(out_dir, exist_ok=True)
    old_index = os.path.join(out_dir, "index.json")
    if os.path.exists(old_index):  # drop the clips of a previous run (only the ones its index lists)
        with open(old_index) as f:
            for c in json.load(f).get("clips", []):
                if c.get("clip") and os.path.exists(os.path.join(out_dir, c["clip"])):
                    os.remove(os.path.join(out_dir, c["clip"]))
    jobs, entries = [], []
    for a in result["coarse_actions"]:
        e = {"id": a["id"], "action": a["action"], "active_arm": a["active_arm"],
             "manipulated_object": a["manipulated_object"],
             "approx_start_time": a["approx_start_time"], "approx_end_time": a["approx_end_time"]}
        t0, t1 = a["approx_start_time"], a["approx_end_time"]
        if t0 is None or t1 is None:
            entries.append({**e, "clip": None, "skipped": "start or end time unknown"})
            continue
        idx = np.flatnonzero((info.timestamps >= t0 - 1e-6) & (info.timestamps <= t1 + 1e-6))
        if len(idx) == 0:  # interval shorter than a frame: nearest frame
            idx = np.array([int(np.argmin(np.abs(info.timestamps - 0.5 * (t0 + t1))))])
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{a['id']}_{a['action']}_{a['manipulated_object']}") + CLIP_CODECS[codec][0]
        e.update({"clip": name, "first_frame": int(idx[0]), "last_frame": int(idx[-1]), "num_frames": len(idx),
                  "first_frame_time_s": round(float(info.timestamps[idx[0]]), 4),
                  "last_frame_time_s": round(float(info.timestamps[idx[-1]]), 4)})
        head = [f"{a['id']} {a['action']} | {a['active_arm']} arm | {a['manipulated_object']}",
                f"approx {t0:.2f}-{t1:.2f} s"]
        jobs.append({"lo": int(idx[0]), "hi": int(idx[-1]), "head": head, "path": os.path.join(out_dir, name),
                     "writer": None})
        entries.append(e)
    source, it = _backend_iter(video_path, "pyav" if info.timebase_source == "pyav_pts" else "opencv")
    try:
        for k, (_, _, f) in enumerate(it(video_path)):
            live = [j for j in jobs if j["lo"] <= k <= j["hi"]]
            if not live:
                if all(k > j["hi"] for j in jobs):
                    break
                continue
            import cv2
            img = f.to_ndarray(format="rgb24") if source == "pyav_pts" else cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            for j in live:
                out = _label(img, j["head"] + [f"t={info.timestamps[k]:.2f}s  frame {k}"]) if label else img
                if j["writer"] is None:
                    j["writer"] = _ClipWriter(j["path"], fps, (out.shape[1], out.shape[0]), ff, codec)
                j["writer"].write(out)
    finally:
        for j in jobs:
            if j["writer"] is not None:
                j["writer"].close()
    codecs = set()
    for j, e in zip(jobs, [e for e in entries if e.get("clip")]):  # a fallback writer may change the extension
        if j["writer"] is not None:
            e["clip"], e["codec"] = os.path.basename(j["writer"].path), j["writer"].codec
            codecs.add(j["writer"].codec)
    index = {"video": info.meta(), "clip_fps": round(fps, 4), "labelled": label,
             "codec": sorted(codecs), "ffmpeg": ff, "task_instruction": result.get("task_instruction"), "clips": entries}
    save_json(index, os.path.join(out_dir, "index.json"))
    return index


def segment_video_per_arm(arm_videos: Dict[str, str], instruction: str, backend: Union[str, Any] = "qwen38", *,
                          contexts: Optional[Dict[str, str]] = None, **options) -> Dict[str, Any]:
    """One coarse_v2_arm query per arm (``arm_videos[arm]`` = fixed view + that arm's wrist view, same frame
    timeline for every arm). Actions are merged in time order and renumbered; each arm's timeline, discrepancies and
    metadata are kept under ``per_arm``. Raises SegmentationFailed if any arm fails (record holds both)."""
    be = make_backend(backend, **(options.pop("backend_options", None) or {})) if isinstance(backend, str) else backend
    options["prompt_version"] = "coarse_v2_arm"
    per, failed = {}, {}
    for arm, path in arm_videos.items():
        try:
            per[arm] = segment_video(path, instruction, be, context=(contexts or {}).get(arm), arm=arm, **options)
        except SegmentationFailed as e:
            failed[arm] = e.record
    if failed:
        raise SegmentationFailed(f"per-arm segmentation failed for {sorted(failed)}",
                                 {"task_instruction": instruction, "coarse_actions": None,
                                  "metadata": {"per_arm": {**{a: r["metadata"] for a, r in per.items()},
                                                           **{a: r["metadata"] for a, r in failed.items()}}}})
    acts = [dict(a, stage1_arm_query=arm, stage1_id=a["id"]) for arm, r in per.items() for a in r["coarse_actions"]]
    acts.sort(key=lambda a: (a["approx_start_time"] if a["approx_start_time"] is not None else float("inf"),
                             a["active_arm"]))
    for k, a in enumerate(acts, 1):
        a["id"] = f"A{k}"
    first = next(iter(per.values()))["metadata"]
    meta = {"stage": "coarse", "prompt_version": "coarse_v2_arm", "backend": first["backend"],
            "video": first["video"], "arm_videos": {a: os.path.abspath(p) for a, p in arm_videos.items()},
            "contexts": contexts or {}, "context": None,
            "per_arm": {a: r["metadata"] for a, r in per.items()}, "created_unix": round(time.time(), 3)}
    return {"task_instruction": instruction, "coarse_actions": acts,
            "timeline": {a: r.get("timeline") for a, r in per.items()},
            "instruction_discrepancies": [f"[{a} arm] {d}" for a, r in per.items()
                                          for d in r.get("instruction_discrepancies") or []],
            "metadata": meta}


def save_json(obj: Dict[str, Any], path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)
    return path

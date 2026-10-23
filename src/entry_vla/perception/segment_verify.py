"""Stage 3: video-language verification of event-refined segments (method: docs/event_base_segment.md, section 11).

Every segment to verify is an (arm, action, object, frame interval) claim: a Stage 1 action refined by Stage 2, a
Stage 1 action Stage 2 could not place, or a Stage 2 interaction no Stage 1 action explains. For each, the VLM sees
only the clip frames (timestamped, same camera context as Stage 1) and answers three kinds of question:

1. describe: what each arm does in the clip, with no claim shown (no leading question);
2. claim: is "The <arm> arm <action> the <object>." shown? yes / no / unclear;
3. controls: the same question for false claims built from the same clip: the contrasting action (pick_up <-> place),
   and the other arm when Stage 2 shows that arm doing no similar action in the window.

Per-arm mode (``video`` and ``context`` given per arm, as for Stage 1 coarse_v2_arm): each question about an arm is
asked on that arm's own video (fixed view + its wrist camera) about "the arm carrying the WRIST camera", so the model
never has to say which arm is left or right; the wrong-arm control asks the same claim on the other arm's video, and
the description is asked on both videos.

status: verified (claim yes, no control yes) | inconclusive (a control also yes: the answer does not depend on the
claim) | rejected (claim no) | unclear. Control answers also measure the verifier itself (false-claim rejection rate).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .video_segment import DEFAULT_ACTIONS, extract_json, probe_video, read_frames

VERIFY_VERSION = "verify_v1"

GROUP = {"pick_up": "pick", "lift": "pick", "place": "place", "hang": "place", "insert": "place", "stack": "place"}
CONTRAST = {"pick_up": "place", "lift": "place", "place": "pick_up", "hang": "pick_up", "insert": "pick_up",
            "stack": "pick_up", "push": "pick_up", "pull": "pick_up", "slide": "pick_up", "rotate": "place",
            "open": "close", "close": "open", "press": "pick_up", "pour": "place", "wipe": "pick_up",
            "flip": "place", "handover": "place"}
VERB = {"pick_up": "picks up", "place": "places down", "hang": "hangs", "insert": "inserts", "stack": "stacks",
        "lift": "lifts", "push": "pushes", "pull": "pulls", "slide": "slides", "rotate": "rotates", "open": "opens",
        "close": "closes", "press": "presses", "pour": "pours from", "wipe": "wipes with", "flip": "flips",
        "handover": "hands over"}

DESCRIBE_PROMPT = """{context}

The frames above are an excerpt, t={t0:.2f} s to t={t1:.2f} s, of a robot demonstration. Describe only what happens in these frames.
For EACH arm ("left" and "right", from the robot's point of view) give:
- "activity": the object-level action the arm performs in these frames, one of: {acts}; or "none" if it changes no object;
- "object": the object it acts on (short name, with colour or side if needed), or null;
- "holding_at_end": true if that arm's gripper holds an object in the last frame, false if not, null if you cannot tell.
Return one JSON object and nothing else:
{{"left": {{"activity": "...", "object": null, "holding_at_end": null}}, "right": {{"activity": "...", "object": null, "holding_at_end": null}}}}"""

CLAIM_PROMPT = """{context}

The frames above are an excerpt, t={t0:.2f} s to t={t1:.2f} s, of a robot demonstration.
Claim: "{claim}"
Judge the claim from these frames only. Answer "yes" only if the frames clearly show it; "no" if they show something else (for example the other arm, another object or another action); "unclear" if the frames do not show enough to decide.
Return one JSON object and nothing else: {{"verdict": "yes" | "no" | "unclear", "reason": "one sentence"}}"""


DESCRIBE_ARM_PROMPT = """{context}

The frames above are an excerpt, t={t0:.2f} s to t={t1:.2f} s, of a robot demonstration. Describe only what the arm carrying the WRIST camera does in these frames.
Give:
- "activity": the object-level action this arm performs in these frames, one of: {acts}; or "none" if it changes no object;
- "object": the object it acts on (short name, with colour or side if needed), or null;
- "holding_at_end": true if this arm's gripper holds an object in the last frame, false if not, null if you cannot tell.
Return one JSON object and nothing else: {{"activity": "...", "object": null, "holding_at_end": null}}"""


def claim_text(arm: Optional[str], action: str, obj: str) -> str:
    """arm None = per-arm mode: the arm carrying the WRIST camera."""
    verb = VERB.get(action, f"performs '{action}' on")
    who = "The arm carrying the WRIST camera" if arm is None else f"The {arm} arm"
    return f"{who} {verb} the {obj}."


# seconds of video before / after a segment, by action group: a pick clip must show the empty gripper arriving, a
# place clip the gripper leaving the released object (in a wrist view, an object between the open fingers still
# looks held)
PAD = {"pick": (1.5, 0.5), "place": (0.5, 1.5)}
PAD_DEFAULT = (0.5, 0.5)  # push, press, open, close, ...


def clip_window(times: np.ndarray, start: int, end: int, pad_s, max_frames: int) -> np.ndarray:
    """Frame indices of [start, end] padded on the real timestamps (pad_s = seconds, or (before, after)), thinned
    uniformly with both ends kept."""
    before, after = (pad_s, pad_s) if np.isscalar(pad_s) else pad_s
    lo = int(np.searchsorted(times, times[start] - before))
    hi = int(np.searchsorted(times, times[min(end, len(times) - 1)] + after, side="right")) - 1
    idx = np.arange(lo, hi + 1)
    if len(idx) > max_frames:
        idx = idx[np.unique(np.round(np.linspace(0, len(idx) - 1, max_frames)).astype(int))]
    return idx


def _turn(frames, times, text):
    parts = []
    for t, img in zip(times, frames):
        parts += [("text", f"t={t:.2f}s"), ("image", img)]
    parts.append(("text", text))
    return [{"role": "user", "parts": parts}]


def _ask(backend, frames, times, text, retries=1):
    out = []
    turns = _turn(frames, times, text)
    for _ in range(1 + retries):
        t0 = time.time()
        raw, meta = backend.generate(turns)
        js = extract_json(raw)
        out.append({"raw_text": raw, "latency_s": round(time.time() - t0, 3), **meta})
        if isinstance(js, dict):
            return js, out
        turns = turns + [{"role": "assistant", "parts": [("text", raw)]},
                         {"role": "user", "parts": [("text", "Return only the JSON object described above.")]}]
    return None, out


def _verdict(js) -> str:
    v = str((js or {}).get("verdict", "")).strip().lower()
    return v if v in ("yes", "no", "unclear") else "invalid"


def _activity(js, arm) -> Optional[str]:
    a = (js or {}).get(arm)
    if not isinstance(a, dict):
        return None
    v = str(a.get("activity", "")).strip().lower().replace(" ", "_").replace("-", "_")
    return v or None


def verify_items(items: Sequence[Dict[str, Any]], video, backend, context,
                 pad_s=None, max_frames: int = 12, max_side: Optional[int] = 960,
                 actions: Sequence[str] = DEFAULT_ACTIONS, retries: int = 1) -> Dict[str, Any]:
    """items: {"id", "source", "arm", "action", "object", "start_frame", "end_frame", "other_arm_busy": bool}.
    ``video`` / ``context``: one path / text (shared multi-view video) or a dict per arm (per-arm mode).
    ``pad_s``: None = PAD by action group, else seconds (or (before, after)) for every item.
    Returns {"items": [...], "summary": {...}} with every raw answer kept."""
    per_arm = isinstance(video, dict)
    infos = {k: probe_video(v) for k, v in (video.items() if per_arm else [(None, video)])}
    acts = ", ".join(list(actions) + ["none"])
    out = []

    def clip(view, it):
        info = infos[view]
        pad = PAD.get(GROUP.get(it["action"], ""), PAD_DEFAULT) if pad_s is None else pad_s
        idx = clip_window(info.timestamps, it["start_frame"], it["end_frame"], pad, max_frames)
        return idx, read_frames(info, idx, max_side), info.timestamps[idx]

    for it in items:
        mine, other = it["arm"], "left" if it["arm"] == "right" else "right"
        vm = mine if per_arm else None
        idx, frames, times = clip(vm, it)
        t0, t1 = float(times[0]), float(times[-1])
        ctx = context[mine] if per_arm else context
        rec = {**it, "clip_frames": idx.tolist(), "clip_t0_s": round(t0, 3), "clip_t1_s": round(t1, 3), "queries": {},
               "mode": "per_arm" if per_arm else "multiview"}
        g = GROUP.get(it["action"], it["action"])
        if per_arm:
            da = do = None
            for who in (mine, other):
                if who not in infos:
                    continue
                _, fr, tm = clip(who, it)
                js, raw = _ask(backend, fr, tm, DESCRIBE_ARM_PROMPT.format(context=context[who], t0=t0, t1=t1, acts=acts),
                               retries)
                rec["queries"][f"describe_{who}"] = {"answer": js, "attempts": raw}
                act = None
                if isinstance(js, dict) and js.get("activity"):
                    act = str(js["activity"]).strip().lower().replace(" ", "_").replace("-", "_")
                if who == mine:
                    da = act
                else:
                    do = act
        else:
            js, raw = _ask(backend, frames, times, DESCRIBE_PROMPT.format(context=ctx, t0=t0, t1=t1, acts=acts), retries)
            rec["queries"]["describe"] = {"answer": js, "attempts": raw}
            da, do = _activity(js, mine), _activity(js, other)
        rec["describe_activity"] = {mine: da, other: do}
        rec["describe_match"] = None if da is None else GROUP.get(da, da) == g
        rec["describe_arm_swap"] = bool(da is not None and GROUP.get(da, da) != g and do is not None
                                        and GROUP.get(do, do) == g)
        who_txt = None if per_arm else mine
        claims = {"claim": (vm, claim_text(who_txt, it["action"], it["object"]))}
        claims["control_action"] = (vm, claim_text(who_txt, CONTRAST.get(it["action"], "pour"), it["object"]))
        if not it.get("other_arm_busy", True) and (not per_arm or other in infos):
            claims["control_arm"] = ((other, claim_text(None, it["action"], it["object"])) if per_arm
                                     else (None, claim_text(other, it["action"], it["object"])))
        for k, (view, c) in claims.items():
            _, fr, tm = (idx, frames, times) if view == vm else clip(view, it)
            cx = context[view] if per_arm else ctx
            js, raw = _ask(backend, fr, tm, CLAIM_PROMPT.format(context=cx, t0=t0, t1=t1, claim=c), retries)
            rec["queries"][k] = {"claim": c, "video_arm": view, "answer": js, "verdict": _verdict(js), "attempts": raw}
        v = rec["queries"]["claim"]["verdict"]
        ctrl_yes = [k for k in claims if k != "claim" and rec["queries"][k]["verdict"] == "yes"]
        rec["status"] = ("rejected" if v == "no" else "unclear" if v in ("unclear", "invalid")
                         else "inconclusive" if ctrl_yes else "verified")
        rec["controls_accepted"] = ctrl_yes
        out.append(rec)
    ctrl = [r["queries"][k]["verdict"] for r in out for k in r["queries"] if k.startswith("control_")]
    summary = {"items": len(out), **{s_: sum(r["status"] == s_ for r in out)
                                     for s_ in ("verified", "inconclusive", "rejected", "unclear")},
               "controls": len(ctrl), "controls_rejected": sum(v == "no" for v in ctrl),
               "controls_accepted": sum(v == "yes" for v in ctrl),
               "describe_agree": sum(r["describe_match"] is True for r in out),
               "describe_disagree": sum(r["describe_match"] is False for r in out)}
    return {"version": VERIFY_VERSION, "mode": "per_arm" if per_arm else "multiview", "items": out, "summary": summary,
            "settings": {"pad_s": pad_s if pad_s is not None else PAD, "max_frames": max_frames, "max_side": max_side},
            "prompts": {"describe": DESCRIBE_ARM_PROMPT if per_arm else DESCRIBE_PROMPT, "claim": CLAIM_PROMPT}}

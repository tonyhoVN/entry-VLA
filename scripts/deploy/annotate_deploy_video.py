#!/usr/bin/env python
"""Overlay skills, phases and entry poses on a RoboTwin deployment video.

Inputs, written by run_robotwin_deploy.py for one episode:
  episode_<k>.json      scheduler record: per skill its stages (step at which each stage began), entry pose T_WE per arm
  episode_<k>.mp4       head | left wrist | right wrist mosaic, one frame per control step
  episode_<k>_cams.npz  per frame: control step, and per camera K (scaled to the tile) and T_WC (camera -> world, OpenCV)

Output: episode_<k>_annotated.mp4. A header names, per arm, the skill (id, name, object, library skill and demo frame of
its entry) and the phase and stage it is in: MOTION (entry / transit / settle / flush) or MANIPULATION (vla), or WAIT
(retract-wait rule), LIFT (after a pick), PARK (lift + ready pose), READY (move to the ready pose at the start), IDLE. On every tile, the entry pose of each arm's current skill is drawn as a TCP frame
(x red, y green, z blue, 6 cm), solid during the motion phase, thin during manipulation.

Frame k shows the state after control step k-1, so it is labelled with the stage that commanded step k-1 (a stage
recorded with step s first commands step s).

  python scripts/deploy/annotate_deploy_video.py --episode runs/deploy/<run>/episode_0.json
  python scripts/deploy/annotate_deploy_video.py --episode ... --dry-run     # check the inputs only
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ARMS = ("left", "right")
ARM_BGR = {"left": (255, 160, 60), "right": (60, 200, 255)}
PHASE_BGR = {"MOTION": (80, 220, 80), "MANIPULATION": (60, 120, 255), "WAIT": (200, 200, 200),
             "PARK": (200, 140, 220), "LIFT": (220, 200, 80), "READY": (200, 140, 220), "IDLE": (150, 150, 150)}
HEADER = 64


def stage_at(stages: List[Dict[str, Any]], c: int) -> Optional[str]:
    """Stage that commanded control step ``c`` (module doc), None outside the skill."""
    seen = [s for s in stages if s["step"] <= c]
    if not seen or seen[-1]["stage"] == "done":
        return None
    return seen[-1]["stage"]


def arm_status(rec: Dict[str, Any], arm: str, k: int) -> Dict[str, Any]:
    """What ``arm`` is doing in frame ``k``: {phase, stage, skill (record or None), text}."""
    c = k - 1
    for r in rec.get("skills", []):
        if arm in r["arms"]:
            st = stage_at(r.get("stages", []), c)
            if st is not None:
                phase = "MANIPULATION" if st == "vla" else "MOTION"
                return {"phase": phase, "stage": st, "skill": r}
    arms_of = {r["id"]: r["arms"] for r in rec.get("skills", [])}
    for w in rec.get("retract_waits", []):
        if arm in arms_of.get(w["node"], []) and w["from_step"] <= c < w["to_step"]:
            return {"phase": "WAIT", "stage": f"{w['node']} waits for the {'/'.join(w['for_arms'])} arm to park",
                    "skill": None}
    for p in rec.get("parks", []):
        if p["arm"] == arm and p["start_step"] <= c < p.get("end_step", 1 << 30):
            if p.get("kind") == "lift_after_grasp":
                return {"phase": "LIFT", "stage": "lift after the pick", "skill": None}
            return {"phase": "PARK", "stage": "lift + ready pose", "skill": None}
    ready = rec.get("ready_at_start") or {}
    if ready and ready["start_step"] <= c < ready["end_step"]:
        return {"phase": "READY", "stage": "move to the ready pose", "skill": None}
    return {"phase": "IDLE", "stage": "", "skill": None}


def skill_text(r: Dict[str, Any], arm: str) -> str:
    info = ((r.get("motion") or {}).get("entry") or {}).get("info") or {}
    lib = (info.get("library_skill") or {}).get(arm) or {}
    demo = f"  entry=demo {lib['id']} f{lib['frame']}" if lib.get("frame") is not None else ""
    tgt = f" -> {r['target']}" if r.get("target") else ""
    return f"{r['id']} {r['skill']} {r['object']}{tgt} [{r.get('library_skill') or '-'}]{demo}"


def entry_T(r: Dict[str, Any], arm: str) -> Optional[np.ndarray]:
    T = (((r.get("motion") or {}).get("entry") or {}).get("T_WE") or {}).get(arm)
    return None if T is None else np.asarray(T, np.float64)


def project(K: np.ndarray, T_WC: np.ndarray, p_W: np.ndarray) -> Optional[Tuple[int, int]]:
    p_C = np.linalg.inv(T_WC) @ np.r_[p_W, 1.0]
    if p_C[2] <= 1e-3:
        return None
    uv = K @ (p_C[:3] / p_C[2])
    return int(round(uv[0])), int(round(uv[1]))


def draw_pose(img, K, T_WC, T_WE, arm, x0, w, h, thick, label):
    """Draw the TCP frame T_WE on the tile at columns [x0, x0 + w), clipped to that tile."""
    import cv2
    o = project(K, T_WC, T_WE[:3, 3])
    if o is None or not (-w < o[0] < 2 * w and -h < o[1] < 2 * h):
        return
    tile = img[HEADER:, x0:x0 + w].copy()
    for i, col in enumerate(((0, 0, 255), (0, 200, 0), (255, 0, 0))):
        e = project(K, T_WC, T_WE[:3, 3] + 0.06 * T_WE[:3, i])
        if e is not None:
            cv2.line(tile, o, e, col, thick, cv2.LINE_AA)
    cv2.circle(tile, o, 4 if thick > 1 else 3, ARM_BGR[arm], -1, cv2.LINE_AA)
    if label:
        cv2.putText(tile, label, (o[0] + 6, o[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ARM_BGR[arm], 1, cv2.LINE_AA)
    img[HEADER:, x0:x0 + w] = tile


def annotate(rec: Dict[str, Any], video_in: str, cams_npz: str, video_out: str) -> int:
    import cv2
    meta = np.load(cams_npz)
    cams = [str(c) for c in meta["cameras"]]
    steps = meta["step"]
    cap = cv2.VideoCapture(video_in)
    fps = cap.get(cv2.CAP_PROP_FPS) or 16.0
    w_all, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = w_all // len(cams)
    out = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w_all, h + HEADER))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= len(steps):
            raise ValueError(f"{video_in} has more frames than {cams_npz} ({len(steps)})")
        k = int(steps[i])
        img = np.zeros((h + HEADER, w_all, 3), np.uint8)
        img[HEADER:] = frame
        for row, arm in enumerate(ARMS):
            s = arm_status(rec, arm, k)
            y = 18 + 22 * row
            cv2.putText(img, f"{arm[0].upper()}", (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ARM_BGR[arm], 2, cv2.LINE_AA)
            tag = s["phase"] + (f": {s['stage']}" if s["stage"] and s["skill"] is not None else "")
            cv2.putText(img, tag, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, PHASE_BGR[s["phase"]], 1, cv2.LINE_AA)
            txt = skill_text(s["skill"], arm) if s["skill"] is not None else s["stage"]
            cv2.putText(img, txt, (205, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
            if s["skill"] is None or (T := entry_T(s["skill"], arm)) is None:
                continue
            thick = 2 if s["phase"] == "MOTION" else 1
            for j, c in enumerate(cams):
                draw_pose(img, meta[f"K/{c}"][i], meta[f"T_WC/{c}"][i], T, arm, j * w, w, h, thick,
                          f"{arm[0].upper()} entry" if thick > 1 else "")
        cv2.putText(img, f"step {k}", (w_all - 80, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        out.write(img)
        i += 1
    cap.release()
    out.release()
    return i


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True, help="episode_<k>.json; the .mp4 and _cams.npz sit next to it")
    ap.add_argument("--out", default=None, help="default: episode_<k>_annotated.mp4 next to the input")
    ap.add_argument("--dry-run", action="store_true", help="check that the inputs exist and agree; write nothing")
    a = ap.parse_args()
    base = os.path.splitext(a.episode)[0]
    video, cams = base + ".mp4", base + "_cams.npz"
    missing = [p for p in (a.episode, video, cams) if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    with open(a.episode) as fh:
        rec = json.load(fh)
    if a.dry_run:
        n = len(np.load(cams)["step"])
        print(f"dry run: {len(rec.get('skills', []))} skills, {n} frames of camera metadata; nothing written")
        return
    out = a.out or base + "_annotated.mp4"
    print(f"{annotate(rec, video, cams, out)} frames -> {out}")


if __name__ == "__main__":
    main()

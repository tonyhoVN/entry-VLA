#!/usr/bin/env python3
"""Observation-only Stage 2 signals for one RoboTwin episode: contact estimated the way a real robot could, from the
wrist (hand-eye) depth camera and the gripper state, with no simulator contacts, object poses or object identities.

Inputs (one replay folder of scripts/robotwin/replay_object_states.py --wrist-depth):
  wrist_depth.npz   depth/<arm> (T, H, W) uint16 mm, K/<arm>, T_WC/<arm>
  states.npz        only proprioception is read: tcp_pose/<arm>, finger_qpos/<arm> (gripper width), gripper_cmd/<arm>,
                    and, once, the hand and finger link poses at frame 0 for the gripper axes in the TCP frame
                    (approach: hand -> TCP; closing: between the fingers; side: their cross product, signed towards
                    the camera), which a real robot takes from the gripper geometry
The camera-to-TCP transform T_EC is taken from frame 0 and held fixed (a hand-eye calibration on a real robot).
The camera sits behind and to one side of the fingers, so the space between the finger pads is outside its view: it
sees the side of the gripper's mid-plane facing it (e.g. the cap of a bottle held lower down).

Per arm and frame:
  ROI       a vertical strip through the image centre (the gripper's mid-plane: the space between the fingers and
            straight ahead of them), roi_half_width_px wide, rows roi_rows (fractions of the height)
  points    ROI pixels back-projected into the TCP frame; kept inside the slab around the gripper's mid-plane
            (|closing coordinate| below half the measured finger opening minus finger_margin_m, at most half_width_m:
            strictly between the fingers, so the fingers themselves never count), on the camera side up to
            side_max_m, and at most behind_m behind the TCP plane
  gap       how far the gripper must still advance before the nearest kept point is level with the fingertips:
            max(0, min_i a_i - tip_m), a_i = coordinate along the approach axis (0 = TCP plane, between the pads).
            NaN (unobserved) when no point is kept: an empty slab does not show that nothing is near (a low grasp, an
            object beside the fingers), so it is no evidence either way
  grasp     gripper state, as a real gripper reports it: commanded closed (gripper_cmd < cmd_closed) but stalled
            (opening changes < stall_eps over 2 frames) wider than an empty closure (> closed_empty + empty_margin):
            something is between the fingers. These frames get contact = 1 (the camera cannot see a low grasp)
Written in the generic signal-cache format (scripts/phase_split/event_phase_split.py --signals): one anonymous object
per arm, 'unknown/<arm>' (same object_key, so handover / two-arm checks treat them as possibly the same object),
distance = gap, contact = 1 on grasp frames else NaN (Stage 2 then turns the gap into a contact probability),
object_pos = NaN.

  python scripts/phase_split/wrist_contact_signals.py \\
      --replay data/entry_process/robotwin_wrist/put_bottles_dustbin/episode_0000001 \\
      --out data/entry_process/wrist_signals/put_bottles_dustbin/episode_0000001
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path[:0] = [os.path.join(HERE, "..", "..", "src"), HERE]
from entry_vla.utils.config import load_config  # noqa: E402
from event_phase_split import DEFAULT_CONFIG, to_T  # noqa: E402

ARMS = ("left", "right")


def roi_gap(depth_mm, K, T_EC, axes, opening_m, r):
    """Gap (m) per frame for one arm. depth_mm (T, H, W); T_EC camera -> TCP (fixed); axes (3, 3) rows = approach,
    closing, side (towards the camera), unit vectors in the TCP frame; opening_m (T,) measured finger opening."""
    T, H, W = depth_mm.shape
    u0 = int(round(K[0, 2]))
    cols = slice(max(0, u0 - r["roi_half_width_px"]), min(W, u0 + r["roi_half_width_px"] + 1))
    rows = slice(int(r["roi_rows"][0] * H), int(r["roi_rows"][1] * H))
    vv, uu = np.mgrid[rows, cols]
    rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones(uu.shape)], -1).reshape(-1, 3)
    gap = np.full(T, np.nan)
    for t in range(T):
        z = depth_mm[t, rows, cols].reshape(-1) / 1000.0
        ok = z > 0
        if not ok.any():
            continue
        p = (rays[ok] * z[ok, None]) @ T_EC[:3, :3].T + T_EC[:3, 3]   # points in the TCP frame
        a, c, n = (p @ axes.T).T
        half = min(r["half_width_m"], opening_m[t] / 2 - r["finger_margin_m"])
        keep = (np.abs(c) < half) & (n >= -r["side_min_m"]) & (n <= r["side_max_m"]) & (a >= -r["behind_m"])
        if keep.sum() < r["min_points"]:
            continue
        gap[t] = max(0.0, float(np.min(a[keep])) - r["tip_m"])
    return gap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", required=True, help="replay folder with states.npz + wrist_depth.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    r, rc = cfg["wrist_depth"], cfg["robotwin"]
    if a.dry_run:
        print(json.dumps({"replay": a.replay, "out": a.out, "wrist_depth": r}, indent=1))
        return
    S = np.load(os.path.join(a.replay, "states.npz"))
    D = np.load(os.path.join(a.replay, "wrist_depth.npz"))
    J = json.load(open(os.path.join(a.replay, "states.json")))
    arrays = {"t": S["sim_time_s"]}
    calib = {}
    for arm in ARMS:
        tcp = to_T(S[f"tcp_pose/{arm}"])
        T_EC = np.linalg.inv(tcp[0]) @ D[f"T_WC/{arm}"][0]
        inv0 = np.linalg.inv(tcp[0])
        at = {n: (inv0 @ np.r_[S[f"link_pose/{arm}_fr3_{n}"][0, :3], 1.0])[:3] for n in ("hand", "leftfinger", "rightfinger")}
        approach = -at["hand"] / np.linalg.norm(at["hand"])  # hand -> TCP direction
        closing = at["leftfinger"] - at["rightfinger"]
        closing -= (closing @ approach) * approach
        closing /= np.linalg.norm(closing)
        side = np.cross(approach, closing)
        side *= np.sign(side @ T_EC[:3, 3])  # towards the camera
        axes = np.stack([approach, closing, side])
        calib[arm] = {"T_EC": np.round(T_EC, 5).tolist(), "axes_in_tcp": np.round(axes, 5).tolist()}
        arrays[f"tcp/{arm}"] = tcp
        arrays[f"aperture/{arm}"] = np.clip(S[f"finger_qpos/{arm}"].sum(1) / (2 * rc["finger_max_opening_m"]), 0, 1)
        if f"gripper_cmd/{arm}" in S.files:
            arrays[f"gripper_cmd/{arm}"] = S[f"gripper_cmd/{arm}"]
        gap = roi_gap(D[f"depth/{arm}"], D[f"K/{arm}"], T_EC, axes, S[f"finger_qpos/{arm}"].sum(1), r)
        ap_ = arrays[f"aperture/{arm}"]
        cmd = arrays.get(f"gripper_cmd/{arm}")
        stalled = np.abs(ap_ - np.r_[ap_[:2], ap_[:-2]]) < r["stall_eps"]
        grasp = (stalled & (ap_ > rc["closed_empty_aperture"] + cfg["params"]["empty_margin"])
                 & (cmd < r["cmd_closed"] if cmd is not None else ap_ < 1.0 - cfg["params"]["empty_margin"]))
        for obj_arm in ARMS:
            o = f"unknown/{obj_arm}"
            arrays[f"distance/{arm}/{o}"] = gap if obj_arm == arm else np.full(len(gap), np.nan)
            arrays[f"contact/{arm}/{o}"] = np.where(grasp & (obj_arm == arm), 1.0, np.nan)
    for obj_arm in ARMS:
        arrays[f"object_pos/unknown/{obj_arm}"] = np.full((len(arrays["t"]), 3), np.nan)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "signals.npz"), **arrays)
    meta = {"format": "entry_vla.stage2_signals/1", "source": "wrist_depth_roi", "replay": os.path.abspath(a.replay),
            "frames": len(arrays["t"]), "time": "sim time (s)", "objects": [f"unknown/{x}" for x in ARMS],
            "object_names": {f"unknown/{x}": "object" for x in ARMS},
            "closed_empty_aperture": rc["closed_empty_aperture"], "wrist_depth": r, "calibration": calib,
            "instructions": [J.get("instruction")] if J.get("instruction") else [],
            "note": "observation-only: wrist depth ROI + gripper state + TCP pose; no simulator contacts, object poses "
                    "or identities"}
    with open(os.path.join(a.out, "signals.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({"out": a.out, "frames": meta["frames"],
                      "gap_m_min": {arm: float(np.nanmin(arrays[f"distance/{arm}/unknown/{arm}"])) for arm in ARMS}}))


if __name__ == "__main__":
    main()

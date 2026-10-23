#!/usr/bin/env python3
"""Stage 2 input signals for one bimanual RLBench / DualRLBench episode, from RGB-D + simulator masks of the exo
cameras and the per-arm low-dim state (run in the peract2 env: the pickles need rlbench). Writes a generic signal
cache that scripts/phase_split/event_phase_split.py reads with --signals (any env).

Per frame t (data frame == saved demo frame; time = t * --dt, RLBench's 0.05 s step assumed):
  robot ids      mask ids that move while far (> --far) from both TCPs, or stay inside one arm's hand box whenever seen,
                 plus those that move before the task state first changes (rlbench_scene.robot_ids); objects only
                 move when a gripper is near them
  objects        other mask ids visible at frame 0 whose points move later by > --move-thresh (doors, cups, ...)
  hand(arm, t)   robot-id points inside that arm's TCP hand box
  distance       min distance hand(arm, t) <-> object points (RGB-D, point-sampled; NaN when either is unseen)
  contact        1 where the arm's finger touch force > --force-eps and that object is within --touch-near,
                 else NaN (no contact evidence: Stage 2 then falls back to the distance)
  object pos     centroid of the object's points (partial view; NaN when unseen); no rotation
  aperture       measured finger joint positions, sum / --max-opening
Mask ids are privileged simulator data: these are annotation / diagnostic signals, not deployable inputs.

  python scripts/phase_split/extract_rlbench_signals.py \\
      --episode data/raw/dual_rlbench_eval/right_pick_up_cup/all_variations/episodes/episode0 \\
      --out data/entry_process/rlbench_signals/right_pick_up_cup/episode0
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.data.peract2_raw import demo_observations, load_pickle  # noqa: E402
from entry_vla.perception.rlbench_scene import id_points, in_box, robot_ids, tcp_T  # noqa: E402

ARMS = ("left", "right")


def task_state(o):
    s = o.task_low_dim_state
    return np.asarray(s[0] if isinstance(s, tuple) else s, dtype=np.float64).reshape(-1)


def head_column(obs, arm, cam="front", stride=5):
    """Median image column fraction of the arm's TCP in camera ``cam`` (OpenCV, positive-focal normalised)."""
    from entry_vla.sim.peract2 import camera_from_misc
    us = []
    for i in range(0, len(obs), stride):
        c = camera_from_misc(cam, obs[i].misc, None, None, "rgb24_linear_buffer")
        p = getattr(obs[i], arm).gripper_pose[:3]
        x, y, z = (np.linalg.inv(c.T_WC) @ np.r_[p, 1])[:3]
        if z > 0:
            us.append((c.K[0, 0] * x / z + c.K[0, 2]) / max(1, int(round(2 * c.K[0, 2]))))
    return float(np.median(us)) if us else None


def main():
    from scipy.spatial import cKDTree
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dt", type=float, default=0.05, help="seconds per saved frame (RLBench step, assumed)")
    ap.add_argument("--move-thresh", type=float, default=0.005, help="object moved: median NN distance (m)")
    ap.add_argument("--force-eps", type=float, default=0.02, help="finger touch force threshold (N)")
    ap.add_argument("--touch-near", type=float, default=0.02, help="touch counts for objects this close (m)")
    ap.add_argument("--max-opening", type=float, default=0.08, help="sum of both finger joints when open (m)")
    ap.add_argument("--min-points", type=int, default=30)
    ap.add_argument("--far", type=float, default=0.25, help="robot link: moves while this far from both TCPs (m)")
    ap.add_argument("--lag", type=int, default=4, help="frames between the motion comparisons")
    ap.add_argument("--robot-ids", default=None,
                    help="JSON list (or file) of robot mask ids for this scene, added to the per-episode detection "
                         "(link handles are the same in every episode of one scene file)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    obs = demo_observations(load_pickle(os.path.join(a.episode, "low_dim_obs.pkl")))
    T = len(obs)
    if a.dry_run:
        print(json.dumps({"frames": T, "out": a.out}))
        return
    t0 = time.time()
    s0 = task_state(obs[0])
    moved_state = [t for t in range(T) if np.abs(task_state(obs[t]) - s0).max() > 1e-3]
    t_obj = moved_state[0] if moved_state else T
    horizon = max(1, t_obj - 1)
    rid = set(robot_ids(a.episode, obs, sorted({max(1, horizon // 3), max(1, 2 * horizon // 3), horizon})))
    P = [id_points(a.episode, obs[t], t) for t in range(T)]  # world points per mask id, 4 exo cameras
    tcps = {arm: np.array([tcp_T(getattr(o, arm)) for o in obs]) for arm in ARMS}
    rng0 = np.random.default_rng(1)
    far_moves, in_hand, seen = {}, {}, {}
    for t in range(a.lag, T, 2):
        for v, q in P[t].items():
            if len(q) < a.min_points:
                continue
            if len(q) > 2000:
                q = q[rng0.choice(len(q), 2000, replace=False)]
            seen[v] = seen.get(v, 0) + 1
            if any(in_box(q, tcps[arm][t]).mean() > 0.8 for arm in ARMS):
                in_hand[v] = in_hand.get(v, 0) + 1
            p_ = P[t - a.lag].get(v)
            if p_ is None or len(p_) < a.min_points:
                continue
            if np.median(cKDTree(p_).query(q)[0]) > a.move_thresh * 2:
                dmin = min(np.linalg.norm(q - tcps[arm][t][:3, 3], axis=1).min() for arm in ARMS)
                if dmin > a.far:
                    far_moves[v] = far_moves.get(v, 0) + 1
    rid |= {v for v, k in far_moves.items() if k >= 2}
    rid |= {v for v, k in in_hand.items() if seen.get(v, 0) >= 3 and k / seen[v] >= 0.9}
    detected = sorted(map(int, rid))
    if a.robot_ids:
        txt = open(a.robot_ids).read() if os.path.isfile(a.robot_ids) else a.robot_ids
        rid |= set(int(v) for v in json.loads(txt))
    # objects: non-robot ids visible at frame 0 that later move
    rng = np.random.default_rng(0)
    cands = []
    for v, p0 in P[0].items():
        if v in rid or len(p0) < a.min_points:
            continue
        tree = cKDTree(p0)
        for t in range(t_obj, T, 3):
            q = P[t].get(v)
            if q is None or len(q) < a.min_points:
                continue
            if len(q) > 3000:
                q = q[rng.choice(len(q), 3000, replace=False)]
            if np.median(tree.query(q)[0]) > a.move_thresh:
                cands.append(int(v))
                break
    arrays = {"t": np.arange(T) * a.dt}
    for arm in ARMS:
        arrays[f"tcp/{arm}"] = tcps[arm]
        arrays[f"aperture/{arm}"] = np.clip([np.sum(getattr(o, arm).gripper_joint_positions) / a.max_opening
                                             for o in obs], 0, 1)
        arrays[f"touch/{arm}"] = np.array([np.linalg.norm(getattr(o, arm).gripper_touch_forces) for o in obs])
    if not cands:  # nothing visibly moves (e.g. a button travelling a few mm): finger touch sensors only
        arrays["object_pos/touch"] = np.full((T, 3), np.nan)
        for arm in ARMS:
            arrays[f"distance/{arm}/touch"] = np.full(T, np.nan)
            arrays[f"contact/{arm}/touch"] = (arrays[f"touch/{arm}"] > a.force_eps).astype(float)
    for v in cands:
        arrays[f"object_pos/{v}"] = np.array([P[t][v].mean(0) if v in P[t] and len(P[t][v]) >= a.min_points
                                              else [np.nan] * 3 for t in range(T)])
    for arm in ARMS:
        hands = []
        for t in range(T):
            pts = [p for v, p in P[t].items() if v in rid]
            pts = np.concatenate(pts) if pts else np.zeros((0, 3))
            hands.append(pts[in_box(pts, arrays[f"tcp/{arm}"][t])] if len(pts) else pts)
        for v in cands:
            d = np.full(T, np.nan)
            for t in range(T):
                q = P[t].get(v)
                if q is not None and len(q) >= a.min_points and len(hands[t]):
                    d[t] = float(cKDTree(hands[t]).query(q, k=1)[0].min())
            touch = arrays[f"touch/{arm}"] > a.force_eps
            c = np.where(touch & (d <= a.touch_near), 1.0, np.nan)
            arrays[f"distance/{arm}/{v}"], arrays[f"contact/{arm}/{v}"] = d, c
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "signals.npz"), **arrays)
    lay = os.path.join(a.episode, "duo_layout.json")
    meta = {"format": "entry_vla.stage2_signals/1", "source": "rlbench_rgbd_masks", "episode": os.path.abspath(a.episode),
            "frames": T, "dt_s": a.dt, "time": "frame * dt (RLBench step assumed)", "robot_ids": sorted(map(int, rid)),
            "robot_ids_detected": detected, "robot_ids_scene": a.robot_ids,
            "objects": [str(v) for v in cands] or ["touch"],
            "object_names": {str(v): "object" for v in cands} or {"touch": "object"},
            "task_state_change_frame": t_obj, "instructions": list(load_pickle(os.path.join(a.episode,
                                                                                          "variation_descriptions.pkl"))),
            "acting_arm": json.load(open(lay)).get("acting_arm") if os.path.exists(lay) else None,
            "front_tcp_column_fraction": {arm: head_column(obs, arm) for arm in ARMS},
            "params": {k: getattr(a, k) for k in ("dt", "move_thresh", "force_eps", "touch_near", "max_opening")},
            "object_position": "centroid of the object's visible points (partial view)",
            "note": "mask ids are privileged simulator data; annotation / diagnostics only",
            "wall_time_s": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "signals.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ("frames", "robot_ids", "objects", "task_state_change_frame",
                                           "front_tcp_column_fraction", "wall_time_s")}))


if __name__ == "__main__":
    main()

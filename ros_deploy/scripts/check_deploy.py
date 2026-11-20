#!/usr/bin/env python3
"""Bounded checks of the ROS deployment, stage by stage, without the notebook (each flag adds a stage).

  --dry-run   config only: no ROS, no models (default when no other flag is given)
  --ros       connect (activates both arms' Cartesian controllers; they hold the measured TCP), observe (cameras,
              joints, TCP), FK-vs-TF benchmark, joint motion while holding still (--hold-s), save the frame-0 RGB-D;
              commands no motion
  --motion    MoveIt plan to a small offset of the current TCP and back, each interpolated (cubic, step_dt_s) + FK
              and popped from the action queue by the Cartesian controller; gripper close / open; a few Cartesian
              targets (offsets of --cart-step-m) through the same queue; moves the robot
  --entry     one entry prediction (config entry.mode) on the live frame 0 and MoveIt planning of its candidates
              (planning only, no execution)
  --vla       entry motion and ONE policy query without a stop (run_skill with 1 query; needs the SmolVLA server);
              moves the robot

Run from the entryVLA root in a shell with ROS 2 (and the dual_arm_ws overlay) sourced, with the simulator (or
robot) and `ros2 launch prismatic_fr3_duo_moveit_config simulation.launch.py` running:
  python3 ros_deploy/scripts/check_deploy.py --config ros_deploy/config/isaac_place_mug_cardbox.yaml --ros --motion
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))     # ros_deploy/scripts
PKG = os.path.dirname(HERE)                           # ros_deploy: rosdeploy/, config/
sys.path[:0] = [PKG, os.path.join(PKG, "..", "src")]

import numpy as np  # noqa: E402

from rosdeploy.action_queue import interp_waypoints  # noqa: E402
from rosdeploy.frames import SafetyError  # noqa: E402
from rosdeploy.session import DeploySession, _jsonable, load_config  # noqa: E402


def show(title, d):
    print(f"\n== {title}\n{json.dumps(_jsonable(d), indent=1)[:4000]}", flush=True)


def hold_check(s: DeploySession, hold_s: float) -> dict:
    """Joint motion while both arms hold their target under the Cartesian controllers (active since connect):
    peak-to-peak per joint over ``hold_s`` seconds of node time. (Under the trajectory controllers, Isaac
    2026-11-06: joint 6 swung 0.12-0.16 rad after a motion, the others < 0.03.)"""
    rows, last = [], -1
    t_end = s.io.now() + hold_s
    while s.io.now() < t_end:
        j = s.io.joints
        if j.n != last:                          # one row per new /joint_states message
            rows.append(dict(zip(j.names, j.position)))
            last = j.n
        s.io.sleep(0.005)
    names = [n for n in rows[0] if "_fr3_joint" in n]
    ptp = {n: float(np.ptp([r[n] for r in rows])) for n in names}
    return {"hold_s": hold_s, "n_samples": len(rows), "ptp_rad": ptp,
            "max_ptp": max(ptp.items(), key=lambda kv: kv[1])}


def motion_check(s: DeploySession, arm: str, step_m: float, offset_m: float, hold_s: float):
    out = {"controllers": s.switch.arm_states((arm,))}
    # 1. free motion: MoveIt plan to a small offset (down/forward) of the current hand_tcp, then back; each plan is
    #    resampled (cubic, step_dt_s), turned into hand_tcp targets by FK and popped from the queue
    T0 = s.io.tcp(arm)
    T1 = T0.copy()
    T1[:3, 3] += [offset_m, 0.0, -offset_m]
    for name, T in (("moveit_offset", T1), ("moveit_back", T0)):
        r = s.moveit.plan_pose(arm, T)
        row = {"planned": r["ok"], "error_code": r["error_code"], "duration_s": r["duration_s"]}
        if r["ok"]:
            s.queue.clear(arm)
            row["queue"] = s.queue_plan(arm, r)
            try:
                row["run"] = s.wait_queue()
            except SafetyError as ex:            # the arm holds its measured pose
                row["safety_stop"] = str(ex)
            # error right when the last target was sent (tracking lag), then after settling
            row["err_at_queue_end_mm"] = float(np.linalg.norm(s.io.tcp(arm)[:3, 3] - T[:3, 3]) * 1e3)
            row["settle"] = s.settle(arm)
            row["arrival_err_mm"] = float(np.linalg.norm(s.io.tcp(arm)[:3, 3] - T[:3, 3]) * 1e3)
        out[name] = row
    # 1b. hold after motion: at start-up the arms rest exactly at their start pose, so an oscillation only shows
    #     once a joint has moved (Isaac 2026-11-06: joint 6 swung 0.12-0.16 rad after MoveIt motions)
    out["hold_after_motion"] = hold_check(s, hold_s)
    # 2. gripper through the configured backend (MoveIt named states, or franka_gripper Move on the real robot)
    for st in ("close", "open"):
        res = s.gripper(arm, st)
        s.io.sleep(1.0)                          # /joint_states lags the hand controller's success by ~0.5 s
        out[f"gripper_{st}"] = {"result": res, "opening_m": s.io.opening(arm)}
    # 3. VLA-style targets: steps of +x then back through the same queue, each reached in 5 step_dt and
    #    interpolated every control_dt, so the tracking can be read before the next one
    s.arm = arm
    T_hold = s.cart.hold(arm)
    s.io.sleep(0.5)
    path = []
    for k in list(range(1, 4)) + [2, 1, 0]:
        T = T_hold.copy()
        T[0, 3] += k * step_m
        path.append(T)
    track = []
    prev = T_hold
    for T in path:
        # move to the target over 5 step_dt (interpolated every control_dt), then read the tracking error
        poses, _, _ = interp_waypoints(prev, [T], [5 * s.step_dt], s.control_dt)
        s.queue.push(arm, poses, source="check")
        s.wait_queue()
        track.append(np.round((s.io.tcp(arm)[:3, 3] - T[:3, 3]) * 1e3, 1).tolist())
        prev = T
    s.io.sleep(2.0)
    drift = np.round((s.io.tcp(arm)[:3, 3] - path[-1][:3, 3]) * 1e3, 1).tolist()
    # a steady +z offset at a constant target points at double gravity compensation (sim + controller)
    out["cartesian"] = {"step_m": step_m, "track_err_xyz_mm_after_each": track, "hold_err_xyz_mm_after_2s": drift}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(PKG, "config", "isaac_place_mug_cardbox.yaml"))
    ap.add_argument("--out", default=None, help="session folder (default <out_root>/<timestamp>)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ros", action="store_true")
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--entry", action="store_true")
    ap.add_argument("--vla", action="store_true")
    ap.add_argument("--arm", choices=["left", "right"], default="left", help="arm of --motion")
    ap.add_argument("--cart-step-m", type=float, default=0.01, help="Cartesian test step (<= 0.03)")
    ap.add_argument("--offset-m", type=float, default=0.05, help="MoveIt test offset (<= 0.10)")
    ap.add_argument("--bench-n", type=int, default=200, help="FK-vs-TF samples (<= 2000)")
    ap.add_argument("--hold-s", type=float, default=5.0, help="--ros: joint peak-to-peak while holding (<= 30 s)")
    ap.add_argument("--skill", type=int, default=0, help="skill index of --entry / --vla")
    a = ap.parse_args()
    if not (0 < a.cart_step_m <= 0.03 and 0 < a.offset_m <= 0.10 and 1 <= a.bench_n <= 2000 and 0 < a.hold_s <= 30):
        raise SystemExit("bounds: 0 < --cart-step-m <= 0.03, 0 < --offset-m <= 0.10, 1 <= --bench-n <= 2000, "
                         "0 < --hold-s <= 30")
    cfg = load_config(a.config)
    if a.dry_run or not (a.ros or a.motion or a.entry or a.vla):
        show("dry run: config valid", {"skills": [s["id"] for s in cfg["skills"]], "entry_mode": cfg["entry"]["mode"],
                                       "cameras": list(cfg["cameras"]), "tcp_source": cfg["robot"]["tcp_source"]})
        return
    s = DeploySession(a.config, a.out)
    try:
        # the SmolVLA client is only needed (and connected at start) for --vla
        show("connect", s.connect(vla=a.vla))
        show("observe", s.observe())
        show("tcp benchmark (fk vs tf)", s.benchmark_tcp(a.arm, a.bench_n))
        show("joint hold (peak-to-peak)", s.record("hold_check", hold_check(s, a.hold_s)))
        show("frame0", s.frame0())
        if a.motion:
            show("motion", s.record("motion_check", motion_check(s, a.arm, a.cart_step_m, a.offset_m, a.hold_s)))
        if a.entry or a.vla:
            show("entry", s.predict_entry(a.skill))
            show("plan", s.plan_entry())
        if a.vla:
            show("prepare entry (interpolated path, entry frame, policy reset)", s.prepare_entry())
            show("entry motion + 1 VLA query, no stop", s.run_skill(n_calls=1))
            show("end vla", s.end_vla())
        print(f"\nrecords in {s.out}")
    finally:
        s.close()


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    # skip interpreter teardown: Humble's moveit_py segfaults when its MoveItCpp object is destroyed
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(rc)

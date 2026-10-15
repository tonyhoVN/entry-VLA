#!/usr/bin/env python3
"""Cross-embodiment rollout: a single-arm RLBench policy (pi0.5 / X-VLA server) drives the RIGHT arm of the
DualRLBench duo (two Frankas on a rail, ±45° roll mounts; src/entry_vla/sim/dual_rlbench). Run in `peract2`.

Only end-effector quantities cross the embodiment boundary: the policy sees front / overhead / wrist_right RGB
and the right TCP pose [xyz, rot6d (X-VLA layout), gripper 1=closed] in the world frame, and returns absolute
TCP targets; joints are resolved by the duo arm's own IK. No joint state is given to the policy.

  phase 1  RLBench planner moves the right arm to the entry pose (exact: the dual demo's TCP at the contact
           split frame of --contact), gripper set to the demo state there; the left arm holds its pose
  phase 2  policy closed loop (synchronous, --exec-steps waypoints per chunk, --max-queries), Jacobian IK on
           the right arm; success = the stock RLBench task condition

Wrist camera: --wrist stock (bimanual fork's default wrist camera, closest to the single-arm training view) or
d435i (the hand-eye D435i mount of configs/scene/dual_rlbench.yaml, 640x480 centre-cropped to square).

  python scripts/xvla/rollout_dual_rlbench.py --task right_close_microwave \\
      --episode data/raw/dual_rlbench_eval/right_close_microwave/all_variations/episodes/episode0 \\
      --contact <proc>/contact/contact.json --port 6012 --out runs/dual_pi05/ep0
"""

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts", "data_gen"))
sys.path.insert(0, os.path.join(REPO, "src"))
from rollout_xvla_rlbench import R_to_quat_xyzw, quat_xyzw_to_R, rot6d_xvla, rot6d_xvla_to_R  # noqa: E402

VIEWS = ["front", "overhead", "wrist_right"]      # policy order: front, overhead, wrist (as in training)


def square(img, size):
    import cv2
    h, w = img.shape[:2]
    s = min(h, w)
    img = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA) if s != size else img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="right_close_microwave")
    ap.add_argument("--episode", required=True, help="DualRLBench episode dir (low_dim_obs.pkl)")
    ap.add_argument("--contact", required=True, help="contact.json of that episode (--arm right); split_frame = entry")
    ap.add_argument("--config", default=os.path.join(REPO, "configs/scene/dual_rlbench.yaml"))
    ap.add_argument("--wrist", choices=["stock", "d435i"], default="stock")
    ap.add_argument("--port", type=int, default=6012)
    ap.add_argument("--authkey", default="entry-vla-xvla")
    ap.add_argument("--exec-steps", type=int, default=10)
    ap.add_argument("--max-queries", type=int, default=60)
    ap.add_argument("--max-ik-steps", type=int, default=20)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--video-res", default=None, metavar="WxH",
                    help="render the video from high-res copies of the cameras (e.g. 1920x1080): front main view, "
                         "overhead + wrist insets, entry marker (phase 1) and predicted path (phase 2); policy images "
                         "stay at --image-size")
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or os.path.expanduser("~/miniconda3/envs/entryproc/bin/ffmpeg"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import cv2
    from multiprocessing.connection import Client
    from pyrep.errors import ConfigurationPathError, IKError
    from rlbench.action_modes.action_mode import BimanualMoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import BimanualJointPosition
    from rlbench.action_modes.gripper_action_modes import BimanualDiscrete
    from rlbench.observation_config import CameraConfig, ObservationConfig
    from dual_rlbench_generate import load_cfg
    from entry_vla.sim.dual_rlbench.environment import make_environment
    from entry_vla.sim.dual_rlbench.tasks import get_task_class

    cfg, layout, home = load_cfg(a.config)
    demo = pickle.load(open(os.path.join(a.episode, "low_dim_obs.pkl"), "rb"))
    instruction = pickle.load(open(os.path.join(a.episode, "variation_descriptions.pkl"), "rb"))[0]
    variation = pickle.load(open(os.path.join(a.episode, "variation_number.pkl"), "rb"))
    split = json.load(open(a.contact))["split_frame"]
    entry = np.asarray(demo[split].right.gripper_pose, np.float64)
    entry_grip = float(demo[split].right.gripper_open)

    wrist_size = tuple(cfg["_wrist_spec"].resolution) if a.wrist == "d435i" else (a.image_size, a.image_size)
    oc = ObservationConfig()
    oc.set_all_low_dim(True)
    oc.camera_configs = {c: CameraConfig(image_size=wrist_size if c.startswith("wrist") else (a.image_size, a.image_size),
                                         rgb=True, depth=False, point_cloud=False, mask=False) for c in VIEWS}
    env = make_environment(BimanualMoveArmThenGripper(BimanualJointPosition(), BimanualDiscrete()), oc, layout, home,
                           headless=True, wrist_camera=cfg["_wrist_spec"] if a.wrist == "d435i" else None)
    env.launch()
    rec = {"task": a.task, "episode": os.path.abspath(a.episode), "instruction": instruction, "wrist": a.wrist,
           "entry_frame": split, "entry_source": "dual demo right TCP at the contact split frame (exact)",
           "embodiment": "DualRLBench prismatic_fr3_duo, right arm; policy trained on single-arm RLBench Panda",
           "views": VIEWS}
    p = None
    try:
        task_env = env.get_task(get_task_class(a.task))
        task_env.set_variation(variation)
        task_env.reset_to_demo(demo)
        scene = task_env._scene
        arm, grip = scene.robot.right_arm, scene.robot.right_gripper
        arm.set_control_loop_enabled(True)
        state = {"success": False, "step": 0, "phase": "phase 1: motion planning", "marker": entry, "path": None}
        vcams = None
        if a.video_res:
            from pyrep.objects.vision_sensor import VisionSensor
            vw, vh = (int(x) for x in a.video_res.lower().split("x"))
            vcams = {}
            for v, res in (("front", (vw, vh)), ("overhead", (vh // 3, vh // 3)), ("wrist_right", (vh // 3, vh // 3))):
                src = VisionSensor(f"cam_{v}")
                cam = src.copy()
                cam.set_parent(src, keep_in_place=True)
                cam.set_resolution(list(res))
                cam.set_explicit_handling(1)
                vcams[v] = cam
            rec["video"] = {"res": [vw, vh], "main": "front", "insets": ["overhead", "wrist_right"]}

        def put_text(img, txt, org, scale, color=(255, 255, 255)):
            scale *= img.shape[0] / 720
            t = max(1, round(2 * img.shape[0] / 720))
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t + 4, cv2.LINE_AA)
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, t, cv2.LINE_AA)

        def project_px(cam, pts):
            P = cam.get_intrinsic_matrix() @ np.linalg.inv(cam.get_matrix())[:3]
            uvw = P @ np.vstack([np.asarray(pts, np.float64).T, np.ones(len(pts))])
            return (uvw[:2] / np.maximum(uvw[2], 1e-6)).T, uvw[2]

        def draw_pose(img, cam, pose, label, L=0.08):
            R = quat_xyzw_to_R(pose[3:7])
            uv, z = project_px(cam, np.vstack([pose[:3], pose[:3] + L * R.T]))
            if np.any(z <= 0):
                return
            uv = uv.round().astype(int)
            t = max(2, img.shape[0] // 150)
            for k, col in ((1, (255, 40, 40)), (2, (40, 220, 40)), (3, (40, 120, 255))):
                cv2.line(img, tuple(uv[0]), tuple(uv[k]), col, t, cv2.LINE_AA)
            cv2.circle(img, tuple(uv[0]), 2 * t, (255, 210, 0), -1, cv2.LINE_AA)
            if label:
                put_text(img, label, (int(uv[0][0]) + 14, int(uv[0][1]) - 14), 1.0)

        def draw_path(img, cam, pts, label):
            uv, z = project_px(cam, pts)
            uv = uv[z > 0].round().astype(np.int32)
            if len(uv) < 2:
                return
            t = max(2, img.shape[0] // 180)
            cv2.polylines(img, [uv.reshape(-1, 1, 2)], False, (0, 0, 0), t + 3, cv2.LINE_AA)
            cv2.polylines(img, [uv.reshape(-1, 1, 2)], False, (40, 230, 60), t, cv2.LINE_AA)
            for q in uv[::5]:
                cv2.circle(img, tuple(q), t + 1, (40, 230, 60), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(uv[-1]), 2 * t, (40, 230, 60), -1, cv2.LINE_AA)
            if label:
                put_text(img, "predicted path", (int(uv[-1][0]) + 12, int(uv[-1][1]) + 30), 0.9)

        def render_hd():
            out = {}
            for v, cam in vcams.items():
                cam.handle_explicitly()
                im = np.ascontiguousarray((np.clip(cam.capture_rgb(), 0, 1) * 255).astype(np.uint8))
                if state["marker"] is not None:
                    draw_pose(im, cam, state["marker"], "entry" if v == "front" else None)
                if v == "front" and state["path"] is not None:
                    draw_path(im, cam, state["path"], state.get("path_label"))
                out[v] = im
            img = out["front"]
            s_ = out["wrist_right"].shape[0]
            for i, v in enumerate(("overhead", "wrist_right")):
                y0 = int(img.shape[0] * 0.06) + i * (s_ + 8)
                img[y0:y0 + s_, img.shape[1] - s_ - 8:img.shape[1] - 8] = out[v]
                put_text(img, v.replace("_right", ""), (img.shape[1] - s_, y0 + 36), 0.9)
            return img

        def frame(obs):
            if vcams is not None:
                img = render_hd()
                put_text(img, f"{state['phase']} | step {state['step']}" + (" | SUCCESS" if state["success"] else ""),
                         (16, int(img.shape[0] * 0.045)), 1.1,
                         (60, 140, 255) if "1" in state["phase"] else (255, 210, 0))
                put_text(img, instruction + " (dual-arm FR3, right arm; single-arm policy)",
                         (16, img.shape[0] - 24), 1.1)
                return img
            tiles = [square(obs.perception_data[f"{v}_rgb"], a.image_size) for v in VIEWS]
            img = np.ascontiguousarray(np.hstack(tiles))
            img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            for txt, y, col in ((f"{state['phase']} | step {state['step']}" + (" | SUCCESS" if state["success"] else ""),
                                 30, (60, 140, 255) if "1" in state["phase"] else (255, 210, 0)),
                                (instruction + " (dual-arm, right)", img.shape[0] - 14, (255, 255, 255))):
                cv2.putText(img, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(img, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
            return img

        def write(img):
            nonlocal p
            if p is None:
                h, w = img.shape[:2]
                p = subprocess.Popen([a.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                      "-s", f"{w}x{h}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
                                      "-pix_fmt", "yuv420p", os.path.join(a.out, "rollout.mp4")], stdin=subprocess.PIPE)
            p.stdin.write(img.tobytes())

        def step():
            scene.step()
            state["step"] += 1
            if not state["success"]:
                state["success"] = bool(scene.task.success()[0])
            write(frame(scene.get_observation()))

        def set_gripper(open_amount):
            target = 1.0 if open_amount > 0.5 else 0.0
            if (all(x > 0.9 for x in grip.get_open_amount())) == (target == 1.0):
                return
            for _ in range(200):
                if grip.actuate(target, velocity=0.2):
                    break
                step()
            if target == 0.0:
                for g in scene.task.get_graspable_objects():
                    grip.grasp(g)
            else:
                grip.release()

        # ---- phase 1: right arm to the entry pose (left arm untouched)
        t0 = time.time()
        write(frame(scene.get_observation()))
        attempts, ok = [], False
        for name, fn in (("get_path", lambda: arm.get_path(entry[:3], quaternion=entry[3:7], trials=300)),
                         ("nonlinear", lambda: arm.get_nonlinear_path(entry[:3], quaternion=entry[3:7], trials=1000,
                                                                      max_configs=10, distance_threshold=1.5,
                                                                      max_time_ms=50, trials_per_goal=5))):
            try:
                path = fn()
                done = False
                while not done:
                    done = path.step()
                    step()
                ok = True
                attempts.append({"method": name, "ok": True})
                break
            except ConfigurationPathError as e:
                attempts.append({"method": name, "ok": False, "error": str(e)})
        set_gripper(entry_grip)
        reached = np.asarray(scene.get_observation().right.gripper_pose)
        rec["phase1"] = {"ok": ok, "attempts": attempts, "sim_steps": state["step"], "time_s": round(time.time() - t0, 1),
                         "entry_pos_error_m": float(np.linalg.norm(reached[:3] - entry[:3]))}
        print("phase 1", rec["phase1"], flush=True)

        for _ in range(a.fps):                 # hold the arrival with the entry marker for 1 s of video
            write(frame(scene.get_observation()))
        state["marker"] = None
        # ---- phase 2: policy closed loop on the right arm
        state["phase"] = "phase 2: pi0.5 (single-arm policy)"
        p1, t2 = state["step"], time.time()
        conn = Client(("localhost", a.port), authkey=a.authkey.encode())
        lat, ik_fail, queries, n_wp = [], 0, 0, 0
        try:
            while queries < a.max_queries and not state["success"]:
                obs = scene.get_observation()
                gp = np.asarray(obs.right.gripper_pose, np.float64)
                prop = np.concatenate([gp[:3], rot6d_xvla(quat_xyzw_to_R(gp[3:7])), [1.0 - float(obs.right.gripper_open)]])
                conn.send({"images": [square(obs.perception_data[f"{v}_rgb"], a.image_size) for v in VIEWS],
                           "proprio": np.concatenate([prop, np.zeros(10)]).astype(np.float32), "instruction": instruction})
                rep = conn.recv()
                state["path"] = np.asarray(rep["actions"])[:, :3]
                state["path_label"] = queries == 0
                lat.append(rep["latency_s"])
                queries += 1
                for act in np.asarray(rep["actions"])[:a.exec_steps]:
                    n_wp += 1
                    try:
                        q = arm.solve_ik_via_jacobian(act[:3].astype(np.float64),
                                                      quaternion=R_to_quat_xyzw(rot6d_xvla_to_R(act[3:9].astype(np.float64))))
                        arm.set_joint_target_positions(q)
                        prev = None
                        for _ in range(a.max_ik_steps):
                            step()
                            cur = np.asarray(arm.get_joint_positions())
                            if np.allclose(cur, q, atol=0.01) or (prev is not None and np.allclose(cur, prev, atol=0.001)):
                                break
                            prev = cur
                    except IKError:
                        ik_fail += 1
                    set_gripper(0.0 if act[9] > 0.5 else 1.0)
                    if state["success"]:
                        break
        finally:
            conn.close()
        rec["phase2"] = {"queries": queries, "waypoints_executed": n_wp, "sim_steps": state["step"] - p1,
                         "ik_failures": ik_fail, "time_s": round(time.time() - t2, 2),
                         "latency_s_median": float(np.median(lat[1:] or lat)) if lat else None}
        rec["success"] = state["success"]
        state["path"] = None
        last = frame(scene.get_observation())
        for _ in range(a.fps):
            write(last)
    finally:
        if p is not None:
            p.stdin.close()
            p.wait()
        json.dump(rec, open(os.path.join(a.out, "rollout.json"), "w"), indent=1)
        env.shutdown()
    print(json.dumps({k: rec.get(k) for k in ("success", "phase1", "phase2")}, indent=1))


if __name__ == "__main__":
    main()

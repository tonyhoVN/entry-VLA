#!/usr/bin/env python3
"""Two-phase RLBench rollout: motion planning to the entry pose, then the fine-tuned X-VLA policy
(run in the `peract2` env with a display; the policy runs in scripts/xvla/xvla_policy_server.py).

Scene: restored from a recorded demo (``Demo.random_seed`` -> ``reset_to_demo``), e.g. a seed that was
never used for training. Entry pose: --entry-json = PREDICTED candidates (entry diffusion model on frame 0,
tried in rank order, demo never used); otherwise the demo TCP pose at the contact split_frame (ORACLE).
  Phase 1  planner to the entry pose, collision-checked, executed step by step; attempts in order:
           PyRep get_path -> SBL with 10 goal configs -> via a pre-entry point back along the approach
           axis + linear -> (fallback) replay of the demo's own planned joint path to the entry frame.
           The method used is in rollout.json and the video label; gripper set to the demo state.
  Phase 2  X-VLA: query with front/overhead/wrist RGB + instruction + current TCP pose; execute the
           first --exec-steps absolute EE6D targets of each chunk with Jacobian IK (joint targets,
           stepped until reached or stalled), gripper from p(closed) > 0.5; repeat up to --max-queries.
Every simulation step is recorded (front | overhead | wrist, phase label) to <out>/rollout.mp4;
<out>/rollout.json has the success flag, phase lengths, IK failures and latencies.

  DISPLAY=:1 python scripts/xvla/rollout_xvla_rlbench.py --task close_microwave \
      --episode data/raw/rlbench_single/close_microwave/variation0/seed1001/episodes/episode0 \
      --contact data/entry_process/xvla_rollout/close_microwave/seed1001/episode0/contact/contact.json \
      --port 6010 --out runs/xvla_close_microwave/rollouts/seed1001
"""

import argparse
import json
import os
import pickle
import shutil
import subprocess
import time

import numpy as np

VIEWS = ["front", "overhead", "wrist"]


def quat_xyzw_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat_xyzw(R):
    tr = np.trace(R)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[i] = s / 4
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def rot6d_xvla(R):
    return R[:, :2].reshape(6)   # X-VLA layout (row-major R[:, :2])


def rot6d_xvla_to_R(v):
    a1, a2 = v[0:5:2], v[1:6:2]
    b1 = a1 / max(np.linalg.norm(a1), 1e-8)
    a2 = a2 - b1.dot(a2) * b1
    b2 = a2 / max(np.linalg.norm(a2), 1e-8)
    return np.stack([b1, b2, np.cross(b1, b2)], -1)


class Writer:
    def __init__(self, path, fps, ffmpeg):
        self.path, self.fps, self.ffmpeg, self.p = path, fps, ffmpeg, None

    def add(self, frame):
        if self.p is None:
            h, w = frame.shape[:2]
            self.p = subprocess.Popen([self.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                       "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
                                       "-pix_fmt", "yuv420p", self.path], stdin=subprocess.PIPE)
        self.p.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self):
        if self.p is not None:
            self.p.stdin.close()
            self.p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--episode", required=True, help="recorded demo dir (low_dim_obs.pkl, variation_*.pkl)")
    ap.add_argument("--contact", default=None, help="contact.json of that demo: split_frame = oracle entry "
                    "(used as the entry unless --entry-json; otherwise only for the error report)")
    ap.add_argument("--entry-json", default=None, help="predicted entry candidates (scripts/entry_model/predict_entry_diffusion.py)")
    ap.add_argument("--max-candidates", type=int, default=5, help="predicted candidates tried by the planner")
    ap.add_argument("--port", type=int, default=6010)
    ap.add_argument("--authkey", default="entry-vla-xvla")
    ap.add_argument("--exec-steps", type=int, default=10, help="targets executed per X-VLA chunk")
    ap.add_argument("--max-queries", type=int, default=40)
    ap.add_argument("--max-sim-steps", type=int, default=0,
                    help="episode budget in simulation steps, phase 1 (planner) included; 0 = no step limit "
                         "(then --max-queries ends the episode)")
    ap.add_argument("--skip-phase1", action="store_true",
                    help="no planner: the policy runs from the initial state (full-episode VLA baseline)")
    ap.add_argument("--policy-name", default="X-VLA (server)", help="label stored in rollout.json")
    ap.add_argument("--blend-n", type=int, default=0, metavar="N",
                    help="asynchronous blended execution: use N waypoints per chunk, query every N/2 while the robot "
                         "keeps moving, crossfade overlaps (docs/XVLA_CHUNK_BLENDING.md). 0 = synchronous --exec-steps")
    ap.add_argument("--max-ik-steps", type=int, default=20, help="sim steps per target before moving on")
    ap.add_argument("--pre-entry-offset", type=float, default=0.08, help="via point back along the approach axis (m)")
    ap.add_argument("--no-demo-path-fallback", dest="demo_path_fallback", action="store_false",
                    help="do not replay the demo's planned joint path when every planning attempt fails")
    ap.add_argument("--image-size", type=int, default=256, help="must match the training images")
    ap.add_argument("--send-tcp-history", action="store_true",
                    help="send 'tcp_history': the measured TCP after each executed waypoint since the handoff "
                         "(entry pose first, current last; last 64) for pi0.5 --state-history checkpoints")
    ap.add_argument("--send-wrist-depth", action="store_true",
                    help="also send the wrist camera's metric depth (m) as 'wrist_depth' (pi0.5 --depth server)")
    ap.add_argument("--dump-entry-request", default=None, metavar="PKL",
                    help="save the first phase-2 policy request (images, wrist depth, proprio, instruction, entry pose) "
                         "at the handoff to this pickle and stop there (no policy server; for attention maps)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--no-entry-marker", dest="entry_marker", action="store_false",
                    help="do not draw the target entry pose (axis triad overlay on --video-res frames) during phase 1; "
                         "it is always cleared before X-VLA starts")
    ap.add_argument("--video-res", default=None, metavar="WxH",
                    help="render the video from separate high-res copies of the cameras (e.g. 1280x720): front as the "
                         "main view, overhead + wrist as insets; the policy images stay at --image-size. "
                         "Default: tile the policy images")
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or os.path.expanduser("~/miniconda3/envs/entryproc/bin/ffmpeg"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import cv2
    from multiprocessing.connection import Client
    from pyrep.errors import ConfigurationPathError, IKError
    from rlbench import ObservationConfig
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import JointVelocity
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.backend.utils import task_file_to_task_class
    from rlbench.environment import Environment
    from rlbench.observation_config import CameraConfig
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_gen"))
    from chunk_blend import ChunkBlender
    from rlbench_single_generator import JointVelocityCompat, _patch_unimanual_release  # noqa: F401

    if a.entry_json is None and a.contact is None:
        raise SystemExit("give --entry-json (predicted entry) and/or --contact (oracle entry)")
    contact = json.load(open(a.contact)) if a.contact else None
    entry = contact["split_frame"] if contact else None
    if a.entry_json is None and entry is None:
        raise SystemExit("contact split has no split_frame")
    demo = pickle.load(open(os.path.join(a.episode, "low_dim_obs.pkl"), "rb"))
    variation = pickle.load(open(os.path.join(a.episode, "variation_number.pkl"), "rb"))
    instruction = pickle.load(open(os.path.join(a.episode, "variation_descriptions.pkl"), "rb"))[0]
    oracle_pose = np.asarray(demo[entry].gripper_pose, dtype=np.float64) if entry is not None else None
    if a.entry_json:
        pred = json.load(open(a.entry_json))
        candidates = [np.concatenate([c["pos_world"], c["quat_xyzw"]]) for c in pred["candidates"][:a.max_candidates]]
        entry_grip = float(pred["gripper_open"])
        entry_source = f"predicted: {pred.get('note', '')} ({os.path.abspath(a.entry_json)})"
        a.demo_path_fallback = False          # the demo path would leak the oracle entry
    else:
        candidates, entry_grip = [oracle_pose], float(demo[entry].gripper_open)
        entry_source = "demo TCP pose at contact split_frame (oracle)"
    entry_pose = candidates[0]

    _patch_unimanual_release()
    oc = ObservationConfig()
    oc.set_all_low_dim(True)
    oc.camera_configs = {c: CameraConfig(image_size=(a.image_size, a.image_size), point_cloud=False, mask=False, rgb=True,
                                         depth=(a.send_wrist_depth or bool(a.dump_entry_request)) and c == "wrist", depth_in_meters=True) for c in VIEWS}
    env = Environment(action_mode=MoveArmThenGripper(JointVelocityCompat(), Discrete()), obs_config=oc,
                      robot_setup="panda", headless=True)
    env.launch()
    writer = Writer(os.path.join(a.out, "rollout.mp4"), a.fps, a.ffmpeg)
    rec = {"task": a.task, "episode": os.path.abspath(a.episode), "instruction": instruction, "oracle_entry_frame": entry,
           "entry_source": entry_source, "views": VIEWS}
    try:
        task_env = env.get_task(task_file_to_task_class(a.task, False))
        task_env.set_variation(variation)
        task_env.reset_to_demo(demo)
        scene = task_env._scene
        robot = scene.robot
        # the generator's joint-velocity action mode disables the arm position controller; planner paths
        # and IK both drive joint POSITION targets, so enable it (as RLBench's planning/IK modes do)
        robot.arm.set_control_loop_enabled(True)
        obs0 = scene.get_observation()
        rec["restore_check"] = {"gripper_pose_diff_m": float(np.linalg.norm(obs0.gripper_pose[:3] - demo[0].gripper_pose[:3])),
                                "task_state_diff": float(np.abs(np.asarray(obs0.task_low_dim_state).ravel()[:10] -
                                                                np.asarray(demo[0].task_low_dim_state).ravel()[:10]).max())}
        state = {"phase": "phase 1: motion planning", "success": False, "step": 0}

        def budget_left():
            return a.max_sim_steps <= 0 or state["step"] < a.max_sim_steps

        vcams = None
        if a.video_res:
            from pyrep.objects.vision_sensor import VisionSensor
            vw, vh = (int(x) for x in a.video_res.lower().split("x"))
            inset = vh // 3
            vcams = {}
            for v, res in (("front", (vw, vh)), ("overhead", (inset, inset)), ("wrist", (inset, inset))):
                src = VisionSensor(f"cam_{v}")
                cam = src.copy()
                cam.set_parent(src, keep_in_place=True)    # follows the wrist
                cam.set_resolution(list(res))
                cam.set_explicit_handling(1)
                vcams[v] = cam
            rec["video"] = {"res": [vw, vh], "main": "front", "insets": ["overhead", "wrist"]}

        def put_text(img, txt, org, scale, color=(255, 255, 255)):
            # white text with a black border, sized relative to the frame height
            scale *= img.shape[0] / 720
            t = max(1, round(2 * img.shape[0] / 720))
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t + 4, cv2.LINE_AA)
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, t, cv2.LINE_AA)

        def project_px(cam, pts):
            # RLBench convention (pointcloud_from_depth_and_camera_params): pixel = K @ inv(T_WC)[:3] @ p_W
            P = cam.get_intrinsic_matrix() @ np.linalg.inv(cam.get_matrix())[:3]
            uvw = P @ np.vstack([np.asarray(pts, dtype=np.float64).T, np.ones(len(pts))])
            return (uvw[:2] / np.maximum(uvw[2], 1e-6)).T, uvw[2]

        def draw_path(img, cam, pts):
            uv, z = project_px(cam, pts)
            uv = uv[z > 0].round().astype(np.int32)
            if len(uv) < 2:
                return img
            t = max(2, img.shape[0] // 180)
            cv2.polylines(img, [uv.reshape(-1, 1, 2)], False, (0, 0, 0), t + 3, cv2.LINE_AA)
            cv2.polylines(img, [uv.reshape(-1, 1, 2)], False, (40, 230, 60), t, cv2.LINE_AA)
            for p in uv[::5]:
                cv2.circle(img, tuple(p), t + 1, (40, 230, 60), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(uv[-1]), 2 * t, (40, 230, 60), -1, cv2.LINE_AA)
            if state.get("path_label"):
                put_text(img, "predicted path", (int(uv[-1][0]) + 12, int(uv[-1][1]) + 30), 0.9)
            return img

        def draw_pose(img, cam, pose, L=0.08):
            R = quat_xyzw_to_R(pose[3:7])
            uv, z = project_px(cam, np.vstack([pose[:3], pose[:3] + L * R.T]))   # origin, x, y, z tips
            if np.any(z <= 0):
                return img
            uv = uv.round().astype(int)
            t = max(2, img.shape[0] // 150)
            for k, col in ((1, (255, 40, 40)), (2, (40, 220, 40)), (3, (40, 120, 255))):
                cv2.line(img, tuple(uv[0]), tuple(uv[k]), col, t, cv2.LINE_AA)
            cv2.circle(img, tuple(uv[0]), 2 * t, (255, 210, 0), -1, cv2.LINE_AA)
            if img.shape[0] > 400:
                put_text(img, "predicted entry", (int(uv[0][0]) + 14, int(uv[0][1]) - 14), 1.0)
            return img

        def render_hd():
            out = {}
            for v, cam in vcams.items():
                cam.handle_explicitly()
                out[v] = (np.clip(cam.capture_rgb(), 0, 1) * 255).astype(np.uint8)
                if state.get("marker") is not None:
                    out[v] = draw_pose(np.ascontiguousarray(out[v]), cam, state["marker"])
                if v == "front" and state.get("path") is not None:
                    out[v] = draw_path(np.ascontiguousarray(out[v]), cam, state["path"])
            img = out["front"].copy()
            s_ = out["wrist"].shape[0]
            for i, v in enumerate(("overhead", "wrist")):
                y0 = 40 + i * (s_ + 6)
                img[y0:y0 + s_, img.shape[1] - s_ - 6:img.shape[1] - 6] = out[v]
                put_text(img, v, (img.shape[1] - s_, y0 + 30), 0.9)
            return img

        def frame(obs):
            if vcams is not None:
                img = np.ascontiguousarray(render_hd())
            else:
                tiles = [obs.perception_data[f"{v}_rgb"] for v in VIEWS]
                img = np.ascontiguousarray(np.hstack(tiles))
                img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            txt = f"{state['phase']} | step {state['step']}" + (" | SUCCESS" if state["success"] else "")
            put_text(img, txt, (12, 36), 1.1,
                     (60, 140, 255) if state["phase"].startswith("phase 1") else (255, 210, 0))   # blue / yellow
            put_text(img, instruction, (12, img.shape[0] - 18), 1.1)
            return img

        def on_step():
            state["step"] += 1
            if not state["success"]:
                state["success"] = bool(scene.task.success()[0])
            writer.add(frame(scene.get_observation()))

        scene.register_step_callback(on_step)

        def set_gripper(open_amount):
            target = 1.0 if open_amount > 0.5 else 0.0
            if (all(x > 0.9 for x in robot.gripper.get_open_amount())) == (target == 1.0):
                return
            done = False
            for _ in range(200):
                if done:
                    break
                done = robot.gripper.actuate(target, velocity=0.2)
                scene.step()
            if target == 0.0:
                for g in scene.task.get_graspable_objects():
                    robot.gripper.grasp(g)
            else:
                robot.gripper.release()

        # ---- phase 1: motion planning to the entry pose
        t0 = time.time()
        writer.add(frame(obs0))
        def run_path(path):
            done = False
            while not done:
                done = path.step()
                scene.step()

        def plan_attempts(entry_pose):
            pos, quat = entry_pose[:3], entry_pose[3:7]
            yield "get_path (linear, else SBL)", lambda: run_path(robot.arm.get_path(pos, quaternion=quat, trials=300))
            yield "SBL, 10 goal configs", lambda: run_path(robot.arm.get_nonlinear_path(
                pos, quaternion=quat, trials=1000, max_configs=10, distance_threshold=1.5, max_time_ms=50,
                trials_per_goal=5))
            approach = quat_xyzw_to_R(quat)[:, 2]          # TCP z = approach axis
            pre = pos - a.pre_entry_offset * approach

            def via():
                run_path(robot.arm.get_nonlinear_path(pre, quaternion=quat, trials=1000, max_configs=10,
                                                      distance_threshold=1.5, max_time_ms=50, trials_per_goal=5))
                run_path(robot.arm.get_linear_path(pos, quaternion=quat))
            yield f"via pre-entry {a.pre_entry_offset:.2f} m back, then linear", via
            if a.demo_path_fallback:
                def replay():
                    for o in demo[1:entry + 1]:
                        q = np.asarray(o.joint_positions, dtype=np.float64)
                        robot.arm.set_joint_target_positions(q)
                        for _ in range(a.max_ik_steps):
                            scene.step()
                            if np.allclose(robot.arm.get_joint_positions(), q, atol=0.01):
                                break
                yield "replay of the demo's planned joint path (RLBench demo planner)", replay

        # target entry pose drawn as a 2D overlay on the video frames only (axis triad: x red, y green,
        # z = approach blue); nothing is added to the scene, and it is cleared before X-VLA starts
        def show_marker(pose):
            state["marker"] = None if (pose is None or not a.entry_marker) else np.asarray(pose, dtype=np.float64)

        if a.skip_phase1:
            rec["phase1"] = {"skipped": True, "ok": True, "sim_steps": 0, "time_s": 0.0,
                             "note": "no planner: the policy starts from the initial state"}
        else:
            plan_ok, attempts = False, []
            for ci, cand in enumerate(candidates):
                show_marker(cand)
                for name, fn in plan_attempts(cand):
                    state["phase"] = f"phase 1: motion planning [cand {ci}, {name.split(' (')[0]}]"
                    try:
                        fn()
                        plan_ok = True
                        attempts.append({"candidate": ci, "method": name, "ok": True})
                        break
                    except ConfigurationPathError as e:
                        attempts.append({"candidate": ci, "method": name, "ok": False, "error": str(e)})
                if plan_ok:
                    entry_pose = cand
                    break
            rec["plan_attempts"] = attempts
            set_gripper(entry_grip)
            reached = np.asarray(scene.get_observation().gripper_pose)
            rec["phase1"] = {"planner": attempts[-1]["method"] if attempts else None, "ok": plan_ok, "sim_steps": state["step"],
                             "candidate_used": attempts[-1].get("candidate") if plan_ok else None,
                             "entry_pos_error_m": float(np.linalg.norm(reached[:3] - entry_pose[:3])),
                             "target_vs_oracle_entry_m": None if oracle_pose is None else
                             float(np.linalg.norm(entry_pose[:3] - oracle_pose[:3])),
                             "time_s": round(time.time() - t0, 1)}
            print("phase 1", rec["phase1"], flush=True)

            show_marker(entry_pose)
            for _ in range(a.fps):               # hold the arrival with the target marker for 1 s of video
                writer.add(frame(scene.get_observation()))
            show_marker(None)

        # ---- phase 2: X-VLA closed loop
        state["phase"] = "phase 2: X-VLA"
        p1_steps = state["step"]
        lat, ik_fail, queries = [], 0, 0
        n_wp, t_p2 = 0, time.time()
        g0 = scene.get_observation()                 # measured TCP at the handoff: frame of entry-relative policies
        gp0 = np.asarray(g0.gripper_pose, dtype=np.float64)
        entry10 = np.concatenate([gp0[:3], rot6d_xvla(quat_xyzw_to_R(gp0[3:7])), [1.0 - float(g0.gripper_open)]])
        rec["phase2_start_pose"] = entry10.tolist()
        tcp_hist = [entry10]                         # policy history reset at the handoff

        def tcp10():
            """Measured TCP as in scene.get_observation (tip pose, gripper_open > 0.95), without rendering."""
            gp = np.asarray(robot.arm.get_tip().get_pose(), dtype=np.float64)
            closed = 0.0 if robot.gripper.get_open_amount()[0] > 0.95 else 1.0
            return np.concatenate([gp[:3], rot6d_xvla(quat_xyzw_to_R(gp[3:7])), [closed]])

        def make_request(depth):
            obs = scene.get_observation()
            gp = np.asarray(obs.gripper_pose, dtype=np.float64)
            left = np.concatenate([gp[:3], rot6d_xvla(quat_xyzw_to_R(gp[3:7])), [1.0 - float(obs.gripper_open)]])
            req = {"images": [obs.perception_data[f"{v}_rgb"] for v in VIEWS],
                   "proprio": np.concatenate([left, np.zeros(10)]).astype(np.float32),
                   "instruction": instruction, "entry_pose": entry10.astype(np.float32)}
            if a.send_tcp_history:                   # the last entry is now: replaced by this observation's pose
                req["tcp_history"] = np.asarray(tcp_hist[-64:-1] + [left], np.float32)
            if depth:
                req["wrist_depth"] = np.asarray(obs.perception_data["wrist_depth"], np.float32)
            return req

        if a.dump_entry_request:                    # first policy input at the handoff, then stop
            pickle.dump({**make_request(True), "views": list(VIEWS), "task": a.task},
                        open(a.dump_entry_request, "wb"))
            rec["entry_request"] = os.path.abspath(a.dump_entry_request)
            return
        conn = Client(("localhost", a.port), authkey=a.authkey.encode())

        def send_query():
            conn.send(make_request(a.send_wrist_depth))

        def recv_chunk():
            rep = conn.recv()
            lat.append(rep["latency_s"])
            return [{"pos": act[:3].astype(np.float64), "R": rot6d_xvla_to_R(act[3:9].astype(np.float64)),
                     "grip": float(act[9])} for act in np.asarray(rep["actions"])]

        def execute(wp):
            nonlocal ik_fail, n_wp
            n_wp += 1
            try:
                q = robot.arm.solve_ik_via_jacobian(wp["pos"], quaternion=R_to_quat_xyzw(wp["R"]))
                robot.arm.set_joint_target_positions(q)
                prev = None
                for _ in range(a.max_ik_steps):
                    if not budget_left():
                        break
                    scene.step()
                    cur = np.asarray(robot.arm.get_joint_positions())
                    if np.allclose(cur, q, atol=0.01) or (prev is not None and np.allclose(cur, prev, atol=0.001)):
                        break
                    prev = cur
            except IKError:
                ik_fail += 1
            set_gripper(0.0 if wp["grip"] > 0.5 else 1.0)
            if a.send_tcp_history:
                tcp_hist.append(tcp10())

        blend_log = []
        try:
            if not a.blend_n:
                # synchronous: query, execute the first --exec-steps waypoints, repeat
                while queries < a.max_queries and not state["success"] and budget_left():
                    send_query()
                    chunk = recv_chunk()
                    queries += 1
                    state["path"] = np.stack([w["pos"] for w in chunk])     # whole predicted chunk
                    state["path_label"] = queries == 1
                    for wp in chunk[:a.exec_steps]:
                        execute(wp)
                        if state["success"] or not budget_left():
                            break
            else:
                # asynchronous + blended (scripts/xvla/chunk_blend.py, docs/XVLA_CHUNK_BLENDING.md): query every
                # N/2 steps, keep following the current plan while the model runs, crossfade the reply in
                blender = ChunkBlender(a.blend_n)
                send_query()
                blender.add(recv_chunk(), 0)
                queries, next_q, pending = 1, blender.query_every, None
                while not state["success"] and budget_left():
                    if pending is None and blender.t >= next_q and queries < a.max_queries:
                        send_query()
                        pending, next_q, queries = blender.t, next_q + blender.query_every, queries + 1
                    if pending is not None and (conn.poll() or blender.remaining() == 0):
                        blend_log.append(blender.add(recv_chunk(), pending, blender.t))
                        pending = None
                    keys = sorted(k for k in blender.plan if k >= blender.t)
                    state["path"] = np.stack([blender.plan[k]["pos"] for k in keys]) if keys else None
                    state["path_label"] = queries == 1
                    wp = blender.pop()
                    if wp is None:
                        break
                    execute(wp)
        finally:
            conn.close()
        state["path"] = None
        rec["phase2"] = {"policy": a.policy_name, "queries": queries, "exec_steps_per_chunk": a.exec_steps if not a.blend_n else None,
                         "blend": None if not a.blend_n else {"N": a.blend_n, "query_every": a.blend_n // 2,
                                                               "merges": blend_log},
                         "sim_steps": state["step"] - p1_steps, "ik_failures": ik_fail,
                         "waypoints_executed": n_wp, "max_sim_steps": a.max_sim_steps or None,
                         "ended_by": "success" if state["success"] else ("step_budget" if not budget_left() else "query_budget"), "time_s": round(time.time() - t_p2, 2),
                         "latency_s_mean": float(np.mean(lat)) if lat else None,
                         "latency_s_median": float(np.median(lat)) if lat else None,
                         "latency_s": [round(float(x), 4) for x in lat]}
        rec["success"] = state["success"]
        # hold the last frame for a second
        last = frame(scene.get_observation())
        for _ in range(a.fps):
            writer.add(last)
    finally:
        writer.close()
        json.dump(rec, open(os.path.join(a.out, "rollout.json"), "w"), indent=1)
        env.shutdown()
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()

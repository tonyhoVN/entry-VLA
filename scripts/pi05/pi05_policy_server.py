#!/usr/bin/env python3
"""Serve a fine-tuned pi0.5 checkpoint with the same protocol as scripts/xvla/xvla_policy_server.py, so
scripts/xvla/rollout_xvla_rlbench.py drives it unchanged (planner -> entry, then the policy).

Request {"images": [front, overhead, wrist] (H, W, 3) uint8 RGB, "proprio": (20,) X-VLA layout, of which
[:10] = TCP [xyz, rot6d, gripper 1=closed] (no joint state), "instruction": str}
  -> {"actions": (30, 20) float32 absolute TCP targets in the same layout ([:10] used), "latency_s"}.
Images get the export's JPEG (q95) round trip and resize to the training size (256).
Named cameras (--cameras, e.g. wrist,head for the RoboTwin skill policy of export_pi05_skill_lerobot.py): the request's
"images" is a dict {camera: (H, W, 3) uint8 RGB}; each gets a standard RGB JPEG round trip (q95, as RoboTwin's HDF5
codec) and an INTER_AREA resize to --image-hw (the export's 240 x 320); the reply is "actions" (H, 10) world-frame
targets (no X-VLA padding). Client: src/entry_vla/deploy/pi05_skill_client.py.
--depth (pi0_depth checkpoint): the request must also carry "wrist_depth" (H, W) metric metres of the wrist
camera; it is converted exactly as in training (pi05_rlbench.wrist_depth_u8, no JPEG, nearest resize).
State history (train_pi05.py --state-history; read from <ckpt>/../state_history.json): the request must carry
"tcp_history" (K, 10) world-frame TCP states since the handoff, oldest first, last = current (rollout
--send-tcp-history); they are stacked as in training (pi05_rlbench.stack_state_history).

  CUDA_VISIBLE_DEVICES=1 ~/ws_tony/openpi/.venv/bin/python scripts/pi05/pi05_policy_server.py \\
      --ckpt runs/pi05/checkpoints/pi05_rlbench_manip/rlbench_manip_all/19999 --port 6012
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.15 ~/ws_tony/openpi/.venv/bin/python scripts/pi05/pi05_policy_server.py \\
      --ckpt runs/pi05/checkpoints/pi05_robotwin_skill_wristhead/skill_wristhead_lora/9999 --port 6020 --lora \\
      --entry-relative --action-horizon 16 --cameras wrist,head --image-hw 240 320 \\
      --config-name pi05_robotwin_skill_wristhead --repo-id local/robotwin_skill_wristhead_train
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import pi05_rlbench  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="openpi checkpoint step dir (contains params/ and assets/)")
    ap.add_argument("--port", type=int, default=6012)
    ap.add_argument("--authkey", default="entry-vla-xvla")
    ap.add_argument("--action-horizon", type=int, default=30)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--repo-id", default="local/rlbench_manip_all_train",
                    help="training dataset id: selects the norm stats stored in the checkpoint assets")
    ap.add_argument("--lora", action="store_true", help="checkpoint from a --lora training run")
    ap.add_argument("--depth", action="store_true", help="checkpoint from a --depth training run (wrist depth input)")
    ap.add_argument("--depth-adapter", action="store_true", help="checkpoint from a --depth-adapter run (wrist depth input)")
    ap.add_argument("--defm", action="store_true", help="with --depth-adapter: checkpoint from a --defm-npz run (DeFM depth encoder)")
    ap.add_argument("--pointcloud", action="store_true", help="checkpoint from a --pointcloud run (wrist depth 0.07-0.2 m)")
    ap.add_argument("--entry-relative", action="store_true",
                    help="checkpoint trained on entry-relative state/actions: uses the request's 'entry_pose' (TCP at handoff)")
    ap.add_argument("--state-history", type=int, default=0,
                    help="stacked TCP states of the checkpoint (0 = from <ckpt>/../state_history.json, else 1)")
    ap.add_argument("--history-stride", type=int, default=0, help="0 = from state_history.json, else 1")
    ap.add_argument("--depth-off", action="store_true", help="--depth-adapter ablation: ignore the depth input")
    ap.add_argument("--cameras", default=",".join(pi05_rlbench.CAMERAS),
                    help="dataset cameras the checkpoint was trained on (train_pi05.py --cameras)")
    ap.add_argument("--config-name", default=pi05_rlbench.CONFIG_NAME, help="openpi config name of the training run")
    ap.add_argument("--image-hw", type=int, nargs=2, default=None, metavar=("H", "W"),
                    help="named-camera requests: training image size (default: --image-size square)")
    a = ap.parse_args()
    hist_json = os.path.join(os.path.dirname(os.path.abspath(a.ckpt.rstrip("/"))), "state_history.json")
    if os.path.exists(hist_json):
        import json
        h = json.load(open(hist_json))
        if (a.state_history, a.history_stride) not in ((0, 0), (h["state_history"], h["history_stride"])):
            raise SystemExit(f"--state-history/--history-stride disagree with {hist_json}: {h}")
        a.state_history, a.history_stride = h["state_history"], h["history_stride"]
    a.state_history, a.history_stride = a.state_history or 1, a.history_stride or 1
    print(f"state history {a.state_history} x stride {a.history_stride}", flush=True)
    pi05_rlbench.env_defaults(REPO)
    import cv2
    from multiprocessing.connection import Listener
    from openpi.policies import policy_config

    cfg = pi05_rlbench.register(pi05_rlbench.make_train_config(action_horizon=a.action_horizon, lora=a.lora, depth=a.depth,
                                                                   depth_adapter=a.depth_adapter, depth_off=a.depth_off, defm=a.defm,
                                                                   pointcloud=a.pointcloud, state_history=a.state_history,
                                                                   repo_id=a.repo_id, cameras=tuple(a.cameras.split(",")),
                                                                   config_name=a.config_name))
    policy = policy_config.create_trained_policy(cfg, a.ckpt)

    def prep(rgb):
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb), [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
        im = cv2.imdecode(buf, cv2.IMREAD_COLOR)                       # RGB order kept (as in the export)
        if im.shape[0] != a.image_size:
            im = cv2.resize(im, (a.image_size, a.image_size), interpolation=cv2.INTER_AREA)
        return im

    hw = a.image_hw or (a.image_size, a.image_size)

    def prep_rgb(rgb):
        """Standard RGB JPEG round trip (RoboTwin's encode_image_bit) + the export's resize."""
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
        im = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if im.shape[:2] != tuple(hw):
            im = cv2.resize(im, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
        return im

    def prep_depth(depth_m):
        im = pi05_rlbench.wrist_depth_u8(depth_m, *drange)
        if im.shape[0] != a.image_size:
            im = cv2.resize(im, (a.image_size, a.image_size), interpolation=cv2.INTER_NEAREST)
        return im

    a.depth = a.depth or a.depth_adapter or a.pointcloud
    drange = (pi05_rlbench.PC_NEAR, pi05_rlbench.PC_FAR) if a.pointcloud else (pi05_rlbench.DEPTH_NEAR, pi05_rlbench.DEPTH_FAR)
    listener = Listener(("localhost", a.port), authkey=a.authkey.encode())
    print(f"pi0.5 server ready on localhost:{a.port} ({a.ckpt})", flush=True)
    while True:
        conn = listener.accept()
        try:
            while True:
                try:
                    req = conn.recv()
                except EOFError:
                    break
                if req.get("cmd") == "close":
                    conn.close()
                    listener.close()
                    return
                t0 = time.time()
                named = isinstance(req["images"], dict)
                if named:
                    inp = {c: prep_rgb(req["images"][c]) for c in a.cameras.split(",")}
                else:
                    inp = dict(zip(("front", "overhead", "wrist"), (prep(im) for im in req["images"])))
                state = np.asarray(req["proprio"], np.float32)[:10]
                if a.state_history > 1:
                    if req.get("tcp_history") is None:
                        raise RuntimeError("--state-history server needs 'tcp_history' in the request (rollout --send-tcp-history)")
                    state = pi05_rlbench.stack_state_history(req["tcp_history"], a.state_history, a.history_stride)
                if a.entry_relative:
                    if req.get("entry_pose") is None:
                        raise RuntimeError("--entry-relative server needs 'entry_pose' in the request")
                    entry = np.asarray(req["entry_pose"], np.float32)
                    state = pi05_rlbench.to_entry_frame(entry, state)          # (10,) or (N, 10)
                inp.update(state=state.reshape(-1), prompt=req["instruction"])
                if a.depth:
                    if req.get("wrist_depth") is None:
                        raise RuntimeError("--depth server needs 'wrist_depth' in the request (rollout --send-wrist-depth)")
                    inp["wrist_depth"] = prep_depth(req["wrist_depth"])
                out = policy.infer(inp)
                act = np.asarray(out["actions"], np.float32)[:, :10]
                if a.entry_relative:
                    act = pi05_rlbench.from_entry_frame(entry, act)              # back to world-frame targets
                if not named:
                    act = np.concatenate([act, np.zeros_like(act)], -1)  # X-VLA reply layout (left arm used)
                conn.send({"actions": act, "latency_s": time.time() - t0})
        finally:
            conn.close()


if __name__ == "__main__":
    main()

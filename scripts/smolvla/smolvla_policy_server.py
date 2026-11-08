#!/usr/bin/env python3
"""Serve a single-arm SmolVLA skill checkpoint (scripts/smolvla/train_smolvla_skill.py) to the RoboTwin deployment
(scripts/deploy/run_robotwin_deploy.py, robotwin.policy.kind=smolvla; client src/entry_vla/deploy/smolvla_skill_client.py).
Runs in the ``smolvla`` env (lerobot 0.6.1); the simulator runs in the robotwin env.

Protocol (multiprocessing.connection, one request -> one reply):
  {"cmd": "act", "images": {"wrist": uint8 (H, W, 3), "head": uint8 (H, W, 3)}, "state": (10,) TCP
   [xyz, rot6d, gripper (binary 0/1 or continuous closedness, per the checkpoint)] in the checkpoint's frame, "task":
   "<arm> arm: <instruction>" or "<instruction>" per the checkpoint's arm_prompt (info); for an arm_prompt=false
   checkpoint a "<arm> arm: " prefix sent by an older client is stripped}
      -> {"actions": (16, 10) float32 next-TCP targets in that frame + gripper (> 0.5 = close), "latency_s"}
  {"cmd": "reset", "seed": int | None} -> policy.reset() and the noise generator reseeded (default --seed); the
                    runtime sends it at every planner -> VLA handoff, with the trial's seed   -> {"ok": true}
  {"cmd": "info"}   -> checkpoint, device, chunk size, cameras, frame (entry | world), gripper_state (binary |
                       continuous, + closed_margin_m) and where they came from
Frame: from the checkpoint metadata (smolvla_io.resolve_checkpoint_frame: entry_vla_contract.json, train_config.json,
or the train export index); --frame entry|world declares it and must agree; the server refuses to start when neither
gives one. The client applies the matching transform.
Images: JPEG round trip (--jpeg-quality, the demos' HDF5 codec; 0 = off), INTER_AREA resize to --image-hw, float
[0, 1] CHW. The whole chunk comes from predict_action_chunk; the runtime executes the first n_action_steps.
Flow-matching noise comes from a torch generator reseeded at every reset, so reruns repeat.

  ~/miniconda3/envs/smolvla/bin/python scripts/smolvla/smolvla_policy_server.py \\
      --checkpoint runs/smolvla/place_mug_cardbox_wristhead_h16_s1000_seed0/checkpoint_001000 --device cuda:1 --port 6030
  ... --dry-run                       # checkpoint files and config.json features only; no torch, no GPU
  ... --self-test FRAME0_RGBD.npz     # load, one forward pass on that frame's head + wrist RGB, print the chunk, exit
"""

import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from entry_vla.deploy.smolvla_io import (GRIPPER_STATES, IMAGE_HW, check_frame, check_gripper_state,  # noqa: E402
                                         format_task, normalize_task, prepare_image, resolve_checkpoint_arm_prompt,
                                         resolve_checkpoint_frame, resolve_checkpoint_gripper_state)

REQUIRED = ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json")


def check_checkpoint(ckpt, frame=None, gripper_state=None):
    """Feature summary from config.json (no torch); raises on a missing file or a contract mismatch."""
    missing = [f for f in REQUIRED if not os.path.exists(os.path.join(ckpt, f))]
    if missing:
        raise SystemExit(f"{ckpt}: missing {missing}")
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    feats = cfg.get("input_features", {})
    cams = sorted(k.split(".")[-1] for k in feats if k.startswith("observation.images."))
    state = (feats.get("observation.state") or {}).get("shape")
    act = ((cfg.get("output_features") or {}).get("action") or {}).get("shape")
    out = {"checkpoint": os.path.abspath(ckpt), "cameras": cams, "state_shape": state, "action_shape": act,
           "chunk_size": cfg.get("chunk_size"), "n_action_steps": cfg.get("n_action_steps"), "device_in_config": cfg.get("device")}
    problems = []
    if cams != ["head", "wrist"]:
        problems.append(f"cameras {cams} != [head, wrist]")
    if list(state or []) != [10] or list(act or []) != [10]:
        problems.append(f"state {state} / action {act} shapes != [10]")
    resolved, src = resolve_checkpoint_frame(ckpt, REPO)
    try:
        out["frame"] = check_frame(frame, resolved, ckpt)
        out["frame_source"] = src if resolved else "--frame"
    except ValueError as e:
        problems.append(str(e))
    g, margin, g_src = resolve_checkpoint_gripper_state(ckpt)
    try:
        out["gripper_state"] = check_gripper_state(gripper_state, g, ckpt)
        out["closed_margin_m"], out["gripper_state_source"] = margin, g_src
    except ValueError as e:
        problems.append(str(e))
    # prompt format: with or without the "<arm> arm: " prefix (legacy checkpoints: with)
    out["arm_prompt"], out["arm_prompt_source"] = resolve_checkpoint_arm_prompt(ckpt)
    if problems:
        raise SystemExit(f"{ckpt}: contract mismatch: {problems}")
    return out


class Runner:
    def __init__(self, ckpt, device, seed, jpeg_quality, image_hw, frame_info=None):
        import torch
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.smolvla import SmolVLAPolicy
        if device.startswith("cuda"):
            torch.cuda.set_device(device)        # config.json stores 'cuda' (lerobot rejects 'cuda:N' there)
        self.torch, self.device, self.seed = torch, device, int(seed)
        self.policy = SmolVLAPolicy.from_pretrained(ckpt)
        self.policy.config.device = device
        self.policy.to(device).eval()
        ov = {"device_processor": {"device": device}}
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=ckpt, preprocessor_overrides=ov)
        self.H = self.policy.config.chunk_size
        self.cams = [k.split(".")[-1] for k in self.policy.config.image_features]
        self.jpeg, self.hw = jpeg_quality, tuple(image_hw)
        self.info = {"checkpoint": os.path.abspath(ckpt), "device": device, "chunk_size": self.H, "cameras": self.cams,
                     "seed": self.seed, "jpeg_quality": jpeg_quality, "image_hw": list(self.hw),
                     **(frame_info or {})}
        self.reset()

    def reset(self, seed=None):
        self.policy.reset()
        self.gen = self.torch.Generator(device=self.device).manual_seed(self.seed if seed is None else int(seed))

    def act(self, req):
        torch = self.torch
        state = np.asarray(req["state"], np.float32).reshape(10)
        # a checkpoint trained without the arm prefix never sees one, whatever the client sends
        task = normalize_task(req["task"], bool(self.info.get("arm_prompt", True)))
        b = {"observation.state": torch.from_numpy(state)[None], "task": [task]}
        for c in self.cams:
            b[f"observation.images.{c}"] = torch.from_numpy(prepare_image(req["images"][c], self.hw, self.jpeg))[None]
        b = self.pre(b)
        noise = torch.randn((1, self.H, self.policy.config.max_action_dim), generator=self.gen, device=self.device)
        with torch.no_grad():
            a = self.policy.predict_action_chunk(b, noise=noise)
        return self.post(a).float().cpu().numpy()[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--port", type=int, default=6030)
    ap.add_argument("--authkey", default="entry-vla-smolvla")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jpeg-quality", type=int, default=95, help="0 = no JPEG round trip")
    ap.add_argument("--image-hw", type=int, nargs=2, default=list(IMAGE_HW), metavar=("H", "W"))
    ap.add_argument("--frame", choices=("entry", "world"), default=None,
                    help="declare the checkpoint's state / action frame (default: from its metadata; must agree)")
    ap.add_argument("--gripper-state", choices=GRIPPER_STATES, default=None,
                    help="declare the state's gripper slot (default: from the checkpoint metadata; must agree)")
    ap.add_argument("--dry-run", action="store_true", help="checkpoint files and config only")
    ap.add_argument("--self-test", default=None, metavar="FRAME0_RGBD_NPZ",
                    help="one forward pass on the head + right-wrist RGB of a frame-0 RGB-D npz, then exit")
    a = ap.parse_args()
    if not 0 <= a.jpeg_quality <= 100 or not (a.device == "cpu" or a.device.startswith("cuda")):
        raise SystemExit("--jpeg-quality in [0, 100], --device cpu or cuda:N")
    info = check_checkpoint(a.checkpoint, a.frame, a.gripper_state)
    if a.dry_run:
        print(json.dumps({"dry_run": True, **info}))
        return
    r = Runner(a.checkpoint, a.device, a.seed, a.jpeg_quality, a.image_hw,
               {k: info[k] for k in ("frame", "frame_source", "gripper_state", "closed_margin_m",
                                     "gripper_state_source", "arm_prompt", "arm_prompt_source")})
    if a.self_test:
        z = np.load(a.self_test)
        state = np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0], np.float32)      # entry frame: identity at the handoff
        if info["frame"] == "world":            # world: the train-split mean state (frame-0 npz stores no TCP)
            st = json.load(open(os.path.join(a.checkpoint, "..", "train_stats.json")))
            state = np.asarray(st["observation.state"]["mean"], np.float32)
        req = {"images": {"head": z["rgb/head"], "wrist": z["rgb/right_wrist"]},
               "state": state, "task": format_task("pick up the mug", "right", info["arm_prompt"])}
        t0 = time.perf_counter()
        A = r.act(req)
        print(json.dumps({**r.info, "self_test": a.self_test, "latency_s": round(time.perf_counter() - t0, 3),
                          "actions_shape": list(A.shape), "first_step": np.round(A[0], 4).tolist(),
                          "last_step": np.round(A[-1], 4).tolist(), "finite": bool(np.isfinite(A).all())}))
        return
    from multiprocessing.connection import Listener
    print(json.dumps(r.info), flush=True)
    with Listener(("localhost", a.port), authkey=a.authkey.encode()) as lst:
        print(f"listening on {a.port}", flush=True)
        while True:
            try:
                conn = lst.accept()
            except (EOFError, ConnectionResetError, OSError) as e:
                # a connection that closes before the authkey handshake (e.g. a port check) must not end the server
                print(f"handshake failed ({type(e).__name__}), still listening", flush=True)
                continue
            print("client connected", flush=True)
            try:
                while True:
                    req = conn.recv()
                    try:
                        cmd = req.get("cmd", "act")
                        if cmd == "reset":
                            r.reset(req.get("seed"))
                            conn.send({"ok": True})
                        elif cmd == "info":
                            conn.send(dict(r.info))
                        else:
                            t0 = time.perf_counter()
                            A = r.act(req)
                            conn.send({"actions": A.astype(np.float32), "latency_s": time.perf_counter() - t0})
                    except Exception as e:                      # reported to the client, server keeps running
                        conn.send({"error": repr(e)})
            except (EOFError, ConnectionResetError):
                print("client disconnected", flush=True)


if __name__ == "__main__":
    main()

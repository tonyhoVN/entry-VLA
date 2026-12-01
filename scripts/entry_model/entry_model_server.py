#!/usr/bin/env python3
"""Persistent entry-pose model server: load the checkpoint, Qwen3-VL detector, SAM 2.1, the frozen VLM and the
diffusion model ONCE, then answer frame-0 prediction requests (ros_deploy entry.mode: server).

Why: the one-shot predictor (predict_robotwin_entry.py, entry.mode ssh/local) starts Python and reloads every model
per call; on the real deploy that was ~60% of the 9-13 s per skill. Here a call costs only the inference.

Protocol (multiprocessing.connection, localhost only; reach it with an ssh tunnel):
  request  {"cmd": "predict", "frame0_npz": <bytes of an entry_vla.robotwin_frame0_rgbd/1 npz>, "arm", "skill",
            "instruction", "object", optional "samples", "top", "seed", "ddim_steps", "refine_pose",
            "cameras" (list, e.g. ["head"]: restrict the views; recorded as an input shift),
            "ckpt" (the client's expected checkpoint; must be the loaded one), "tag"}
           {"cmd": "info"}  -> {"info": {...}}        {"cmd": "close"} -> server exits
  reply    {"pred_json": <prediction JSON string>, "server_s": <time inside the server>}  or  {"error": <text>}
A failed request is answered with "error" and the server keeps serving. One client at a time.

  # server (repo root, entrytrain env, GPU 1):
  CUDA_VISIBLE_DEVICES=1 python scripts/entry_model/entry_model_server.py \\
      --config configs/entry_model/real_place_mug_cardbox_q38r10.yaml --device cuda:0 --port 6040
  ... --dry-run    # check config, checkpoint and cache paths only; no model is loaded
"""

import argparse
import io
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.utils.cli_config import apply_yaml_defaults  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="entry-model YAML; its predict: section sets defaults")
    ap.add_argument("--ckpt", default=None, help="diffusion checkpoint (best.pt); default from --config predict:")
    ap.add_argument("--device", default="cuda:0", help="torch device inside CUDA_VISIBLE_DEVICES")
    ap.add_argument("--port", type=int, default=6040)
    ap.add_argument("--authkey", default="entry-vla-entry")
    ap.add_argument("--samples", type=int, default=32, help="default when a request omits it")
    ap.add_argument("--top", type=int, default=8, help="default when a request omits it")
    ap.add_argument("--seed", type=int, default=0, help="default when a request omits it")
    ap.add_argument("--warmup-frame0", default=None,
                    help="optional frame0_rgbd.npz: one prediction at start-up (CUDA kernels warm before the robot)")
    ap.add_argument("--warmup-object", default="mug")
    ap.add_argument("--warmup-arm", default="left", choices=["left", "right"])
    ap.add_argument("--dry-run", action="store_true", help="validate config and paths only; no model, no socket")
    apply_yaml_defaults(ap, "predict")
    a = ap.parse_args()
    if not a.ckpt:
        ap.error("--ckpt (or --config with predict: ckpt) is required")
    if not 1 <= a.port <= 65535:
        ap.error("--port out of range")

    # --- dry run: the checkpoint and its training cache exist; nothing is loaded onto a device
    if a.dry_run:
        ok = os.path.exists(a.ckpt)
        print(json.dumps({"dry_run": True, "ckpt": a.ckpt, "ckpt_exists": ok, "device": a.device, "port": a.port,
                          "warmup_frame0": a.warmup_frame0,
                          "warmup_exists": bool(a.warmup_frame0) and os.path.exists(a.warmup_frame0)}))
        return

    from multiprocessing.connection import Listener
    from entry_vla.data.robotwin_entry import load_frame0
    from entry_vla.deploy.entry_runtime import EntryRuntime

    # --- load every model once
    rt = EntryRuntime(a.ckpt, a.device)
    print(f"entry model loaded in {rt.load_s} s: {json.dumps(rt.info())}", flush=True)
    if a.warmup_frame0:
        # one throw-away prediction so the first robot call does not pay CUDA kernel / cuDNN start-up; a failed
        # warm-up (e.g. object not in that frame) is only reported, the server still starts
        t0 = time.time()
        try:
            rt.predict(load_frame0(a.warmup_frame0), a.warmup_arm, "pick_up", "pick up the " + a.warmup_object,
                       a.warmup_object, samples=a.samples, top=a.top, seed=a.seed)
            print(f"warm-up prediction {time.time() - t0:.1f} s", flush=True)
        except Exception as e:                                     # noqa: BLE001
            print(f"warm-up failed (server starts anyway): {type(e).__name__}: {e}", flush=True)

    def handle(req):
        """One request -> reply dict (errors are replies, never a server exit)."""
        cmd = req.get("cmd", "predict")
        if cmd == "info":
            return {"info": rt.info()}
        if cmd != "predict":
            return {"error": f"unknown cmd {cmd!r}"}
        # the client names the checkpoint it expects; serving another one would be a silent substitution
        want = req.get("ckpt")
        if want and os.path.realpath(want) != os.path.realpath(rt.ckpt_path):
            return {"error": f"server has {rt.ckpt_path}, client expects {want}: restart the server with that ckpt"}
        t0 = time.time()
        views = load_frame0(io.BytesIO(req["frame0_npz"]))        # npz bytes: no numpy-pickle version coupling
        pred = rt.predict(views, req["arm"], req["skill"], req["instruction"], req["object"],
                          samples=int(req.get("samples", a.samples)), top=int(req.get("top", a.top)),
                          seed=int(req.get("seed", a.seed)), ddim_steps=req.get("ddim_steps"),
                          refine_pose=req.get("refine_pose", "auto"), cameras=req.get("cameras"),
                          frame0=f"(sent by client) {req.get('tag', '')}")
        pred["load_s"] = 0.0                                       # models were already in memory
        server_s = round(time.time() - t0, 2)
        print(f"{req.get('tag', '')}: {req['skill']} {req['object']!r} arm {req['arm']} cams "
              f"{req.get('cameras') or 'as trained'} -> {server_s} s", flush=True)
        return {"pred_json": json.dumps(pred), "server_s": server_s}

    # --- serve: localhost only (an ssh tunnel brings the robot PC here), one client at a time
    listener = Listener(("localhost", a.port), authkey=a.authkey.encode())
    print(f"entry model server ready on localhost:{a.port}", flush=True)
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
                try:
                    rep = handle(req)
                except Exception as e:                             # noqa: BLE001 (reported, server keeps serving)
                    traceback.print_exc()
                    rep = {"error": f"{type(e).__name__}: {e}"}
                conn.send(rep)
        finally:
            conn.close()


if __name__ == "__main__":
    main()

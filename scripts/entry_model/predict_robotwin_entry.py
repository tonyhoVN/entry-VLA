#!/usr/bin/env python3
"""Predict the entry pose of one skill in a RoboTwin scene from frame 0 only, with a model trained on
scripts/entry_model/build_robotwin_entry_cache.py data.

Inputs: frame-0 RGB-D (frame0_rgbd.npz from render_robotwin_frame0_rgbd.py at training time; the live simulator
observation at deployment), the arm, the skill's VLA instruction and its entry object name (grasp: the object; place:
the target). The detector settings, text template and camera lists are read from the training cache index, so they
match training. Pipeline: Qwen3-VL box + SAM 2.1 mask per camera -> merged object cloud (not filtered) + crops ->
frozen Qwen3-VL features (standardised with the checkpoint's training statistics) -> K DDIM samples -> ranked by
medoid score; world-frame candidates (quaternion xyzw) for the planner, medoid first.
Object-frame checkpoints (cache index "pose_frame": f2g_object, build_object_frame_cache.py): F2G-Pose estimates
T_WO from the geo camera, the cloud is moved into that frame, and the samples are mapped back with T_WO.

  python scripts/entry_model/predict_robotwin_entry.py --config configs/entry_model/robotwin_place_mug_cardbox.yaml \\
      --frame0 data/entry_process/fr3duo_soft/robotwin_frame0_rgbd/place_mug_cardbox/episode_0000017/frame0_rgbd.npz \\
      --arm right --skill pick_up --instruction "pick up the blue mug" --object "blue mug" --out runs/entry_pred/ep17_S1.json
  ... --dry-run    # check the checkpoint / cache paths and the camera lists; no model
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.utils.cli_config import apply_yaml_defaults  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML; its predict: section sets defaults")
    ap.add_argument("--ckpt", default="runs/entry_diffusion/robotwin_place_mug_cardbox_s2gt/best.pt")
    ap.add_argument("--frame0", required=True)
    ap.add_argument("--arm", required=True, choices=["left", "right"])
    ap.add_argument("--skill", required=True, help="library skill name, e.g. pick_up, place")
    ap.add_argument("--instruction", required=True, help="the skill's VLA instruction")
    ap.add_argument("--object", required=True, help="entry object: the grasped object, or the place target")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--ddim-steps", type=int, default=None)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refine-pose", choices=["auto", "always", "never"], default="auto",
                    help="F2G pose yaw/size fit to the object cloud: auto = as the checkpoint's cache was built; "
                         "always = for every entry object with an elongated footprint (fixes 90 deg swaps of a box "
                         "even if training used raw F2G poses); never = raw F2G pose")
    ap.add_argument("--cameras", default=None,
                    help="comma list restricting the views (e.g. head); default = the training cache's camera lists. "
                         "Fewer views than training is an input shift and is recorded in the output")
    ap.add_argument("--dry-run", action="store_true")
    apply_yaml_defaults(ap, "predict")
    a = ap.parse_args()
    if not 1 <= a.samples <= 256 or not 1 <= a.top <= a.samples:
        raise SystemExit("need 1 <= --top <= --samples <= 256")
    from entry_vla.data.robotwin_entry import load_frame0, model_text, resolve_cameras, text_template_of
    from entry_vla.deploy.entry_runtime import restrict_cameras
    import torch

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False) if os.path.exists(a.ckpt) else None
    if ck is None:
        if a.dry_run:
            print(json.dumps({"dry_run": True, "ckpt": f"missing: {a.ckpt}", "frame0_exists": os.path.exists(a.frame0)}))
            return
        raise SystemExit(f"missing checkpoint {a.ckpt}")
    targs, fn = ck["args"], ck["feat_norm"]
    index = json.load(open(os.path.join(targs["cache"], "index.json")))
    if index.get("source") != "robotwin_skill_library":
        raise SystemExit(f"{a.ckpt} was not trained on a RoboTwin skill-library cache")
    det = index["detector"]
    text_template = text_template_of(ck, index)          # the template this checkpoint was trained with (arm or not)
    row = {"arm": a.arm, "skill": a.skill, "vla_instruction": a.instruction, "object": a.object, "kind": None,
           "entry_frame": -1, "frame_rule": "prediction", "grip_open": np.nan, "skill_id": "query",
           "object_role": None, "T_WE": np.eye(4)}
    views = load_frame0(a.frame0) if os.path.exists(a.frame0) else None
    if a.dry_run:
        allowed = a.cameras.split(",") if a.cameras else None
        cams = {k: resolve_cameras(restrict_cameras(det[k], a.arm, allowed), a.arm, views)
                for k in ("cloud_cams", "crop_cams")} if views else "no frame0"
        print(json.dumps({"dry_run": True, "ckpt_step": ck["step"], "cache": targs["cache"], "cameras": cams,
                          "detector": {k: det.get(k) for k in ("kind", "name", "vlm", "server")},
                          "feature_model": index["vlm"]["model_id"], "text": model_text(row, text_template), "text_template": text_template,
                          "point_encoder": ck["config"].get("point_encoder", "pointnet"),
                          "geo": {k: index.get("geo", {}).get(k) for k in ("camera", "checkpoint_path", "radio_checkpoint_path")}
                          if index.get("geo") else None, "pose_frame": index.get("pose_frame")}))
        return
    # load the checkpoint, detector, SAM 2.1, VLM and diffusion model (entry_vla.deploy.entry_runtime), then predict.
    # elapsed_s keeps its old meaning in this one-shot CLI: model loading + prediction.
    from entry_vla.deploy.entry_runtime import EntryRuntime
    t0 = time.time()
    rt = EntryRuntime(a.ckpt, a.device)
    try:
        out = rt.predict(views, a.arm, a.skill, a.instruction, a.object, samples=a.samples, top=a.top, seed=a.seed,
                         ddim_steps=a.ddim_steps, refine_pose=a.refine_pose,
                         cameras=a.cameras.split(",") if a.cameras else None, frame0=os.path.abspath(a.frame0))
    except RuntimeError as e:                        # not detected / no usable geo detection
        raise SystemExit(str(e))
    out["predict_s"], out["load_s"] = out["elapsed_s"], rt.load_s
    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("centroid_world", "n_object_points", "sample_spread_m", "elapsed_s")}),
          "\ntop candidate", out["candidates"][0])


if __name__ == "__main__":
    main()

"""Entry-pose diffusion model held in memory: load once, predict many frame-0 scenes.

Used by scripts/entry_model/predict_robotwin_entry.py (one prediction per process, as before) and by
scripts/entry_model/entry_model_server.py (persistent server: the detector, SAM 2.1, the frozen VLM and the diffusion
model are loaded once, so a deployment call pays only for the inference).

Pipeline per prediction (unchanged from the single-shot script):
  1. Qwen3-VL box + SAM 2.1 mask per camera -> merged object cloud (views merged, not filtered; cross-view check
     against the anchor camera) + bbox crops.
  2. Frozen VLM features of the instruction text and the crops, standardised with the checkpoint's training statistics.
  3. Object-frame / F2G checkpoints only: F2G-Pose on the geo camera gives T_WO; the cloud is moved into that frame.
  4. K DDIM samples of the diffusion model, ranked by medoid score; world-frame candidates (quaternion xyzw).

Camera override (``cameras``): a deployment may restrict the views (e.g. only the egocentric head camera, to save
time). The camera lists of the training cache are then intersected with it; the prediction records the override,
because the model was trained on the full set (merged ego + wrist cloud, ego + skill-wrist crops), so this is an input
distribution shift, not a free speed-up.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

PREDICTION_FORMAT = "entry_vla.entry_prediction/1"


def restrict_cameras(names: Sequence[str], arm: str, allowed: Optional[Sequence[str]]) -> List[str]:
    """Cache camera list (may contain ``skill_wrist``) restricted to ``allowed`` (resolved names, e.g. ["head"]).

    None keeps the list as trained. The names stay unresolved (``skill_wrist``) so resolve_cameras still checks them;
    an empty result raises (no substitution)."""
    if allowed is None:
        return list(names)
    keep = [n for n in names if (f"{arm}_wrist" if n == "skill_wrist" else n) in set(allowed)]
    if not keep:
        raise ValueError(f"camera override {list(allowed)} removes every camera of {list(names)}")
    return keep


class EntryRuntime:
    """One loaded checkpoint + its detector / segmenter / VLM; ``predict`` runs steps 1-4 of the module doc."""

    def __init__(self, ckpt: str, device: str):
        import torch
        # --- checkpoint and the training cache index (detector, camera lists, text template, pose frame)
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"missing checkpoint {ckpt}")
        t0 = time.time()
        self.ckpt_path, self.device = os.path.abspath(ckpt), device
        self.ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.targs, self.fn = self.ck["args"], self.ck["feat_norm"]
        self.index = json.load(open(os.path.join(self.targs["cache"], "index.json")))
        if self.index.get("source") != "robotwin_skill_library":
            raise ValueError(f"{ckpt} was not trained on a RoboTwin skill-library cache")
        self.det = self.index["detector"]
        from ..data.robotwin_entry import make_grounder, text_template_of
        self.text_template = text_template_of(self.ck, self.index)   # the template this checkpoint was trained with
        self.feat_id = self.index["vlm"]["model_id"]                  # frozen crop/text feature model it expects
        self.point_encoder = self.ck["config"].get("point_encoder", "pointnet")
        self.pose_frame = self.index.get("pose_frame")               # None: centroid frame | f2g_object
        # --- detector (Qwen3-VL boxes) and SAM 2.1 segmenter, loaded once
        from ..perception.segmentation import make_segmenter
        self.grounder = make_grounder(self.det, device)
        self.segmenter = make_segmenter(self.det["segmenter"], device)
        # --- frozen VLM features: the detector's own Qwen3-VL weights when they are the same model (no second copy)
        from ..models.vlm_features import VLMFeatures
        if self.det.get("kind", "qwen_sam") == "qwen_sam" and self.det["vlm"] == self.feat_id:
            self.vlm = VLMFeatures(self.grounder.model, self.grounder.processor, device)
        else:                                                         # e.g. qwen38_sam: the detector is a server
            self.vlm = VLMFeatures.load(self.feat_id, device)
        # --- diffusion model in eval mode
        from ..models.entry_diffusion import EntryDiffusion, EntryDiffusionConfig
        self.dev = torch.device(device)
        self.model = EntryDiffusion(EntryDiffusionConfig(**self.ck["config"])).to(self.dev).eval()
        self.model.load_state_dict(self.ck["model"])
        # --- F2G-Pose embedder: only object-frame / F2G checkpoints need it; built on first use, then kept
        self._embedder = None
        self.load_s = round(time.time() - t0, 1)

    # ------------------------------------------------------------------ info
    def info(self) -> Dict[str, Any]:
        return {"ckpt": self.ckpt_path, "ckpt_step": self.ck.get("step"), "device": self.device,
                "cache": self.targs["cache"], "detector": {k: self.det.get(k) for k in ("kind", "name", "vlm", "server")},
                "cloud_cams": self.det["cloud_cams"], "crop_cams": self.det["crop_cams"],
                "feature_model": self.feat_id, "text_template": self.text_template,
                "point_encoder": self.point_encoder, "pose_frame": (self.pose_frame or {}).get("kind", "centroid"),
                "load_s": self.load_s}

    def embedder(self):
        if self._embedder is None:
            from ..models.f2g_embed import embedder_from_index
            self._embedder = embedder_from_index(self.index["geo"], self.device)
        return self._embedder

    # ------------------------------------------------------------------ prediction
    def predict(self, views: Dict[str, Any], arm: str, skill: str, instruction: str, obj: str, samples: int = 32,
                top: int = 8, seed: int = 0, ddim_steps: Optional[int] = None, refine_pose: str = "auto",
                cameras: Optional[Sequence[str]] = None, frame0: str = "") -> Dict[str, Any]:
        """Entry prediction (``entry_vla.entry_prediction/1``) of one skill from frame-0 views (load_frame0 output)."""
        import torch
        from ..data.robotwin_entry import skill_sample
        from ..evaluation.entry_pose_eval import ranked_candidates
        if not 1 <= samples <= 256 or not 1 <= top <= samples:
            raise ValueError("need 1 <= top <= samples <= 256")
        t0 = time.time()
        n_lat0 = len(getattr(self.grounder, "latencies_s", []))   # the server keeps one grounder: count this call only
        det, targs, fn = self.det, self.targs, self.fn
        # query row in the library-skill layout (the target T_WE is unknown at prediction time)
        row = {"arm": arm, "skill": skill, "vla_instruction": instruction, "object": obj, "kind": None,
               "entry_frame": -1, "frame_rule": "prediction", "grip_open": np.nan, "skill_id": "query",
               "object_role": None, "T_WE": np.eye(4)}
        # step 1: cameras as trained, or restricted by the deployment override (recorded below)
        cloud_cams = restrict_cameras(det["cloud_cams"], arm, cameras)
        crop_cams = restrict_cameras(det["crop_cams"], arm, cameras)
        anchor = det.get("anchor_cam")
        if cameras is not None and anchor and anchor not in cameras:
            raise ValueError(f"camera override {list(cameras)} drops the anchor camera {anchor!r}")
        s = skill_sample(row, views, self.grounder, self.segmenter, cloud_cams, crop_cams,
                         text_template=self.text_template, grounding_template=det["grounding_template"],
                         n_points=self.index["params"]["n_points"], crop_size=self.index["params"]["crop_size"],
                         voxel_m=det["voxel_m"], seed=seed, anchor_cam=anchor,
                         max_anchor_dist_m=det.get("max_anchor_dist_m", 0.05))
        if s is None:
            raise RuntimeError(f"{obj!r} not detected (or no depth in its masks) at frame 0")
        # step 2: standardised text and crop features; unused crop slots are masked
        text = (self.vlm.text(str(s["instruction"])) - fn["mu_t"]) / fn["sd_t"]
        cf = self.vlm.crops(list(s["crops"]))[:targs["max_views"]]
        crop_feat = np.zeros((targs["max_views"], cf.shape[1]), np.float32)
        crop_feat[:len(cf)] = (cf - fn["mu_v"]) / fn["sd_v"]
        mask = np.arange(targs["max_views"]) < len(cf)
        # step 3 (F2G checkpoints only): object pose from the geo camera, cloud moved into the object frame
        obj_points, geo_info, T_WO, f2g, v, gmask = s["obj_points"].copy(), None, None, None, None, None
        if self.point_encoder != "pointnet" or self.pose_frame:
            geo = self.index["geo"]
            d = json.loads(str(s["detections"])).get(geo["camera"])
            if not isinstance(d, dict) or d.get("rejected"):
                raise RuntimeError(f"no usable {geo['camera']} detection of {obj!r} for F2G-Pose")
            v = views[geo["camera"]]
            gmask = np.asarray(self.segmenter.segment(v.rgb, np.asarray(d["bbox_xyxy"])), bool) & v.valid
            f2g = self.embedder().embed(v.rgb, np.where(v.valid, v.depth_m, 0.0), v.K, gmask)
            geo_info = {"camera": geo["camera"], "mask_px": int(gmask.sum()), "f2g_size_m": f2g["size_m"].round(4).tolist()}
            if self.pose_frame:
                pf = self.pose_frame
                from ..data.object_frame import POSE_FRAME_KIND, T_WO_from_camera, points_to_object
                if pf["kind"] != POSE_FRAME_KIND or pf["camera"] != geo["camera"]:
                    raise ValueError(f"unsupported pose frame {pf}")
                T_WO = T_WO_from_camera(views[pf["camera"]].T_WC, f2g["R_cam_obj"], f2g["t_cam_obj_m"])
                from ..perception.skill_decompose import SKILLS        # same rule as robotwin_entry.entry_object
                role = "target" if SKILLS.get(skill, {}).get("kind") == "place" else "object"
                as_trained = bool(pf.get("refine")) and role in (pf.get("refine_roles") or [])
                refine = {"auto": as_trained, "always": True, "never": False}[refine_pose]
                geo_info["refine_pose"] = refine_pose
                geo_info["refine_as_trained"] = as_trained
                if refine:
                    # rotate F2G's pose about its up axis so its long side lies along the cloud's long side and
                    # re-fit centre and size to the cloud (a box whose long and short sides F2G swapped is turned 90 deg)
                    from ..data.object_frame import refine_yaw_with_cloud
                    T_WO, size_fit, rinfo = refine_yaw_with_cloud(T_WO, f2g["size_m"], obj_points[:, :3] + s["centroid"])
                    geo_info["yaw_correction_deg"] = rinfo["yaw_correction_deg"]
                    geo_info["refine_info"] = rinfo
                    if rinfo.get("applied"):
                        geo_info["box_size_m"] = np.asarray(size_fit).round(4).tolist()   # cloud-fitted (x, y, z)
                obj_points[:, :3] = points_to_object(T_WO, obj_points[:, :3] + s["centroid"])
                geo_info["T_WO"] = T_WO.round(5).tolist()
        # step 4: evenly spaced points -> batch -> K DDIM samples (bf16 autocast if the run trained in bf16)
        n_store = obj_points.shape[0]
        pts = obj_points[np.linspace(0, n_store - 1, targs["n_points"]).astype(int)]
        dev = self.dev
        T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x)[None], dtype=dt, device=dev)  # noqa: E731
        batch = {"obj_points": T(pts), "centroid": T(s["centroid"]), "text_feat": T(text), "crop_feat": T(crop_feat),
                 "crop_mask": T(mask, torch.bool)}
        if self.point_encoder != "pointnet":
            feat = f2g["feature"]
            if self.index["geo"].get("frame", "camera") == "object":     # re-encode the view in F2G's object frame
                T_CO = np.eye(4)
                T_CO[:3, :3], T_CO[:3, 3] = f2g["R_cam_obj"], f2g["t_cam_obj_m"]
                feat = self.embedder().embed(v.rgb, np.where(v.valid, v.depth_m, 0.0), v.K, gmask,
                                             diagnostics=False, T_CO=T_CO)["feature_object"]
                geo_info["frame"] = "object"
            batch["geo_feat"] = T((feat - fn["mu_g"]) / fn["sd_g"])
        g = torch.Generator(device=dev).manual_seed(seed)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=targs.get("precision") == "bf16"):
            P, R = self.model.sample(batch, samples, ddim_steps or targs["ddim_steps"], targs["guidance"], g)
        P, R = P[0].float().cpu().numpy(), R[0].float().cpu().numpy()
        # output record: ranked world candidates + everything a reviewer needs to see what the model was given
        return {"format": PREDICTION_FORMAT, "backend": "robotwin", "frame0": frame0,
                "arm": arm, "skill": skill, "instruction": instruction, "object": obj,
                "model_text": str(s["instruction"]), "text_template": self.text_template, "ckpt": self.ckpt_path,
                "frame": 0, "centroid_world": s["centroid"].astype(float).tolist(),
                "detections": json.loads(str(s["detections"])),
                "n_object_points": int(s["n_obj_points_raw"]), "samples": samples,
                # the merged object cloud the model saw (RoboTwin world, up to 2048 evenly spaced points), for plots
                "object_points_world": (s["obj_points"][np.linspace(0, len(s["obj_points"]) - 1,
                                                                    min(2048, len(s["obj_points"]))).astype(int), :3]
                                        + s["centroid"]).round(4).tolist(),
                "sample_spread_m": float(np.linalg.norm(P - P.mean(0), axis=1).mean()),
                "candidates": ranked_candidates(P, R, s["centroid"], top, T_WO=T_WO), "quaternion_order": "xyzw",
                "pose_frame": (self.pose_frame or {}).get("kind", "centroid"),
                "detector": det.get("name"), "feature_model": self.feat_id,
                "point_encoder": self.point_encoder, "geo": geo_info,
                # camera override: None = the training cache's camera lists; otherwise a labeled input shift
                "camera_override": None if cameras is None else {
                    "cameras": list(cameras), "cloud_cams": cloud_cams, "crop_cams": crop_cams,
                    "trained_cloud_cams": det["cloud_cams"], "trained_crop_cams": det["crop_cams"],
                    "note": "deployment override: fewer views than training (input distribution shift)"},
                "note": "frame-0 detector+SAM2.1 object cloud (views merged, cross-view check, RGB-D) + diffusion; "
                        "no gripper head",
                "elapsed_s": round(time.time() - t0, 1),
                # time inside HTTP calls to a detector server (qwen38_sam: the Qwen3.8 server); None = local detector
                "server_s": (round(float(sum(self.grounder.latencies_s[n_lat0:])), 3)
                             if hasattr(self.grounder, "latencies_s") else None),
                "server_calls": len(getattr(self.grounder, "latencies_s", [])) - n_lat0}

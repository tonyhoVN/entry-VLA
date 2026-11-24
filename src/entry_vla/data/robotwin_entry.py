"""Entry-pose diffusion samples from RoboTwin skill libraries (one sample per single-arm skill of a demo).

Sources per RoboTwin episode (all produced elsewhere; this module only reads them):
  <libraries>/<task>/<episode>/<tag>/skill_library.json   Stage 2 skill records: id, skill, arm, object, target,
                                                          vla_instruction, label, coordination, phases
  <states>/<task>/<episode>/states.npz                    replayed simulator state: tcp_pose/<arm> (xyz + quaternion
                                                          WXYZ, world), gripper_cmd/<arm> (1 = open)
  <frame0>/<task>/<episode>/frame0_rgbd.npz               frame-0 RGB-D of every camera
                                                          (scripts/entry_model/render_robotwin_frame0_rgbd.py)

Label (target): the measured TCP of the skill's arm (states.npz) at the skill's entry frame. Frame rules:
``library_entry`` (the frame Stage 2 wrote into ``skills[i].entry``; its stored TCP must agree with states.npz within
``ENTRY_TOL_M``), or ``pre_contact_stop`` / ``first_vla_frame`` via ``entry_vla.deploy.dataset_entry.library_entries``.
Skills are grouped by kind, so a place skill that Stage 1 named "insert" (kind place) is treated as a place.
Annotation only: the library and the simulator state never feed the model inputs.

Inputs (frame 0 only, deployable): the skill's entry object (``object`` for grasp/contact skills, ``target`` for
place-kind skills: the place entry is relative to the container) is boxed by the VLM grounder and segmented by SAM in
each camera. The masked depth of all cloud cameras is back-projected and merged in the world frame; views are NOT
filtered against each other (no multi-view consistency, no clustering), only a voxel grid evens the density.
Canonical frame: p_C = p_W - centroid, R_C = R_W. Crops: padded detection boxes of the crop cameras.
Text: ``text_template`` filled with the skill's fields, e.g. "{arm} arm: {instruction}" -> "right arm: pick up the
blue mug" (caches before 2026-11-07), or "{instruction}" -> "pick up the blue mug" (arm not named). The template is
stored in the cache index and in the checkpoint; prediction reads it from there (``text_template_of``), never a
hardcoded prefix.

Cameras of the fr3-duo-soft scene: ``head`` (ego, static D435), ``left_wrist`` / ``right_wrist`` (D405, moving).
There is NO exo camera in this scene: asking for one raises an error instead of substituting another view.
``skill_wrist`` in a camera list resolves to the wrist camera of the skill's arm.
Depth comes from the simulator render (RGB-D; real depth is unconfirmed). Two-arm skills (paired entries) are not
supported by this reader and are listed as skipped.
"""

from __future__ import annotations

import glob
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..geometry.camera import backproject_to_world
from .entry_diffusion_data import voxel_grid

FRAME0_FORMAT = "entry_vla.robotwin_frame0_rgbd/1"
ROBOTWIN_CAMERAS = {"head_camera": "head", "left_camera": "left_wrist", "right_camera": "right_wrist"}
CAMERA_ROLES = {"head": "ego", "left_wrist": "wrist", "right_wrist": "wrist"}
UNAVAILABLE = {"exo": "the fr3-duo-soft RoboTwin scene has no exo camera (head = ego, plus two wrist cameras)"}
ARMS = ("left", "right")
FRAME_RULES = ("library_entry", "pre_contact_stop", "first_vla_frame")
ENTRY_TOL_M = 0.002


def library_entry_frames(lib: Dict[str, Any], tcp_wxyz: Dict[str, np.ndarray]) -> tuple:
    """({arm: [entry dicts as library_entries]}, problems) from the skills' own ``entry`` field."""
    from ..geometry.rotations import quat_to_matrix
    from ..perception.skill_decompose import SKILLS
    out, bad = {a: [] for a in tcp_wxyz}, []
    for s in lib["skills"]:
        e, arm = s.get("entry"), s.get("arm")
        if not e or arm not in tcp_wxyz or s.get("skill") not in SKILLS:
            continue
        f = int(e["frame"])
        x = np.asarray(tcp_wxyz[arm][f], np.float64)
        d = float(np.linalg.norm(x[:3] - np.asarray(e["tcp"]["pos"], np.float64)))
        if d > ENTRY_TOL_M:
            bad.append({"skill_id": s["id"], "reason": f"library entry TCP is {d * 1000:.1f} mm from states.npz at frame {f}"})
            continue
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_to_matrix(x[3:7], "wxyz"), x[:3]
        out[arm].append({"id": s["id"], "skill": s["skill"], "kind": SKILLS[s["skill"]]["kind"], "label": s.get("label"),
                         "frame": f, "frame_rule": "library_entry", "T_WE": T,
                         "vla_instruction": s.get("vla_instruction") or ""})
    for v in out.values():
        v.sort(key=lambda e: e["frame"])
    return out, bad


@dataclass
class View:
    rgb: np.ndarray          # (H, W, 3) uint8
    depth_m: np.ndarray      # (H, W) float32 metres
    valid: np.ndarray        # (H, W) bool, depth > 0
    K: np.ndarray            # (3, 3)
    T_WC: np.ndarray         # (4, 4) camera -> world, OpenCV axes (x right, y down, z forward)


def load_frame0(path: str) -> Dict[str, View]:
    z = np.load(path)
    if str(z["format"]) != FRAME0_FORMAT:
        raise ValueError(f"{path}: format {z['format']} != {FRAME0_FORMAT}")
    if str(z["depth_units"]) != "m":
        raise ValueError(f"{path}: depth_units {z['depth_units']} (expected m)")
    out = {}
    for cam in [str(c) for c in z["cameras"]]:
        d = z[f"depth/{cam}"].astype(np.float32)
        out[cam] = View(rgb=z[f"rgb/{cam}"].astype(np.uint8), depth_m=d, valid=np.isfinite(d) & (d > 0),
                        K=z[f"K/{cam}"].astype(np.float64), T_WC=z[f"T_WC/{cam}"].astype(np.float64))
    return out


def resolve_cameras(names: Sequence[str], arm: str, available: Iterable[str]) -> List[str]:
    """Camera list with ``skill_wrist`` resolved; unknown or unavailable cameras raise (no substitution)."""
    avail, out = set(available), []
    for n in names:
        if n in UNAVAILABLE:
            raise ValueError(f"camera {n!r} unsupported: {UNAVAILABLE[n]}")
        c = f"{arm}_wrist" if n == "skill_wrist" else n
        if c not in avail:
            raise ValueError(f"camera {c!r} not in the frame-0 render (has {sorted(avail)})")
        if c not in out:
            out.append(c)
    return out


def entry_object(skill: Dict[str, Any]) -> tuple:
    """(name, role) of the object the entry is taken relative to: the target for place-kind skills (the container
    or support), else the manipulated object."""
    from ..perception.skill_decompose import SKILLS
    kind = SKILLS.get(skill.get("skill"), {}).get("kind")
    if kind == "place" and skill.get("target"):
        return str(skill["target"]), "target"
    return str(skill.get("object") or "object"), "object"


def episode_split(index: int, val: Iterable[int], test: Iterable[int]) -> str:
    val, test = set(val), set(test)
    if val & test:
        raise ValueError(f"episodes in both val and test: {sorted(val & test)}")
    return "test" if index in test else "val" if index in val else "train"


def list_skill_entries(libraries: str, states: str, frame0: str, task: str, tag: str,
                       frame_rule: str = "library_entry",
                       labels: Sequence[str] = ("grounded", "accepted", "needs_review"),
                       kinds: Optional[Sequence[str]] = None) -> tuple:
    """(rows, skipped): one row per single-arm library skill with an entry frame, in episode order.

    ``tag`` may be a comma list of library tags (e.g. the entry-radius variants qwen38_cr_aug0,...): every tag's
    library of an episode gives its own rows (same frame-0 inputs, a different entry label); each row records its
    ``library_tag``."""
    from ..deploy.dataset_entry import library_entries
    if frame_rule not in FRAME_RULES:
        raise ValueError(f"frame_rule {frame_rule!r} not in {FRAME_RULES}")
    rows, skipped = [], []
    paths = [p for t in tag.split(",") for p in sorted(glob.glob(os.path.join(libraries, task, "episode_*", t.strip(),
                                                                              "skill_library.json")))]
    for path in paths:
        ep, lib_tag = path.split(os.sep)[-3], path.split(os.sep)[-2]
        st = os.path.join(states, task, ep, "states.npz")
        if not os.path.exists(st):
            skipped.append({"episode": ep, "reason": f"no states.npz ({st})"})
            continue
        lib = json.load(open(path))
        S = np.load(st)
        arms = [a for a in ARMS if f"tcp_pose/{a}" in S]
        if frame_rule == "library_entry":
            ents, bad = library_entry_frames(lib, {a: S[f"tcp_pose/{a}"] for a in arms})
            skipped += [{"episode": ep, **b} for b in bad]
        else:
            ents = library_entries(lib, {a: S[f"tcp_pose/{a}"] for a in arms},
                                   {a: S[f"gripper_cmd/{a}"] for a in arms if f"gripper_cmd/{a}" in S}, frame_rule)
        by_id = {s["id"]: s for s in lib["skills"]}
        for s in lib["skills"]:
            if s.get("arm") not in ARMS:
                skipped.append({"episode": ep, "skill_id": s.get("id"), "reason": f"arm {s.get('arm')!r}: two-arm / "
                                "unassigned skills (paired entries) are not supported by this reader"})
        for arm, lst in ents.items():
            for e in lst:
                s = by_id[e["id"]]
                why = (f"label {s.get('label')!r}" if s.get("label") not in labels else
                       f"kind {e['kind']!r}" if kinds and e["kind"] not in kinds else
                       f"coordination {s.get('coordination')!r}" if s.get("coordination", "single") != "single" else None)
                if why:
                    skipped.append({"episode": ep, "skill_id": e["id"], "reason": why})
                    continue
                name, role = entry_object(s)
                g = S[f"gripper_cmd/{arm}"][e["frame"]] if f"gripper_cmd/{arm}" in S else np.nan
                rows.append({"task": task, "episode": ep, "episode_index": int(ep.split("_")[-1]),
                             "skill_id": e["id"], "skill": e["skill"], "kind": e["kind"], "arm": arm,
                             "label": s.get("label"), "object": name, "object_role": role,
                             "vla_instruction": e["vla_instruction"] or f"{e['skill']} the {s.get('object')}",
                             "entry_frame": int(e["frame"]), "frame_rule": e["frame_rule"],
                             "T_WE": e["T_WE"], "grip_open": float(g >= 0.5) if np.isfinite(g) else np.nan,
                             "library": path, "library_tag": lib_tag, "states": st,
                             "frame0": os.path.join(frame0, task, ep, "frame0_rgbd.npz")})
    # episode order; within an episode, library tag (variant) then entry frame
    rows.sort(key=lambda r: (r["episode_index"], r["library_tag"], r["entry_frame"]))
    return rows, skipped


def crop_from_box(rgb: np.ndarray, box, crop_size: int, pad_frac: float = 0.15) -> np.ndarray:
    import cv2
    x0, y0, x1, y1 = box
    pad = pad_frac * max(x1 - x0, y1 - y0, 24)
    H, W = rgb.shape[:2]
    a0, b0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
    a1, b1 = int(min(W, x1 + pad + 1)), int(min(H, y1 + pad + 1))
    return cv2.resize(rgb[b0:b1, a0:a1], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)


def object_inputs(views: Dict[str, View], grounding_text: str, grounder, segmenter, cloud_cams: Sequence[str],
                  crop_cams: Sequence[str], n_points: int = 2048, crop_size: int = 224, voxel_m: float = 0.005,
                  min_points: int = 20, seed: int = 0, anchor_cam: Optional[str] = None,
                  max_anchor_dist_m: float = 0.05) -> Optional[Dict[str, np.ndarray]]:
    """Frame-0 object cloud (views merged, not filtered) + crops, or None if nothing was detected / no depth.

    Cross-view check (anchor_cam set): a camera's detection is rejected as a wrong object, and contributes neither
    points nor a crop, when the centroid of its back-projected mask lies more than max_anchor_dist_m outside the
    axis-aligned box of the anchor camera's points (size-aware: a partial view of a large object stays inside it). The points of the kept views are merged unfiltered. If the anchor has no detection or no depth, no
    view is rejected (recorded as "anchor_missing")."""
    dets, per_cam = {}, {}
    for cam in dict.fromkeys(tuple(crop_cams) + tuple(cloud_cams) + ((anchor_cam,) if anchor_cam else ())):
        v = views[cam]
        t0 = time.perf_counter()
        det = grounder.locate(v.rgb, grounding_text)
        locate_s = round(time.perf_counter() - t0, 4)
        if det is None:
            dets[cam] = None
            dets.setdefault("locate_s", {})[cam] = locate_s
            continue
        box = [float(x) for x in det.bbox_xyxy]
        mask = np.asarray(segmenter.segment(v.rgb, np.asarray(box)), bool)
        dets.setdefault("locate_s", {})[cam] = locate_s
        dets[cam] = {"label": det.label, "bbox_xyxy": box, "mask_px": int(mask.sum()), "role": CAMERA_ROLES.get(cam)}
        m = mask & v.valid
        P_cam = backproject_to_world(v.depth_m, v.K, v.T_WC, m) if m.any() else np.zeros((0, 3))
        per_cam[cam] = (box, m, P_cam)
        dets[cam]["centroid_world"] = P_cam.mean(0).round(4).tolist() if len(P_cam) else None
    anchor = per_cam.get(anchor_cam) if anchor_cam else None
    a_box = (anchor[2].min(0), anchor[2].max(0)) if anchor is not None and len(anchor[2]) else None
    if anchor_cam and a_box is None:
        dets["anchor_missing"] = anchor_cam
    pts, cols, crops, crop_names = [], [], [], []
    for cam, (box, m, P_cam) in per_cam.items():
        if a_box is not None and cam != anchor_cam:
            c = P_cam.mean(0) if len(P_cam) else None
            d = float(np.linalg.norm(np.maximum(0, np.maximum(a_box[0] - c, c - a_box[1])))) if c is not None else np.inf
            dets[cam]["anchor_dist_m"] = round(d, 4)
            if d > max_anchor_dist_m:
                dets[cam]["rejected"] = f"3D centroid {d:.3f} m outside the {anchor_cam} cloud box > {max_anchor_dist_m} m"
                continue
        v = views[cam]
        if cam in cloud_cams and len(P_cam):
            pts.append(P_cam)
            cols.append(v.rgb[m].astype(np.float32) / 255.0)
        if cam in crop_cams:
            crops.append(crop_from_box(v.rgb, box, crop_size))
            crop_names.append(cam)
    if not pts or not crops:
        return None
    P, C = voxel_grid(np.concatenate(pts), np.concatenate(cols), voxel_m)
    if len(P) < min_points:
        return None
    centroid = P.mean(0)
    idx = np.random.default_rng(seed).choice(len(P), n_points, replace=len(P) < n_points)
    return {"obj_points": np.concatenate([P[idx] - centroid, C[idx]], 1).astype(np.float32),
            "n_obj_points_raw": np.int32(len(P)), "centroid": centroid.astype(np.float32),
            "crops": np.stack(crops), "crop_cams": np.array(crop_names), "detections": np.array(json.dumps(dets))}


def model_text(row: Dict[str, Any], template: str) -> str:
    return template.format(arm=row["arm"], instruction=row["vla_instruction"], skill=row["skill"], object=row["object"])


def text_template_of(ckpt: Dict[str, Any], index: Dict[str, Any]) -> str:
    """Text template a checkpoint was trained with: stored in the checkpoint (since 2026-11-07), else in its cache
    index (older checkpoints: "{arm} arm: {instruction}"). Missing in both raises: no default is substituted."""
    t = ckpt.get("text_template") or index.get("text_template")
    if not t:
        raise ValueError("checkpoint and cache index carry no text_template")
    return t


def recover_instruction(text: str, template: str, fields: Dict[str, Any]) -> str:
    """Inverse of model_text: the bare VLA instruction from a filled text, given the template and the sample's other
    fields (arm, skill, object). Used to re-template caches built before vla_instruction was stored."""
    import re
    if "{instruction}" not in template:
        raise ValueError(f"template {template!r} has no {{instruction}}")
    head, tail = template.split("{instruction}", 1)
    # fill the non-instruction fields, then match the instruction as the remainder
    pat = re.escape(head.format(**fields)) + "(.*)" + re.escape(tail.format(**fields))
    m = re.fullmatch(pat, text, flags=re.S)
    if m is None:
        raise ValueError(f"{text!r} does not match template {template!r} with {fields}")
    return m.group(1)


def skill_sample(row: Dict[str, Any], views: Dict[str, View], grounder, segmenter, cloud_cams: Sequence[str],
                 crop_cams: Sequence[str], text_template: str = "{arm} arm: {instruction}",
                 grounding_template: str = "move the gripper to the {object}", **kw) -> Optional[Dict[str, np.ndarray]]:
    """Cache sample of one library skill: frame-0 inputs + entry target in the canonical frame (module doc)."""
    cloud = resolve_cameras(cloud_cams, row["arm"], views)
    crop = resolve_cameras(crop_cams, row["arm"], views)
    s = object_inputs(views, grounding_text=grounding_template.format(object=row["object"]), grounder=grounder,
                      segmenter=segmenter, cloud_cams=cloud, crop_cams=crop, **kw)
    if s is None:
        return None
    T = np.asarray(row["T_WE"], np.float64)
    s.update(instruction=np.array(model_text(row, text_template)), vla_instruction=np.array(row["vla_instruction"]),
             grounding_text=np.array(grounding_template.format(object=row["object"])),
             tgt_pos_C=(T[:3, 3] - s["centroid"]).astype(np.float32), tgt_rot=T[:3, :3].astype(np.float32),
             tgt_grip_open=np.float32(row["grip_open"]), split_frame=np.int32(row["entry_frame"]),
             frame_rule=np.array(row["frame_rule"]), arm=np.array(row["arm"]), skill=np.array(row["skill"]),
             kind=np.array(row["kind"]), object=np.array(row["object"]), object_role=np.array(row["object_role"]),
             skill_id=np.array(row["skill_id"]), cloud_cams=np.array(cloud),
             unavailable=np.array(json.dumps(UNAVAILABLE)), depth_source=np.array("simulator render (RGB-D)"))
    return s


DETECTORS = ("qwen_sam", "qwen38_sam")


def make_grounder(detector: Dict[str, Any], device: str):
    """Grounder from a cache index "detector" entry (or the cache CLI): ``qwen_sam`` = local Qwen3-VL
    (detector["vlm"]); ``qwen38_sam`` = a vLLM server (detector["server"]: base_url, model, box_scale, ...)."""
    kind = detector.get("kind", "qwen_sam")
    if kind == "qwen_sam":
        from ..perception.grounding import Qwen3VLGrounder
        return Qwen3VLGrounder(detector["vlm"], device=device)
    if kind == "qwen38_sam":
        from ..perception.server_grounding import ServerGrounder
        return ServerGrounder(**detector["server"])
    raise ValueError(f"unknown detector {kind!r}; expected one of {DETECTORS}")

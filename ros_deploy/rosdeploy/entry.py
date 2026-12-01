"""Entry-pose stage: live frame-0 RGB-D -> entry-pose diffusion model -> ranked candidates for MoveIt.

The predictor (scripts/entry_model/predict_robotwin_entry.py, run in its own env) reads the frame-0 format
``entry_vla.robotwin_frame0_rgbd/1`` (cameras head / left_wrist / right_wrist; RGB uint8, depth float32 m, K, T_WC)
and returns RoboTwin-world RoboTwin-TCP candidates (quaternion xyzw). Here the ROS cameras are written in that format
with ``T_WC = T_W_rail @ T_rail_C`` (TF), so the model sees the frame it was trained in. Candidates are mapped back
to hand_tcp goals in rail_link (frames.FrameMap).

Modes (config ``entry.mode``): server (persistent scripts/entry_model/entry_model_server.py on the GPU server,
reached through an ssh tunnel; models stay loaded, so a call pays only the inference), local (subprocess in the entry
env on this machine), ssh (copy the npz to the GPU server, run the one-shot predictor there, copy the JSON back),
file (read an existing prediction JSON; for pipeline debugging, recorded as such).

``entry.send_cameras`` (server / ssh / local): restrict the views given to the model, e.g. [head] to save time.
The full frame 0 is still saved locally; the model's training used all cameras, so the prediction records the override.
"""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import time
from typing import Tuple, Dict, List

import numpy as np

from .frames import FrameMap, T_from_pose

FRAME0_FORMAT = "entry_vla.robotwin_frame0_rgbd/1"      # = entry_vla.data.robotwin_entry.FRAME0_FORMAT
PREDICTION_FORMAT = "entry_vla.entry_prediction/1"


def capture_frame0(io, fm: FrameMap, cfg: Dict) -> Dict[str, np.ndarray]:
    """Newest RGB-D of the configured cameras in the frame-0 format (RoboTwin world extrinsics)."""
    out, names, meta = {}, [], {}
    for model_name, ros_name in cfg["entry"]["frame0_cameras"].items():
        c = io.camera(ros_name)
        if c.rgb is None or c.depth is None or c.K is None:
            raise RuntimeError(f"camera {ros_name}: rgb/depth/K missing (no substitution)")
        if c.depth.shape != c.rgb.shape[:2]:
            raise RuntimeError(f"camera {ros_name}: depth {c.depth.shape} not aligned to rgb {c.rgb.shape[:2]}")
        T_rail_C = io.camera_extrinsic(ros_name)
        out[f"rgb/{model_name}"] = c.rgb
        out[f"depth/{model_name}"] = c.depth.astype(np.float32)
        out[f"valid/{model_name}"] = c.valid
        out[f"K/{model_name}"] = c.K
        out[f"T_WC/{model_name}"] = fm.camera_W(T_rail_C)
        names.append(model_name)
        # rgb / depth stamps kept so a reviewer can see how far apart the two images were taken
        meta[model_name] = {"ros_camera": ros_name, "frame_id": c.frame_id, "rgb_stamp": c.rgb_stamp,
                            "depth_stamp": c.depth_stamp, "valid_frac": float(c.valid.mean())}
    out["cameras"] = np.array(names)
    out["format"], out["depth_units"] = np.array(FRAME0_FORMAT), np.array("m")
    out["meta_json"] = np.array(json.dumps(meta))
    return out


def save_frame0(arrays: Dict[str, np.ndarray], path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def back_project(arrays: Dict[str, np.ndarray], cam: str, stride: int = 4) -> np.ndarray:
    """World (RoboTwin) points of one camera's valid depth, every ``stride`` pixels (for a quick plot)."""
    d, v, K, T = (arrays[f"{k}/{cam}"] for k in ("depth", "valid", "K", "T_WC"))
    vv, uu = np.mgrid[0:d.shape[0]:stride, 0:d.shape[1]:stride]
    m = v[vv, uu]
    z = d[vv, uu][m]
    x = (uu[m] - K[0, 2]) / K[0, 0] * z
    y = (vv[m] - K[1, 2]) / K[1, 1] * z
    P = np.stack([x, y, z, np.ones_like(z)], 1) @ T.T
    return P[:, :3]


def scene_points(arrays: Dict[str, np.ndarray], cam: str = "head", stride: int = 3, center=None,
                 radius_m: float = 0.6) -> Tuple[np.ndarray, np.ndarray]:
    """(world points (N, 3), rgb (N, 3) uint8) of one camera's valid depth, every ``stride`` pixels; with ``center``,
    only points within ``radius_m`` of it horizontally (drops the far background of the egocentric view)."""
    d, v, K, T, rgb = (arrays[f"{k}/{cam}"] for k in ("depth", "valid", "K", "T_WC", "rgb"))
    vv, uu = np.mgrid[0:d.shape[0]:stride, 0:d.shape[1]:stride]
    m = v[vv, uu]
    z = d[vv, uu][m]
    x = (uu[m] - K[0, 2]) / K[0, 0] * z
    y = (vv[m] - K[1, 2]) / K[1, 1] * z
    P = (np.stack([x, y, z, np.ones_like(z)], 1) @ T.T)[:, :3]
    C = rgb[vv, uu][m]
    if center is not None:
        keep = np.linalg.norm(P[:, :2] - np.asarray(center, float)[:2], axis=1) < radius_m
        P, C = P[keep], C[keep]
    return P, C


def points_in_bbox(arrays: Dict[str, np.ndarray], cam: str, bbox_xyxy, stride: int = 2) -> np.ndarray:
    """World (RoboTwin) points of one camera's valid depth inside a pixel box (x0, y0, x1, y1)."""
    d, v, K, T = (arrays[f"{k}/{cam}"] for k in ("depth", "valid", "K", "T_WC"))
    x0, y0, x1, y1 = (int(round(c)) for c in bbox_xyxy)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, d.shape[1]), min(y1, d.shape[0])
    vv, uu = np.mgrid[y0:y1:stride, x0:x1:stride]
    m = v[vv, uu]
    z = d[vv, uu][m]
    x = (uu[m] - K[0, 2]) / K[0, 0] * z
    y = (vv[m] - K[1, 2]) / K[1, 1] * z
    return (np.stack([x, y, z, np.ones_like(z)], 1) @ T.T)[:, :3]


def approx_object_points(arrays: Dict[str, np.ndarray], pred: Dict, radius_m: float = 0.25) -> np.ndarray:
    """Approximate object cloud when the prediction does not carry its own: depth inside the detector boxes of the
    cameras the predictor accepted, minus the table (points within 1 cm above the dominant height of the head
    camera's view) and anything farther than ``radius_m`` from the predicted centroid. Not the model's SAM mask."""
    dets = pred.get("detections", {})
    cams = [c for c, d in dets.items() if isinstance(d, dict) and "bbox_xyxy" in d and not d.get("rejected")
            and f"depth/{c}" in arrays]
    if not cams:
        return np.zeros((0, 3))
    P = np.concatenate([points_in_bbox(arrays, c, dets[c]["bbox_xyxy"]) for c in cams])
    # table height = the most common height in the head view (1 cm bins); keep what stands above it
    Z = back_project(arrays, "head", stride=6)[:, 2] if "depth/head" in arrays else P[:, 2]
    hist, edges = np.histogram(Z, bins=np.arange(Z.min(), Z.max() + 0.01, 0.01))
    z_table = edges[int(np.argmax(hist))] + 0.005
    c = np.asarray(pred.get("centroid_world", P.mean(0)), float)
    keep = (P[:, 2] > z_table + 0.01) & (np.linalg.norm(P - c, axis=1) < radius_m)
    return P[keep]


# ------------------------------------------------------------------ predictor
class EntryPredictor:
    def __init__(self, cfg: Dict, out_dir: str):
        self.e, self.out_dir = cfg["entry"], out_dir
        self.calls: List[Dict] = []

    def _args(self, frame0: str, out: str, arm: str, skill: Dict) -> List[str]:
        m = self.e["model"]
        a = [m["python"], m["script"], "--config", m["config"], "--frame0", frame0, "--arm", arm,
             "--skill", skill["skill"], "--instruction", skill["instruction"], "--object", skill["entry_object"],
             "--out", out, "--samples", str(m["samples"]), "--top", str(m["top"]), "--device", m["device"],
             "--seed", str(m["seed"])]
        a += ["--refine-pose", str(m.get("refine_pose", "auto"))]   # F2G pose fit to the cloud (see config)
        if self.e.get("send_cameras"):                             # restricted views (recorded by the predictor)
            a += ["--cameras", ",".join(self.e["send_cameras"])]
        return a + (["--ckpt", m["ckpt"]] if m.get("ckpt") else [])

    def __call__(self, frame0_path: str, arm: str, skill: Dict, tag: str) -> Dict:
        mode = self.e["mode"]
        os.makedirs(self.out_dir, exist_ok=True)
        out = os.path.join(self.out_dir, f"{tag}.json")
        t0 = time.perf_counter()
        if mode == "file":
            pred = json.load(open(os.path.expanduser(skill["prediction_file"])))
            pred["source"] = f"file {skill['prediction_file']} (debug: not predicted from this scene)"
        elif mode == "local":
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.e["model"].get("cuda_visible_devices", "0")))
            self._run(self._args(frame0_path, out, arm, skill), env=env, cwd=os.path.expanduser(self.e["repo_root"]))
            pred = json.load(open(out))
            pred["source"] = "local subprocess"
        elif mode == "ssh":
            pred = self._ssh(self._subset_file(frame0_path, tag), out, arm, skill, tag)
            pred["source"] = f"ssh {self.e['ssh']['host']}"
        elif mode == "server":
            pred = self._server(frame0_path, arm, skill, tag)
            sv = self.e["server"]
            pred["source"] = f"entry server {sv.get('host', 'localhost')}:{sv['port']}"
        else:
            raise ValueError(f"entry.mode must be server, local, ssh or file, got {mode!r}")
        if pred.get("format") != PREDICTION_FORMAT or pred.get("quaternion_order") != "xyzw":
            raise ValueError(f"unexpected prediction format {pred.get('format')} / {pred.get('quaternion_order')}")
        pred["wall_s"] = round(time.perf_counter() - t0, 2)
        self.calls.append({"tag": tag, "mode": mode, "wall_s": pred["wall_s"]})
        json.dump(pred, open(out, "w"), indent=1)
        return pred

    def _subset_bytes(self, frame0_path: str) -> bytes:
        """Frame-0 npz restricted to entry.send_cameras (all cameras when unset), uncompressed: on the LAN sending
        ~1 MB per camera is faster than compressing it."""
        z = np.load(frame0_path)
        keep = [str(c) for c in z["cameras"]]
        if self.e.get("send_cameras"):
            missing = sorted(set(self.e["send_cameras"]) - set(keep))
            if missing:
                raise ValueError(f"entry.send_cameras {missing} not in frame 0 (has {keep})")
            keep = [c for c in keep if c in self.e["send_cameras"]]
        arr = {k: z[k] for k in z.files if "/" not in k or k.split("/", 1)[1] in keep}
        arr["cameras"] = np.array(keep)
        buf = io.BytesIO()
        np.savez(buf, **arr)
        return buf.getvalue()

    def _subset_file(self, frame0_path: str, tag: str) -> str:
        """ssh mode: the restricted frame 0 as a file to scp (the original stays untouched)."""
        if not self.e.get("send_cameras"):
            return frame0_path
        p = os.path.join(self.out_dir, f"{tag}_frame0_sent.npz")
        with open(p, "wb") as f:
            f.write(self._subset_bytes(frame0_path))
        return p

    def _server(self, frame0_path: str, arm: str, skill: Dict, tag: str) -> Dict:
        """One request to the persistent entry server (connect, predict, close: the server serves one client at a
        time, so the connection is not held between skills)."""
        sv, m = self.e["server"], self.e["model"]
        req = {"cmd": "predict", "frame0_npz": self._subset_bytes(frame0_path), "arm": arm, "skill": skill["skill"],
               "instruction": skill["instruction"], "object": skill["entry_object"], "samples": int(m["samples"]),
               "top": int(m["top"]), "seed": int(m["seed"]), "refine_pose": str(m.get("refine_pose", "auto")),
               "cameras": list(self.e["send_cameras"]) if self.e.get("send_cameras") else None,
               "ckpt": m.get("ckpt"), "tag": tag}
        t0 = time.perf_counter()
        conn = _connect(sv.get("host", "localhost"), int(sv["port"]), str(sv["authkey"]),
                        float(sv.get("connect_timeout_s", 10.0)))
        try:
            conn.send(req)
            if not conn.poll(float(self.e["timeout_s"])):
                raise TimeoutError(f"entry server did not answer in {self.e['timeout_s']} s")
            rep = conn.recv()
        finally:
            conn.close()
        if "error" in rep:
            raise RuntimeError(f"entry server: {rep['error']}")
        pred = json.loads(rep["pred_json"])
        pred["server_s"], pred["frame0"] = rep.get("server_s"), os.path.abspath(frame0_path)
        pred["request_bytes"] = len(req["frame0_npz"])
        pred["roundtrip_s"] = round(time.perf_counter() - t0, 2)
        return pred

    def _run(self, cmd, **kw):
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=float(self.e["timeout_s"]), **kw)
        if res.returncode != 0:
            raise RuntimeError(f"entry predictor failed ({res.returncode}): {(res.stderr or res.stdout)[-1500:]}")
        return res

    def _ssh(self, frame0_path, out, arm, skill, tag) -> Dict:
        s = self.e["ssh"]
        rdir = f"{s['remote_root']}/{s['remote_tmp']}"
        rf0, rout = f"{rdir}/{tag}_frame0.npz", f"{rdir}/{tag}.json"
        # copy the frame, run the predictor in the remote repo with its env, copy the JSON back
        self._run(["ssh", s["host"], f"mkdir -p {shlex.quote(rdir)}"])
        self._run(["scp", "-q", frame0_path, f"{s['host']}:{rf0}"])
        remote = " ".join(shlex.quote(x) for x in self._args(rf0, rout, arm, skill))
        cvd = self.e["model"].get("cuda_visible_devices", "0")
        self._run(["ssh", s["host"], f"cd {shlex.quote(s['remote_root'])} && CUDA_VISIBLE_DEVICES={cvd} {remote}"])
        self._run(["scp", "-q", f"{s['host']}:{rout}", out])
        return json.load(open(out))


def _connect(host: str, port: int, authkey: str, timeout_s: float):
    """multiprocessing Client with a bounded handshake: the server serves one client at a time, and Client itself
    has no timeout (a second client would wait forever)."""
    import threading
    from multiprocessing.connection import Client
    box: Dict = {}

    def _open():
        try:
            c = Client((host, port), authkey=authkey.encode())
        except BaseException as e:              # noqa: BLE001 (re-raised in the caller)
            box["err"] = e
            return
        if box.get("abandoned"):
            c.close()
        else:
            box["conn"] = c

    th = threading.Thread(target=_open, daemon=True, name="entry_connect")
    th.start()
    th.join(timeout_s)
    if th.is_alive():
        box["abandoned"] = True
        raise TimeoutError(f"entry server {host}:{port}: no handshake in {timeout_s} s (another client holds it?)")
    if "err" in box:
        raise ConnectionError(f"entry server {host}:{port} not reachable (server running? ssh tunnel open?): "
                              f"{box['err']!r}")
    return box["conn"]


def candidates(pred: Dict, fm: FrameMap, max_candidates: int) -> List[Dict]:
    """Ranked candidates: RoboTwin-world TCP (as predicted) and the hand_tcp goal in rail_link (for MoveIt)."""
    rows = []
    for c in pred["candidates"][:max_candidates]:
        T_W = T_from_pose(c["pos_world"], c["quat_xyzw"])
        rows.append({"rank": c["rank"], "T_W_rttcp": T_W, "T_rail_handtcp": fm.hand_tcp_rail(T_W),
                     "medoid_score": c.get("medoid_score")})
    return rows


def perceived_side(pred: Dict, side_rule: Dict) -> str:
    """Arm on the object's side (RoboTwin world x > 0 -> right, the rule of the RoboTwin deployment)."""
    c = pred.get("centroid_world")
    if c is None:
        raise ValueError("prediction has no centroid_world")
    return side_rule["positive"] if float(c[int(side_rule["axis"])]) > 0 else \
        ("left" if side_rule["positive"] == "right" else "right")

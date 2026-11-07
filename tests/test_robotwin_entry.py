"""RoboTwin skill-library reader for the entry-pose diffusion cache, metrics and baselines (synthetic fixtures only)."""

import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest

from entry_vla.data import robotwin_entry as rte
from entry_vla.evaluation.entry_pose_eval import nearest_demo, pose_metrics, ranked_candidates

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
T_LEN = 40


def _skill(sid, skill, arm, obj, target, vla_start, label="accepted", coordination="single"):
    return {"id": sid, "skill": skill, "arm": arm, "object": obj, "target": target, "label": label,
            "coordination": coordination, "vla_instruction": f"{skill} the {obj}",
            "phases": [{"executor": "motion_planner", "start_frame": vla_start - 5, "end_frame": vla_start - 1},
                       {"executor": "vla", "start_frame": vla_start, "end_frame": vla_start + 5}]}


def make_episode(root, ep, arm="right", n_extra=True):
    """Library + states for one episode: pick_up (frame 10) and place (frame 25) by ``arm``."""
    e = f"episode_{ep:07d}"
    skills = [_skill("S1", "pick_up", arm, "blue mug", None, 10), _skill("S2", "place", arm, "blue mug", "cardboard box", 25)]
    if n_extra:
        skills += [_skill("S3", "pick_up", "both", "tray", None, 30), _skill("S4", "pick_up", arm, "cup", None, 32, label="rejected")]
    lib_dir = os.path.join(root, "lib", "place_mug_cardbox", e, "tagv1")
    os.makedirs(lib_dir)
    json.dump({"skills": skills}, open(os.path.join(lib_dir, "skill_library.json"), "w"))
    st = os.path.join(root, "states", "place_mug_cardbox", e)
    os.makedirs(st)
    tcp = {}
    for a in ("left", "right"):
        x = np.zeros((T_LEN, 7))
        x[:, 0] = np.arange(T_LEN) * 0.01 + ep * 0.1          # x position encodes the frame (and episode)
        x[:, 3] = 1.0                                          # quaternion wxyz identity
        tcp[f"tcp_pose/{a}"] = x
        tcp[f"gripper_cmd/{a}"] = np.r_[np.ones(20), np.zeros(T_LEN - 20)]
    np.savez(os.path.join(st, "states.npz"), **tcp)
    return e


def test_list_skill_entries(tmp_path):
    make_episode(str(tmp_path), 0)
    rows, skipped = rte.list_skill_entries(str(tmp_path / "lib"), str(tmp_path / "states"), str(tmp_path / "f0"),
                                           "place_mug_cardbox", "tagv1", frame_rule="first_vla_frame")
    assert [(r["skill_id"], r["arm"], r["entry_frame"]) for r in rows] == [("S1", "right", 10), ("S2", "right", 25)]
    assert rows[0]["object"] == "blue mug" and rows[0]["object_role"] == "object"
    assert rows[1]["object"] == "cardboard box" and rows[1]["object_role"] == "target"   # place: relative to the box
    assert np.isclose(rows[1]["T_WE"][0, 3], 0.25) and rows[0]["grip_open"] == 1.0 and rows[1]["grip_open"] == 0.0
    reasons = {s.get("skill_id"): s["reason"] for s in skipped}
    assert "two-arm" in reasons["S3"] and "label" in reasons["S4"]


def test_episode_split():
    assert [rte.episode_split(i, [1], [2]) for i in (0, 1, 2)] == ["train", "val", "test"]
    with pytest.raises(ValueError):
        rte.episode_split(0, [1], [1])


# ----------------------------------------------------------------- synthetic RGB-D views
H = W = 64
K = np.array([[60.0, 0, 32], [0, 60.0, 32], [0, 0, 1]])


def view(cam_xy, obj_rows, obj_cols):
    """Camera 1 m above the table looking straight down (OpenCV axes), object top 0.1 m above the table."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [cam_xy[0], cam_xy[1], 1.0]
    d = np.full((H, W), 1.0, np.float32)
    d[obj_rows, obj_cols] = 0.9
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[obj_rows, obj_cols] = [0, 0, 255]
    return rte.View(rgb=rgb, depth_m=d, valid=d > 0, K=K, T_WC=T)


class FakeGrounder:
    def __init__(self, box):
        self.box, self.calls = box, []

    def locate(self, rgb, text):
        self.calls.append(text)
        return types.SimpleNamespace(bbox_xyxy=self.box, label="obj")


class FakeSegmenter:
    def segment(self, rgb, box):
        x0, y0, x1, y1 = [int(v) for v in box]
        m = np.zeros(rgb.shape[:2], bool)
        m[y0:y1, x0:x1] = True
        return m


def views3():
    return {"head": view((0.0, 0.0), slice(20, 30), slice(20, 30)),
            "left_wrist": view((0.0, 0.0), slice(20, 30), slice(20, 30)),
            "right_wrist": view((0.05, 0.0), slice(20, 30), slice(17, 27))}


def test_skill_sample_canonical_frame_and_cameras():
    row = {"arm": "right", "skill": "pick_up", "vla_instruction": "pick up the blue mug", "object": "blue mug",
           "kind": "grasp", "entry_frame": 10, "frame_rule": "first_vla_frame", "grip_open": 1.0, "skill_id": "S1",
           "object_role": "object", "T_WE": np.eye(4)}
    row["T_WE"][:3, 3] = [0.1, 0.2, 0.3]
    g = FakeGrounder([20, 20, 30, 30])
    s = rte.skill_sample(row, views3(), g, FakeSegmenter(), ["head"], ["head", "skill_wrist"], n_points=64,
                         crop_size=32, voxel_m=0.0)
    assert s["crop_cams"].tolist() == ["head", "right_wrist"] and s["crops"].shape == (2, 32, 32, 3)
    assert str(s["instruction"]) == "right arm: pick up the blue mug" and "blue mug" in g.calls[0]
    assert np.allclose(s["obj_points"][:, :3].mean(0), 0, atol=5e-3)              # canonical: centred
    assert np.isclose(s["centroid"][2], 0.1, atol=1e-5)                          # object top at z = 0.1
    assert np.allclose(s["tgt_pos_C"], np.array([0.1, 0.2, 0.3]) - s["centroid"], atol=1e-6)
    assert np.allclose(s["tgt_rot"], np.eye(3)) and str(s["arm"]) == "right"
    assert "exo" in json.loads(str(s["unavailable"]))


def test_views_are_merged_not_filtered():
    """A mask leak in one view (table pixels) must stay in the merged cloud: no cross-view filtering."""
    v = views3()
    one = rte.object_inputs({"head": v["head"]}, "x", FakeGrounder([20, 20, 30, 30]), FakeSegmenter(), ["head"],
                            ["head"], n_points=32, voxel_m=0.0)
    leak = rte.object_inputs({"head": v["head"], "left_wrist": v["left_wrist"]}, "x", FakeGrounder([15, 15, 35, 35]),
                             FakeSegmenter(), ["head", "left_wrist"], ["head"], n_points=32, voxel_m=0.0)
    assert int(leak["n_obj_points_raw"]) == 2 * 20 * 20 and int(one["n_obj_points_raw"]) == 10 * 10


class PerViewGrounder:
    """Returns a different box per view (keyed by the view's rgb array)."""
    def __init__(self, boxes):
        self.boxes = boxes

    def locate(self, rgb, text):
        for arr, box in self.boxes:
            if arr is rgb:
                return types.SimpleNamespace(bbox_xyxy=box, label="obj")
        return None


def test_cross_view_check_rejects_wrong_object_detection():
    """A wrist camera returning another object (3D centroid ~0.3 m from the head detection) is dropped entirely;
    a consistent wrist view is merged; without an anchor nothing is rejected."""
    v = views3()
    v["left_wrist"].depth_m[40:50, 40:50] = 0.9                                  # a second object
    g = PerViewGrounder([(v["head"].rgb, [20, 20, 30, 30]), (v["left_wrist"].rgb, [40, 40, 50, 50]),
                         (v["right_wrist"].rgb, [17, 20, 27, 30])])
    cams = ["head", "left_wrist", "right_wrist"]
    s = rte.object_inputs(v, "x", g, FakeSegmenter(), cams, cams, n_points=32, voxel_m=0.0, anchor_cam="head")
    d = json.loads(str(s["detections"]))
    assert "rejected" in d["left_wrist"] and d["left_wrist"]["anchor_dist_m"] > 0.2
    assert "rejected" not in d["right_wrist"] and d["right_wrist"]["anchor_dist_m"] < 0.01
    assert s["crop_cams"].tolist() == ["head", "right_wrist"] and int(s["n_obj_points_raw"]) == 2 * 100
    off = rte.object_inputs(v, "x", g, FakeSegmenter(), cams, cams, n_points=32, voxel_m=0.0)
    assert int(off["n_obj_points_raw"]) == 3 * 100 and len(off["crop_cams"]) == 3
    g_nohead = PerViewGrounder([(v["left_wrist"].rgb, [40, 40, 50, 50])])
    s2 = rte.object_inputs(v, "x", g_nohead, FakeSegmenter(), cams, cams, n_points=32, voxel_m=0.0, anchor_cam="head")
    assert json.loads(str(s2["detections"]))["anchor_missing"] == "head" and int(s2["n_obj_points_raw"]) == 100


def test_unavailable_and_unknown_cameras_raise():
    with pytest.raises(ValueError, match="exo"):
        rte.resolve_cameras(["exo"], "left", ["head"])
    with pytest.raises(ValueError, match="left_wrist"):
        rte.resolve_cameras(["skill_wrist"], "left", ["head"])


def test_load_frame0_roundtrip(tmp_path):
    v = views3()["head"]
    p = tmp_path / "frame0_rgbd.npz"
    np.savez(p, format=np.array(rte.FRAME0_FORMAT), depth_units=np.array("m"), cameras=np.array(["head"]),
             **{"rgb/head": v.rgb, "depth/head": v.depth_m, "K/head": v.K, "T_WC/head": v.T_WC})
    out = rte.load_frame0(str(p))
    assert out["head"].valid.all() and np.allclose(out["head"].T_WC, v.T_WC)


# ----------------------------------------------------------------- metrics and baselines
def test_pose_metrics_and_nearest_demo():
    rng = np.random.default_rng(0)
    train = {"group": np.array(["a", "a", "b"]), "centroid": np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0.0]]),
             "tgt_pos_C": np.array([[0.1, 0, 0], [0.2, 0, 0], [0.3, 0, 0.0]]), "tgt_rot": np.stack([np.eye(3)] * 3)}
    P, R, j = nearest_demo(train, np.array([[0.9, 0, 0], [0.9, 0, 0]]), np.array(["a", "b"]))
    assert j.tolist() == [1, 2]                                         # same group only
    tp = np.array([[0.2, 0, 0], [0.0, 0, 0]])
    tR = np.stack([np.eye(3)] * 2)
    S = np.repeat(tp[:, None], 5, 1) + rng.normal(0, 0.01, (2, 5, 3))
    S[:, 0] = tp + 0.3                                                  # one outlier sample
    Rs = np.broadcast_to(np.eye(3), (2, 5, 3, 3)).copy()
    Rs[0, 1] = np.diag([-1.0, -1.0, 1.0])                               # gripper pi flip: zero symmetric error
    res = pose_metrics(S, Rs, tp, tR, np.array(["a", "b"]), np.array([[0.9, 0, 0], [0.9, 0, 0]]), train)
    assert res["K"] == 5 and res["min_over_K_pos_m"] <= res["medoid_pos_m"] < 0.05
    assert res["medoid_rot_rad"] < 1e-6 and res["sample1_pos_m"] > 0.4
    assert np.isclose(res["per_group"]["a"]["nearest_demo_pos_m"], 0.0)
    cands = ranked_candidates(S[0], Rs[0], np.array([1.0, 2.0, 3.0]), 3)
    assert len(cands) == 3 and cands[0]["rank"] == 0
    assert not np.allclose(cands[0]["pos_canonical"], S[0, 0])          # the outlier is never the medoid
    assert np.allclose(np.array(cands[0]["pos_world"]) - cands[0]["pos_canonical"], [1, 2, 3])


# ----------------------------------------------------------------- cache builder end to end, dry runs
def test_build_cache_and_train_dry_run(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(REPO, "scripts", "entry_model"))
    import build_robotwin_entry_cache as b
    root = str(tmp_path)
    for ep in range(4):
        e = make_episode(root, ep, arm="left" if ep % 2 else "right", n_extra=False)
        d = os.path.join(root, "f0", "place_mug_cardbox", e)
        os.makedirs(d)
        v = views3()
        np.savez(os.path.join(d, "frame0_rgbd.npz"), format=np.array(rte.FRAME0_FORMAT), depth_units=np.array("m"),
                 cameras=np.array(list(v)), **{f"{k}/{c}": getattr(v[c], a) for c in v
                                                for k, a in (("rgb", "rgb"), ("depth", "depth_m"), ("K", "K"), ("T_WC", "T_WC"))})
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"""cache:
  libraries: {root}/lib
  tag: tagv1
  states: {root}/states
  frame0: {root}/f0
  cache: {root}/cache
  frame_rule: first_vla_frame
  val_episodes: [2]
  test_episodes: [3]
  n_points: 64
  crop_size: 32
  voxel_m: 0.0
train:
  cache: {root}/cache
  out: {root}/run
  device: cpu
  steps: 10
""")
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg)])
    a = b.build_parser().parse_args()
    assert a.val_episodes == [2] and a.frame_rule == "first_vla_frame"
    index = b.build(a, FakeGrounder([20, 20, 30, 30]), FakeSegmenter())
    assert index["sample_counts"] == {"train": 4, "val": 2, "test": 2}
    assert index["episode_counts"] == {"train": 2, "val": 1, "test": 1}
    assert index["arms_by_split"] == {"train": {"right": 1, "left": 1}, "val": {"right": 1}, "test": {"left": 1}}
    assert {e["group"] for e in index["episodes"]} == {f"place_mug_cardbox/{k}/{a_}" for k in ("grasp", "place")
                                                       for a_ in ("left", "right")}
    assert index["split_rule"]["by"] == "episode" and "exo" in index["unavailable"]
    env = {**os.environ, "PYTHONPATH": os.path.join(REPO, "src")}
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts/entry_model/train_entry_diffusion.py"),
                        "--config", str(cfg), "--dry-run"], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    assert '"dry_run": true' in r.stdout and '"device": "cpu"' in r.stdout
    assert index["detector"]["kind"] == "qwen_sam" and index["detector"]["anchor_cam"] == "head"
    assert set(index["detector_latency_s"]["per_camera"]) == {"head", "left_wrist", "right_wrist"}
    assert all("locate_s" in e for e in index["episodes"])
    # qwen38_sam: server settings recorded for predict; a separate cache path, nothing contacted in a dry run
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg), "--detector", "qwen38_sam", "--box-scale", "pixel",
                                      "--server-model", "Qwen/Qwen3.8-27B", "--cache", f"{root}/cache_q38", "--dry-run"])
    a2 = b.build_parser().parse_args()
    summ = b.build(a2)
    d = summ["detector"]
    assert d["kind"] == "qwen38_sam" and d["server"]["box_scale"] == "pixel" and d["server"]["model"] == "Qwen/Qwen3.8-27B"
    assert d["server"]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert not os.path.exists(f"{root}/cache_q38")


def test_unknown_config_key_raises(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("train:\n  stepz: 3\n")
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts/entry_model/train_entry_diffusion.py"),
                        "--config", str(cfg), "--dry-run"], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "PYTHONPATH": os.path.join(REPO, "src")})
    assert r.returncode != 0 and "stepz" in (r.stderr + r.stdout)


def test_library_entry_rule_insert_as_place_and_tcp_check(tmp_path):
    e = make_episode(str(tmp_path), 0, n_extra=False)
    p = tmp_path / "lib" / "place_mug_cardbox" / e / "tagv1" / "skill_library.json"
    lib = json.load(open(p))
    lib["skills"][1].update(skill="insert", label="grounded")            # Stage 1 named the place "insert"
    lib["skills"][0]["label"] = "grounded"
    lib["skills"][0]["entry"] = {"frame": 12, "tcp": {"pos": [0.12, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}
    lib["skills"][1]["entry"] = {"frame": 27, "tcp": {"pos": [0.27, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}
    json.dump(lib, open(p, "w"))
    rows, skipped = rte.list_skill_entries(str(tmp_path / "lib"), str(tmp_path / "states"), str(tmp_path / "f0"),
                                           "place_mug_cardbox", "tagv1")
    assert [(r["skill"], r["kind"], r["entry_frame"], r["frame_rule"]) for r in rows] == \
        [("pick_up", "grasp", 12, "library_entry"), ("insert", "place", 27, "library_entry")]
    assert rows[1]["object"] == "cardboard box" and not skipped
    lib["skills"][1]["entry"]["tcp"]["pos"] = [0.30, 0, 0]               # 3 cm off the simulator TCP: rejected
    json.dump(lib, open(p, "w"))
    rows, skipped = rte.list_skill_entries(str(tmp_path / "lib"), str(tmp_path / "states"), str(tmp_path / "f0"),
                                           "place_mug_cardbox", "tagv1")
    assert len(rows) == 1 and "mm from states.npz" in skipped[0]["reason"]


# ----------------------------------------------------------------- server detector (Qwen3.8 over vLLM), mocked
def _fake_post(answer, seen):
    def post(base_url, payload, timeout, api_key=None):
        seen.append(payload)
        return {"choices": [{"message": {"content": answer}}]}
    return post


def test_server_grounder_box_scales_and_payload():
    from entry_vla.perception.server_grounding import ServerGrounder, parse_box_answer
    img = np.zeros((480, 640, 3), np.uint8)
    seen = []
    g = ServerGrounder(model="m", box_scale="norm1000", post=_fake_post(
        '```json\n[{"bbox_2d": [100, 500, 200, 1000], "label": "mug"}]\n```', seen),
        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    d = g.locate(img, "move the gripper to the mug")
    assert np.allclose(d.bbox_xyxy, [64, 240, 128, 479]) and d.label == "mug" and len(g.latencies_s) == 1
    p = seen[0]
    assert p["model"] == "m" and p["chat_template_kwargs"] == {"enable_thinking": False} and p["temperature"] == 0.0
    assert p["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "move the gripper to the mug" in p["messages"][0]["content"][1]["text"]
    gp = ServerGrounder(model="m", box_scale="pixel", post=_fake_post('[{"bbox_2d": [10, 20, 700, 30]}]', []))
    assert np.allclose(gp.locate(img, "x").bbox_xyxy, [10, 20, 639, 30])
    assert ServerGrounder(model="m", post=_fake_post("no box here", [])).locate(img, "x") is None
    assert parse_box_answer('[{"bbox_2d": [0, 0, 500, 500]}]', 640, 480, "norm1000")[0].bbox_xyxy[2] == 320
    with pytest.raises(ValueError, match="box_scale"):
        ServerGrounder(model="m", box_scale="relative", post=_fake_post("", []))


def test_make_grounder_dispatch():
    g = rte.make_grounder({"kind": "qwen38_sam", "server": {"model": "m", "box_scale": "pixel",
                                                            "post": _fake_post("[]", [])}}, "cpu")
    assert type(g).__name__ == "ServerGrounder" and g.box_scale == "pixel"
    with pytest.raises(ValueError, match="unknown detector"):
        rte.make_grounder({"kind": "yolo"}, "cpu")


# ----------------------------------------------------------------- F2G-Pose shape feature (pure-torch ops, model option)
def test_f2g_torch_ops_match_reference():
    torch = pytest.importorskip("torch")
    from entry_vla.models import f2g_embed as fe
    g = torch.Generator().manual_seed(0)
    x = torch.rand(2, 200, 3, generator=g) - 0.5
    x[:, 5] = 0.01                                       # squared norm 3e-4 <= 1e-3: never selected by the CUDA FPS
    idx = fe.furthest_point_sample(x, 16)
    assert idx.dtype == torch.int32 and idx.shape == (2, 16) and (idx[:, 0] == 0).all()
    assert not (idx[:, 1:] == 5).any()
    for b in range(2):                                    # reference: plain-python farthest point sampling
        pts, sel, d = x[b].numpy(), [0], np.full(200, 1e10)
        skip = (pts ** 2).sum(1) <= fe.FPS_MAG_EPS
        for _ in range(15):
            d = np.minimum(d, ((pts - pts[sel[-1]]) ** 2).sum(1))
            sel.append(int(np.where(skip, -1, d).argmax()))
        assert idx[b].tolist() == sel
    f = torch.rand(2, 4, 200, generator=g)
    assert torch.equal(fe.gather_operation(f, idx), f[torch.arange(2)[:, None], :, idx.long()].permute(0, 2, 1))
    q = torch.rand(2, 7, 3, generator=g)
    dist, nn_idx = fe.three_nn(q, x)
    full = torch.cdist(q, x)
    assert torch.allclose(dist, full.topk(3, largest=False).values, atol=1e-5) and nn_idx.dtype == torch.int32
    w = torch.rand(2, 7, 3, generator=g)
    out = fe.three_interpolate(f, nn_idx, w)
    ref = sum(w[:, None, :, k] * torch.gather(f, 2, nn_idx[:, None, :, k].long().expand(-1, 4, -1)) for k in range(3))
    assert out.shape == (2, 4, 7) and torch.allclose(out, ref, atol=1e-6)
    assert fe.install_pointnet2_shim(force=True) == "torch"
    from pointnet2_ops import pointnet2_utils
    assert pointnet2_utils.furthest_point_sample is fe.furthest_point_sample


def test_entry_diffusion_point_encoder_options():
    torch = pytest.importorskip("torch")
    from entry_vla.models.entry_diffusion import EntryDiffusion, EntryDiffusionConfig
    B = 2
    batch = {"obj_points": torch.rand(B, 64, 6), "centroid": torch.rand(B, 3), "text_feat": torch.rand(B, 16),
             "crop_feat": torch.rand(B, 2, 16), "crop_mask": torch.ones(B, 2, dtype=torch.bool),
             "geo_feat": torch.rand(B, 32), "tgt_pos_C": torch.rand(B, 3), "tgt_rot": torch.eye(3).expand(B, 3, 3)}
    n_par = {}
    for pe in ("pointnet", "f2g", "both"):
        m = EntryDiffusion(EntryDiffusionConfig(vlm_dim=16, geo_dim=32, point_encoder=pe))
        assert torch.isfinite(m.loss(batch))
        P, R = m.sample(batch, n_samples=3, ddim_steps=2)
        assert P.shape == (B, 3, 3) and R.shape == (B, 3, 3, 3)
        n_par[pe] = sum(p.numel() for p in m.parameters())
    assert not hasattr(EntryDiffusion(EntryDiffusionConfig(vlm_dim=16, point_encoder="f2g")).cond, "points")
    assert n_par["both"] > n_par["pointnet"] and n_par["both"] > n_par["f2g"]
    with pytest.raises(ValueError, match="point_encoder"):
        EntryDiffusion(EntryDiffusionConfig(point_encoder="dgcnn"))


# ----------------------------------------------------------------- F2G object-pose frame
def _rand_T(rng):
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
    T[:3, 3] = rng.normal(0, 0.5, 3)
    return T


def test_object_frame_round_trip_and_metric_invariance():
    from entry_vla.data.object_frame import T_WO_from_camera, points_to_object, pose_to_object, pose_to_world
    from entry_vla.evaluation.entry_pose_eval import sym_geodesic
    rng = np.random.default_rng(3)
    T_WC, T_CO = _rand_T(rng), _rand_T(rng)
    T_WO = T_WO_from_camera(T_WC, T_CO[:3, :3], T_CO[:3, 3])
    assert np.allclose(T_WO, T_WC @ T_CO)
    T_WE = _rand_T(rng)
    p_O, R_O = pose_to_object(T_WO, T_WE[:3, 3], T_WE[:3, :3])
    assert np.allclose(np.linalg.inv(T_WO) @ T_WE, np.block([[R_O, p_O[:, None]], [np.zeros((1, 3)), 1]]))
    p_W, R_W = pose_to_world(T_WO, p_O, R_O)
    assert np.allclose(p_W, T_WE[:3, 3]) and np.allclose(R_W, T_WE[:3, :3])
    pts = rng.normal(size=(7, 3))
    assert np.allclose(points_to_object(T_WO, pts), (np.linalg.inv(T_WO) @ np.c_[pts, np.ones(7)].T).T[:, :3])
    # errors in the object frame equal world errors (same T_WO)
    T2 = _rand_T(rng)
    q_O, Q_O = pose_to_object(T_WO, T2[:3, 3], T2[:3, :3])
    assert np.isclose(np.linalg.norm(p_O - q_O), np.linalg.norm(T_WE[:3, 3] - T2[:3, 3]))
    assert np.isclose(sym_geodesic(R_O, Q_O), sym_geodesic(T_WE[:3, :3], T2[:3, :3]))
    # object-frame candidates map back to the world
    cands = ranked_candidates(p_O[None], R_O[None], np.zeros(3), 1, T_WO=T_WO)
    from scipy.spatial.transform import Rotation
    assert np.allclose(cands[0]["pos_world"], T_WE[:3, 3])
    assert np.allclose(Rotation.from_quat(cands[0]["quat_xyzw"]).as_matrix(), T_WE[:3, :3])


def test_build_object_frame_cache(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(REPO, "scripts", "entry_model"))
    import build_object_frame_cache as b
    from entry_vla.data.object_frame import pose_to_world
    rng = np.random.default_rng(4)
    src, out, f0 = (str(tmp_path / n) for n in ("src", "out", "f0"))
    os.makedirs(os.path.join(src, "t"))
    v = views3()
    T_WC = _rand_T(rng)
    os.makedirs(os.path.join(f0, "t", "ep0"))
    np.savez(os.path.join(f0, "t", "ep0", "frame0_rgbd.npz"), format=np.array(rte.FRAME0_FORMAT),
             depth_units=np.array("m"), cameras=np.array(["head"]), **{"rgb/head": v["head"].rgb,
             "depth/head": v["head"].depth_m, "K/head": v["head"].K, "T_WC/head": T_WC})
    T_CO, T_WE = _rand_T(rng), _rand_T(rng)
    c = rng.normal(size=3)
    pts = np.c_[rng.normal(size=(20, 3)), rng.random((20, 3))].astype(np.float32)
    np.savez(os.path.join(src, "t", "s.npz"), obj_points=pts, centroid=c.astype(np.float32),
             tgt_pos_C=(T_WE[:3, 3] - c).astype(np.float32), tgt_rot=T_WE[:3, :3].astype(np.float32),
             f2g_R_cam_obj=T_CO[:3, :3].astype(np.float32), f2g_t_cam_obj_m=T_CO[:3, 3].astype(np.float32))
    json.dump({"geo": {"camera": "head"}, "frame0": f0,
               "episodes": [{"task": "t", "episode": "ep0", "file": "t/s.npz", "object": "mug"}]},
              open(os.path.join(src, "index.json"), "w"))
    monkeypatch.setattr(sys, "argv", ["x", "--source", src, "--out", out])
    b.main()
    z = np.load(os.path.join(out, "t", "s.npz"))
    T_WO = T_WC @ T_CO
    assert np.allclose(z["T_WO"], T_WO, atol=1e-5)
    p_W, R_W = pose_to_world(z["T_WO"].astype(np.float64), z["tgt_pos_C"], z["tgt_rot"])
    assert np.allclose(p_W, T_WE[:3, 3], atol=1e-4) and np.allclose(R_W, T_WE[:3, :3], atol=1e-4)
    back = z["obj_points"][:, :3] @ T_WO[:3, :3].T + T_WO[:3, 3]
    assert np.allclose(back, pts[:, :3] + c, atol=1e-4) and np.allclose(z["obj_points"][:, 3:], pts[:, 3:])
    assert np.allclose(z["tgt_rot_world"], T_WE[:3, :3], atol=1e-6)
    assert json.load(open(os.path.join(out, "index.json")))["pose_frame"]["kind"] == "f2g_object"
    assert np.allclose(np.load(os.path.join(src, "t", "s.npz"))["tgt_rot"], T_WE[:3, :3], atol=1e-6)  # source untouched


def test_refine_yaw_with_cloud_fixes_a_swapped_box():
    from entry_vla.data.object_frame import refine_yaw_with_cloud
    rng = np.random.default_rng(5)
    # true box: long side 0.30 along world y, short 0.20 along world x, height 0.10, centre (0.1, 0.0, 0.75)
    c = np.array([0.1, 0.0, 0.75])
    P = c + rng.uniform(-0.5, 0.5, (4000, 3)) * [0.20, 0.30, 0.10]
    # F2G-like estimate: up = world z (object y), long axis x along world x (wrong by 90 deg), centre off by 3 cm
    R = np.stack([[1, 0, 0], [0, 0, 1], [0, -1, 0]], 1).astype(float)      # columns x_O, y_O (up), z_O
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, c + [0.03, 0, 0]
    Tr, size, info = refine_yaw_with_cloud(T, np.array([0.39, 0.07, 0.23]), P)
    assert abs(info["yaw_correction_deg"] + 90) < 1.5 and info["applied"]  # tie-break: x -> F2G's z (= -world y)
    assert np.allclose(Tr[:3, 0], [0, -1, 0], atol=1e-3)                    # long axis x now along world y
    assert np.allclose(Tr[:3, 1], [0, 0, 1])                                 # up kept
    assert np.allclose(size, [0.30, 0.10, 0.20], atol=0.01)
    assert np.linalg.norm(Tr[:3, 3] - c) < 0.005
    assert np.isclose(np.linalg.det(Tr[:3, :3]), 1)
    # already aligned estimate: no correction
    R2 = np.stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]], 1).astype(float)
    T2 = np.eye(4)
    T2[:3, :3], T2[:3, 3] = R2, c
    _, _, info2 = refine_yaw_with_cloud(T2, np.array([0.30, 0.10, 0.20]), P)
    assert abs(info2["yaw_correction_deg"]) < 1.5
    # partial view (two visible sides, L-shape) + stray points: still the right yaw
    L = np.concatenate([np.c_[rng.uniform(-.1, .1, 500), np.full(500, .15)], np.c_[np.full(500, -.1), rng.uniform(-.15, .15, 500)]])
    PL = c + np.c_[L, rng.uniform(-0.05, 0.05, 1000)]
    PL = np.concatenate([PL, c + [[0.6, 0.6, 0.0], [-0.5, 0.4, 0.1]]])
    Tl, _, infol = refine_yaw_with_cloud(T, np.array([0.39, 0.07, 0.23]), PL)
    assert abs(infol["yaw_correction_deg"] + 90) < 1.0 and infol["stray_points_dropped"] >= 2
    # near-round F2G footprint (mug): unchanged
    Tm, sm, infom = refine_yaw_with_cloud(T, np.array([0.08, 0.10, 0.09]), P)
    assert not infom["applied"] and np.allclose(Tm, T) and np.allclose(sm, [0.08, 0.10, 0.09])


def test_text_template_round_trip_and_checkpoint_precedence():
    row = {"arm": "left", "vla_instruction": "pick up the medium beige mug", "skill": "pick_up", "object": "mug"}
    fields = {k: row[k] for k in ("arm", "skill", "object")}
    for tpl, want in (("{arm} arm: {instruction}", "left arm: pick up the medium beige mug"),
                      ("{instruction}", "pick up the medium beige mug")):
        text = rte.model_text(row, tpl)
        assert text == want
        assert rte.recover_instruction(text, tpl, fields) == row["vla_instruction"]
    with pytest.raises(ValueError):                       # text from another arm does not match the template
        rte.recover_instruction("right arm: pick up the mug", "{arm} arm: {instruction}", fields)
    # the checkpoint's template wins; old checkpoints fall back to the cache index; neither -> error, no default
    assert rte.text_template_of({"text_template": "{instruction}"}, {"text_template": "{arm} arm: {instruction}"}) == "{instruction}"
    assert rte.text_template_of({}, {"text_template": "{arm} arm: {instruction}"}) == "{arm} arm: {instruction}"
    with pytest.raises(ValueError):
        rte.text_template_of({}, {})


def test_retemplate_cache_changes_only_the_text(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(REPO, "scripts", "entry_model"))
    import retemplate_entry_cache as rt
    src, out = str(tmp_path / "src"), str(tmp_path / "out")
    os.makedirs(os.path.join(src, "t"))
    pts = np.random.default_rng(0).normal(size=(10, 6)).astype(np.float32)
    eps = []
    for i, arm in enumerate(("left", "right")):
        f = f"t/s{i}.npz"
        np.savez(os.path.join(src, f), instruction=np.array(f"{arm} arm: pick up the mug"), arm=np.array(arm),
                 skill=np.array("pick_up"), object=np.array("mug"), obj_points=pts,
                 text_feat=np.zeros(4, np.float16), crop_feat=np.ones((1, 4), np.float16))
        eps.append({"file": f})
    json.dump({"text_template": "{arm} arm: {instruction}", "vlm": {"model_id": "fake"}, "episodes": eps},
              open(os.path.join(src, "index.json"), "w"))

    class FakeVLM:                                         # stands in for the frozen Qwen3-VL (no weights)
        @staticmethod
        def load(model_id, device):
            return FakeVLM()

        def text(self, s):
            return np.full(4, len(s), np.float32)

    monkeypatch.setitem(sys.modules, "entry_vla.models.vlm_features", types.SimpleNamespace(VLMFeatures=FakeVLM))
    monkeypatch.setattr(sys, "argv", ["x", "--source", src, "--out", out, "--text-template", "{instruction}"])
    rt.main()
    index = json.load(open(os.path.join(out, "index.json")))
    assert index["text_template"] == "{instruction}"
    assert index["retemplate"]["old_text_template"] == "{arm} arm: {instruction}"
    for e in eps:
        z, z0 = np.load(os.path.join(out, e["file"])), np.load(os.path.join(src, e["file"]))
        assert str(z["instruction"]) == "pick up the mug" and str(z["vla_instruction"]) == "pick up the mug"
        assert np.allclose(z["text_feat"], len("pick up the mug"))         # re-embedded from the new text
        assert np.array_equal(z["obj_points"], z0["obj_points"]) and np.array_equal(z["crop_feat"], z0["crop_feat"])
        assert str(z0["instruction"]).endswith("arm: pick up the mug")    # source untouched

#!/usr/bin/env python3
"""Execute a deployment task graph (compose_and_execute.py plan) in RoboTwin 2.0 with the fr3-duo, one episode per
demo scene, and write one record per episode.

Per skill, two phases. Motion: entry pose = LABELLED ORACLE dataset entry (the matching skill's TCP in the demo of the
same scene at the frame robotwin.entry.frame_rule picks: by default where the demo arm stops before it picks up or
places; deploy/dataset_entry.py) -> RoboTwin's cuRobo plans the transit from wherever the arm is; the
gripper keeps its last VLA command. Manipulation: the pi0.5 one-arm skill policy (wrist + head RGB, entry frame; served
by scripts/pi05/pi05_policy_server.py) runs on "<arm> arm: <VLA instruction>" (robotwin.vla_instruction=scene_library:
the command of the same demo skill, which names this scene's objects; plan: the graph's command) -> the video
monitor (Qwen, configs/deploy.yaml monitor) decides success / failure, or the library time budget runs out. A failed
skill ends the episode. Task success = RoboTwin's check_success() at the end (labelling only; no component reads it).
Open loop (execution.vla_open_loop_steps=N > 0): no monitor and no model server; every VLA phase runs N control steps
and ends unjudged; with execution.continue_on_failure=true the plan always runs to its end.
execution.wait_for_retract_same_object: the second arm on the same object starts only after the first has parked.
robotwin.arm_allocation=scene_demo: in a scene whose demo did the plan's free-arm skills (arm "any") with the other arm
(e.g. the cup starts on the left), those skills move to that arm (same LABELLED ORACLE demo); plan: the graph's arms.
The scene of episode k is RoboTwin's setup with seed.txt[k] of the demo config (same objects and poses as demo k);
--seeds runs fresh scenes (RoboTwin setup with those seeds, no demo).

Entry selectors (robotwin.entry.source), all with the same frozen policy, planner and controller:
  dataset       LABELLED ORACLE: the matching skill's entry in the demo of the same scene (frame_rule as above;
                library_entry = the Stage 2 entry frame, the entry model's label). Demo episodes only.
  predicted     the entry-pose diffusion model (scripts/entry_model/predict_robotwin_entry.py, run per skill in its own
                env) on the LIVE frame-0 RGB-D of the trial (head + both wrists, captured before the ready move; the
                backend's live_rgbd_at_reset) -> ranked candidates; the runtime plans them in order and takes the first
                that plans; rejected candidates and all-rejected skills stay in the record and the denominator.
  nearest_demo  baseline: the train demo (entry-model cache, train split) with the nearest frame-0 object centroid
                (same perception as predicted), its entry offset re-applied; next-nearest demos are the alternatives.
robotwin.arm_allocation=perceived_side: free-arm skills go to the side of the first grasp object's frame-0 centroid
(world x > 0 -> right; no demo). robotwin.policy.kind: pi05 (default) or smolvla (scripts/smolvla/smolvla_policy_server.py).
robotwin.termination: vlm (video monitor, default), gripper_event (measured finger opening only, no VLM; deploy/monitor.py
GripperEventMonitor); execution.vla_open_loop_steps > 0 still means open loop. robotwin.trials_per_scene repeats each
scene with policy / predictor seed = base seed + trial index.

Needs, on the server: the pi0.5 skill server (policy.port) and the model server (monitor) running; run in the
robotwin env from the entry-VLA root:
  CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robotwin/bin/python scripts/deploy/run_robotwin_deploy.py \\
      --graph runs/deploy/hanging_mug/ep0/task_graph.json --out runs/deploy/hanging_mug/robotwin
  ... --episodes 0 robotwin.video=false          # one episode, no video
  ... --dry-run     # config, graph and the dataset entry of every node in every episode; no simulator, no servers
  ... --episodes 0 execution.vla_open_loop_steps=100 execution.continue_on_failure=true   # open loop, no monitor
  ... --config configs/deploy_place_mug_cardbox.yaml --smoke-steps 5   # 1 reset (no ready move) + live frame-0
      RGB-D + 5 hold steps of the first scene; writes smoke_frame0_rgbd.npz in --out; no policy, no predictor
Outputs in --out: episode_<k>.json (scheduler record + seed + labels), episode_<k>.mp4 (head | left wrist | right
wrist per control step; transit steps last longer than VLA steps), episode_<k>_cams.npz (per frame: step, camera K
and T_WC), episode_<k>_annotated.mp4 (skill, phase and entry pose overlays; annotate_deploy_video.py), summary.json. Summarise with
scripts/deploy/summarize_deploy.py.
"""

import argparse
import copy
import importlib.util
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)
from entry_vla.deploy import task_graph as tg  # noqa: E402
from entry_vla.deploy.dataset_entry import FRAME_RULES, DatasetEntryPredictor, match_node  # noqa: E402
from entry_vla.utils.config import load_config  # noqa: E402
from annotate_deploy_video import annotate as annotate_video  # noqa: E402

DEFAULT_CONFIG = os.path.join(REPO, "configs", "deploy.yaml")
LABELS = ["RoboTwin 2.0 sim, fr3-duo, RGB only", "entry: LABELLED ORACLE dataset entry from the demo of the same scene",
          "scenes = pi0.5 training episodes (seen)", "transit: RoboTwin cuRobo (table-only collision world)",
          "VLA: pi0.5 one-arm skill LoRA (wrist + head RGB, entry frame)", "termination: video monitor (VLM)",
          "task success: simulator predicate, labelling only"]


ENTRY_SOURCES = ("dataset", "predicted", "nearest_demo")
ARM_ALLOCATIONS = ("plan", "scene_demo", "perceived_side")


def entry_source(cfg):
    return cfg["robotwin"]["entry"].get("source", "dataset")


def needs_perception(cfg):
    """Frame-0 RGB-D + the entry predictor's perception: learned / nearest-demo entries, or perceived-side arms."""
    return entry_source(cfg) != "dataset" or cfg["robotwin"].get("arm_allocation", "plan") == "perceived_side"


def labels(cfg):
    ex, rt = cfg["execution"], cfg["robotwin"]
    out = list(LABELS)
    src = entry_source(cfg)
    if "soft" in str(rt.get("task_config", "")):
        out[0] = "RoboTwin 2.0 sim, fr3-duo-soft, policy RGB only"
    if needs_perception(cfg):
        out[0] += "; frame-0 RGB-D (simulator depth) for the entry perception"
    if src != "dataset":
        out[1] = ("entry: PREDICTED by the entry-pose diffusion model from the live frame-0 RGB-D (head + both wrists; "
                  "simulator depth) + instruction; ranked candidates, first one the planner accepts"
                  if src == "predicted" else
                  "entry: BASELINE nearest train demo by frame-0 object centroid (same perception), ranked alternatives")
    if rt.get("seeds"):
        out[2] = "scenes = fresh RoboTwin seeds (no demo; not in the collection seeds)"
    elif rt.get("scene_label"):
        out[2] = rt["scene_label"]
    if rt["policy"].get("kind", "pi05") == "smolvla":
        out[4] = "VLA: SmolVLA one-arm skill fine-tune (wrist + head RGB, entry frame = measured TCP at the handoff)"
    if rt.get("termination", "vlm") == "gripper_event" and not ex.get("vla_open_loop_steps"):
        out[5] = "termination: gripper-event rule on the measured finger opening (no VLM, no simulator state)"
    if ex.get("vla_open_loop_steps"):
        out[out.index("termination: video monitor (VLM)")] = (
            f"termination: OPEN LOOP, {ex['vla_open_loop_steps']} VLA control steps per skill, no monitor, skill "
            "outcomes unjudged" + ("; plan runs to its end" if ex.get("continue_on_failure") else ""))
    rule = cfg["robotwin"]["entry"].get("frame_rule", "first_vla_frame")
    if src == "dataset":
        out.append("entry frame: " + {"pre_contact_stop": "where the demo arm stops before it picks up or places "
                                                          "(pre_contact_stop)",
                                      "library_entry": "Stage 2 entry frame of the demo skill (library_entry)"}.get(
            rule, "first VLA frame of the demo skill"))
    if cfg["robotwin"].get("vla_instruction", "plan") == "scene_library":
        out.append("VLA instruction: per arm, the command of the demo skill that gives the entry (same LABELLED ORACLE "
                   "demo of this scene)")
    if cfg["robotwin"].get("arm_allocation", "plan") == "scene_demo":
        out.append("arms: skills the plan left to either arm use the arm of the same LABELLED ORACLE demo")
    if cfg["robotwin"].get("arm_allocation", "plan") == "perceived_side":
        out.append("arms: skills the plan left to either arm use the side of the first grasp object's frame-0 "
                   "centroid (perception, no demo)")
    out.append("motion phase keeps the gripper command of the arm's previous VLA phase")
    comp = cfg["robotwin"].get("compute")
    if comp:
        out.append(f"compute: local robot computer = {comp['local']}; server = {comp['server']}")
    if cfg["robotwin"]["backend"].get("ready_joints") is not None:
        out.append("start and retreat: joint-space move to the fr3 ready configuration (no collision check)")
    if ex.get("lift_after_grasp_m"):
        out.append(f"rule: after a pick the arm lifts {ex['lift_after_grasp_m']:.2f} m before its next skill")
    if ex.get("wait_for_retract_same_object"):
        out.append("rule: a skill sharing an object or target with the other arm's skill waits until that skill is done and the arm has parked (lift + home)")
    return out


def eps_range(s):
    out = []
    for part in str(s).split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def rel(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def entry_paths(rt, ep):
    e, name = rt["entry"], f"episode_{ep:07d}"
    return (rel(os.path.join(e["libraries"], rt["task"], name, e["tag"], "skill_library.json")),
            rel(os.path.join(e["states"], rt["task"], name, "states.npz")))


def check(cfg, eps, seeds=None):
    rt, ex, errs = cfg["robotwin"], cfg["execution"], []
    src = entry_source(cfg)
    tile = rt.get("video_tile") or (320, 240)
    if len(tile) != 2 or not all(isinstance(v, int) and 64 <= v <= 1920 and v % 2 == 0 for v in tile):
        errs.append("robotwin.video_tile: [width, height], even ints in [64, 1920]")
    if rt.get("video_crf") is not None and not 0 <= int(rt["video_crf"]) <= 51:
        errs.append("robotwin.video_crf: null (mp4v) or an H.264 CRF in [0, 51]")
    hd = rt.get("video_hd") or {}
    if hd.get("enabled") and hd.get("view", "overview") not in ("overview", "fixed"):
        errs.append("robotwin.video_hd.view: overview | fixed")
    if seeds:
        if len(seeds) > 100 or min(seeds) < 0:
            errs.append("seeds: 1-100 non-negative RoboTwin seeds")
        if src == "dataset" or rt.get("vla_instruction", "plan") == "scene_library" \
                or rt.get("arm_allocation", "plan") == "scene_demo":
            errs.append("fresh seeds have no demo: entry.source dataset, vla_instruction scene_library and "
                        "arm_allocation scene_demo need demo episodes")
        bad = sorted(set(seeds) & set(rt.get("collection_seeds") or []))
        if bad:
            errs.append(f"seeds {bad} are collection seeds (robotwin.collection_seeds), not fresh")
    elif not eps or len(eps) > 20 or min(eps) < 0:
        errs.append("episodes: 1-20 demo episode indices")
    if src not in ENTRY_SOURCES:
        errs.append(f"robotwin.entry.source in {ENTRY_SOURCES}")
    if not 1 <= int(rt.get("trials_per_scene", 1)) <= 20:
        errs.append("robotwin.trials_per_scene in [1, 20]")
    if rt["policy"].get("kind", "pi05") not in ("pi05", "smolvla"):
        errs.append("robotwin.policy.kind: pi05 or smolvla")
    if rt.get("termination", "vlm") not in ("vlm", "gripper_event"):
        errs.append("robotwin.termination: vlm or gripper_event")
    if needs_perception(cfg):
        em = rt.get("entry_model") or {}
        for k in ("python", "script", "config", "device"):
            if not em.get(k):
                errs.append(f"robotwin.entry_model.{k} is required for the frame-0 perception (entry.source={src}, "
                            f"arm_allocation={rt.get('arm_allocation', 'plan')})")
        if not 1 <= int(em.get("max_candidates", 8)) <= 32:
            errs.append("robotwin.entry_model.max_candidates in [1, 32]")
        if src == "nearest_demo" and not em.get("train_cache"):
            errs.append("robotwin.entry_model.train_cache is required for nearest_demo")
    if not 1 <= rt["backend"]["steps_per_action"] <= 100:
        errs.append("robotwin.backend.steps_per_action in [1, 100]")
    if not (1 <= ex["n_action_steps"] <= 64 and 1 <= ex["max_total_steps"] <= 5000):
        errs.append("execution.n_action_steps in [1, 64], max_total_steps in [1, 5000]")
    if rt["entry"].get("frame_rule", "first_vla_frame") not in FRAME_RULES:
        errs.append(f"robotwin.entry.frame_rule in {FRAME_RULES}")
    if rt.get("arm_allocation", "plan") not in ARM_ALLOCATIONS:
        errs.append(f"robotwin.arm_allocation in {ARM_ALLOCATIONS}")

    if rt.get("vla_instruction", "plan") not in ("plan", "scene_library"):
        errs.append("robotwin.vla_instruction: plan or scene_library")
    if not 0 <= ex.get("vla_open_loop_steps", 0) <= 1000:
        errs.append("execution.vla_open_loop_steps in [0, 1000] (0 = monitor)")
    if errs:
        raise SystemExit("config errors:\n- " + "\n- ".join(errs))


def swap_free_arms(graph):
    """Copy of ``graph`` with every node the plan left to either arm (arm "any") moved to the other arm."""
    other = {"left": "right", "right": "left"}
    g = tg.TaskGraph.from_dict(copy.deepcopy(graph.to_dict()))
    for n in g.nodes:
        if n.get("arm") == "any":
            n["arms"] = [other[a] for a in n["arms"]]
    return g


def scene_entries(graph, rt, ep):
    """(DatasetEntryPredictor, {node: {arm: matched demo skill or None}}, [(node, arm) without an entry])."""
    lib, states = entry_paths(rt, ep)
    entry = DatasetEntryPredictor(graph, lib, states, rt["entry"].get("frame_rule", "first_vla_frame"))
    m = {n["id"]: {arm: (lambda e: e and f"{e['id']} {e['skill']} f{e['frame']}")(
        match_node(graph, n, arm, entry.entries)) for arm in n["arms"]} for n in graph.nodes}
    return entry, m, [(nid, arm) for nid, v in m.items() for arm, e in v.items() if e is None]


def scene_graph(graph, entry, mode):
    """The graph for one scene: with mode scene_library every node gets ``vla_instruction_by_arm`` from the demo skill
    that also gives its entry (DatasetEntryPredictor.instructions); with mode plan the graph is used as it is."""
    if mode == "plan":
        return graph
    g = tg.TaskGraph.from_dict(copy.deepcopy(graph.to_dict()))
    for n in g.nodes:
        n["vla_instruction_by_arm"] = entry.instructions(n)
        n["vla_instruction_source"] = "scene_library"
    return g


class VideoSink:
    """Mosaic video (one frame per observation) plus, per frame, the control step, each camera's K (scaled to the
    tile, robotwin.video_tile, default 320 x 240) and T_WC, each arm's measured TCP (T_WE/<arm>) and, from the oracle
    diagnostics, each task actor's position (actor/<name>, labelling only), saved to ``<video>_cams.npz`` on release
    (annotate_deploy_video.py). ``crf``: H.264 at that CRF (robotwin.video_crf), else mp4v. ``hd``: optional callable
    () -> (rgb, K, T_WC) of an extra scene camera (robotwin.video_hd; visualisation only), written to <video>_hd.mp4 with
    its own <video>_hd_cams.npz (camera "hd")."""

    def __init__(self, path, fps, cams, tile=(320, 240), crf=None, hd=None):
        import cv2
        from entry_vla.utils.video_writer import VideoWriter
        self.cv2, self.path, self.cams, self.tile, self.hd = cv2, path, cams, (int(tile[0]), int(tile[1])), hd
        self.fps, self.crf, self.VideoWriter = fps, crf, VideoWriter
        self.w = VideoWriter(path, fps, (self.tile[0] * len(cams), self.tile[1]), crf)
        self.meta = {"step": [], **{f"K/{c}": [] for c in cams}, **{f"T_WC/{c}": [] for c in cams},
                     "T_WE/left": [], "T_WE/right": []}
        self.hd_path = os.path.splitext(path)[0] + "_hd.mp4"
        self.hd_w, self.hd_meta = None, {"step": [], "K/hd": [], "T_WC/hd": [], "T_WE/left": [], "T_WE/right": []}

    def __call__(self, obs):
        cv2 = self.cv2
        tw, th = self.tile
        fs = th / 240.0
        tiles = [cv2.resize(obs.cameras[c].rgb, (tw, th), interpolation=cv2.INTER_AREA) for c in self.cams]
        img = cv2.cvtColor(cv2.hconcat(tiles), cv2.COLOR_RGB2BGR)
        cv2.putText(img, f"step {obs.step}  t={obs.time:.2f}s", (int(6 * fs), int(18 * fs)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * fs, (255, 255, 255), max(1, round(fs)), cv2.LINE_AA)
        self.w.write(img)
        self.meta["step"].append(obs.step)
        for c in self.cams:
            cam = obs.cameras[c]
            S = np.diag([tw / cam.width, th / cam.height, 1.0])
            self.meta[f"K/{c}"].append(S @ cam.K)
            self.meta[f"T_WC/{c}"].append(cam.T_WC)
        for a in ("left", "right"):
            self.meta[f"T_WE/{a}"].append(obs.arms[a].T_WE)
        for k, v in ((obs.oracle.get("diagnostics") or {}).get("actor_xyz") or {}).items():
            self.meta.setdefault(f"actor/{k}", []).append(v)
        if self.hd is not None:
            rgb, K, T_WC = self.hd()
            if self.hd_w is None:
                self.hd_w = self.VideoWriter(self.hd_path, self.fps, (rgb.shape[1], rgb.shape[0]), self.crf)
            self.hd_w.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            for k, v in (("step", obs.step), ("K/hd", K), ("T_WC/hd", T_WC), ("T_WE/left", obs.arms["left"].T_WE),
                         ("T_WE/right", obs.arms["right"].T_WE)):
                self.hd_meta[k].append(v)

    def release(self):
        self.w.release()
        n = len(self.meta["step"])
        np.savez(os.path.splitext(self.path)[0] + "_cams.npz", cameras=np.array(self.cams),
                 **{k: np.asarray(v) for k, v in self.meta.items() if len(v) == n})
        if self.hd_w is not None:
            self.hd_w.release()
            np.savez(os.path.splitext(self.hd_path)[0] + "_cams.npz", cameras=np.array(["hd"]),
                     **{k: np.asarray(v) for k, v in self.hd_meta.items()})


def scene_list(cfg, a):
    """([{scene, episode, seed}], demo episodes, fresh seeds). --seeds / robotwin.seeds: fresh RoboTwin seeds (no demo);
    else demo episodes (--episodes / robotwin.episodes), whose seeds come from the demo seed.txt."""
    rt = cfg["robotwin"]
    seeds = eps_range(a.seeds) if a.seeds else (eps_range(rt["seeds"]) if rt.get("seeds") else None)
    if seeds:
        return [{"scene": f"seed_{s}", "episode": None, "seed": s, "seed_source": "fresh"} for s in seeds], [], seeds
    eps = eps_range(a.episodes or rt["episodes"])
    return [{"scene": f"episode_{e}", "episode": e, "seed": None, "seed_source": "demo_episode"} for e in eps], eps, None


def read_seed_file(path):
    with open(path) as fh:
        return [int(s) for s in fh.read().split()]


def needs_dataset(rt, scene):
    """The scene's demo is read: dataset entries, demo instructions or demo arms."""
    return scene["episode"] is not None and (rt["entry"].get("source", "dataset") == "dataset"
                                             or rt.get("vla_instruction", "plan") == "scene_library"
                                             or rt.get("arm_allocation", "plan") == "scene_demo")


def prepare_scene(graph, rt, scene, verbose=True):
    """(graph for this scene, DatasetEntryPredictor or None) before the simulator starts."""
    if not needs_dataset(rt, scene):
        return graph, None
    ep, g = scene["episode"], graph
    entry, m, missing = scene_entries(g, rt, ep)
    if missing and rt.get("arm_allocation", "plan") == "scene_demo":
        g2 = swap_free_arms(graph)
        e2, m2, missing2 = scene_entries(g2, rt, ep)
        if not missing2:
            g, entry, m, missing = g2, e2, m2, missing2
            if verbose:
                print(f"episode {ep}: free-arm skills moved to the demo's arm")
    if verbose:
        print(f"episode {ep}: {m}")
    if missing and rt["entry"].get("source", "dataset") == "dataset" and rt.get("arm_allocation") != "perceived_side":
        msg = f"episode {ep}: no dataset entry for {missing}"
        if verbose:                                         # before the run: stop
            raise SystemExit(msg)
        raise RuntimeError(msg)                             # inside a trial: recorded as that trial's error
    g = scene_graph(g, entry, rt.get("vla_instruction", "plan")) if not missing else g
    return g, entry


def arm_swap_for_side(graph, side_info):
    """The graph with free-arm skills on the perceived side (unchanged if the plan's arm already is that side)."""
    if side_info is None or side_info["side"] == side_info["plan_arm"]:
        return graph, False
    return swap_free_arms(graph), True


def make_entry_model(cfg, a):
    from entry_vla.deploy.entry_selectors import SubprocessEntryModel
    em = cfg["robotwin"]["entry_model"]
    return SubprocessEntryModel(os.path.expanduser(em["python"]), rel(em["script"]), rel(em["config"]),
                                rel(em["ckpt"]) if em.get("ckpt") else None, os.path.join(a.out, "entry_predictions"),
                                em["device"], int(em.get("samples", 32)), int(em.get("top", 8)), int(em.get("seed", 0)),
                                float(em.get("timeout_s", 900)), em.get("cuda_visible_devices"), REPO)


def make_policy(cfg, mon):
    pol = cfg["robotwin"]["policy"]
    if pol.get("kind", "pi05") == "smolvla":
        from entry_vla.deploy.smolvla_skill_client import SmolVLASkillArmPolicy, connect
        call = connect(pol["port"], pol["authkey"])
        info = call({"cmd": "info"}, pol["timeout_s"])
        want = os.path.realpath(rel(pol["checkpoint"]))
        if os.path.realpath(info.get("checkpoint", "")) != want:
            raise SystemExit(f"SmolVLA server serves {info.get('checkpoint')}, config asks for {want}")
        return SmolVLASkillArmPolicy(call, pol["checkpoint"], head_camera=mon["views"]["ego"][0],
                                     wrist_cameras=mon["views"]["wrist"], gripper_threshold=pol["gripper_threshold"],
                                     timeout_s=pol["timeout_s"], server_info=info, frame=pol.get("frame"),
                                     gripper_state=pol.get("gripper_state"))
    from entry_vla.deploy.pi05_skill_client import Pi05SkillArmPolicy
    return Pi05SkillArmPolicy(pol["port"], pol["authkey"], pol["checkpoint"], head_camera=mon["views"]["ego"][0],
                              wrist_cameras=mon["views"]["wrist"], gripper_threshold=pol["gripper_threshold"],
                              timeout_s=pol["timeout_s"], frame=pol.get("frame"))


def smoke(env, args, a, cfg, scenes):
    """At most 1 reset (no ready move) + live frame-0 RGB-D + ``a.smoke_steps`` hold steps; no policy, no predictor."""
    from entry_vla.data.robotwin_entry import load_frame0
    from entry_vla.sim.contracts import ARMS, BimanualTcpCommand
    from entry_vla.sim.robotwin.deploy_backend import RoboTwinDeployBackend
    bc = dict(cfg["robotwin"]["backend"], ready_joints=None, live_rgbd_at_reset=True)
    args.update(need_plan=False, render_freq=0, save_data=False)       # hold steps never plan: no cuRobo load
    sc = scenes[0]
    backend = RoboTwinDeployBackend(env, args, bc)
    t0 = time.time()
    obs = backend.reset(seed=sc["seed"], episode=sc["episode"] or 0)
    path = backend.save_frame0(os.path.join(a.out, "smoke_frame0_rgbd.npz"))
    views = load_frame0(path)
    rep = {"scene": sc["scene"], "seed": sc["seed"], "frame0": path, "reset_s": round(time.time() - t0, 1),
           "cameras": {c: {"rgb": list(v.rgb.shape), "depth_dtype": str(v.depth_m.dtype),
                           "valid_frac": round(float(v.valid.mean()), 4),
                           "depth_m_range": [round(float(v.depth_m[v.valid].min()), 4),
                                             round(float(v.depth_m[v.valid].max()), 4)] if v.valid.any() else None,
                           "K_fx": round(float(v.K[0, 0]), 2), "T_WC_det": round(float(np.linalg.det(v.T_WC[:3, :3])), 4)}
                       for c, v in views.items()},
           "obs_depth_attached": {n: c.depth is not None for n, c in obs.cameras.items()}}
    hold = BimanualTcpCommand({x: obs.arms[x].T_WE.copy() for x in ARMS}, {x: 1.0 for x in ARMS})
    drift = []
    for _ in range(a.smoke_steps):
        obs = backend.step(hold, obs).obs
        drift.append(max(float(np.linalg.norm(obs.arms[x].T_WE[:3, 3] - hold.T_WE[x][:3, 3])) for x in ARMS))
    rep.update(steps=a.smoke_steps, tcp_drift_m=[round(d, 5) for d in drift], step_depth_attached=any(
        c.depth is not None for c in obs.cameras.values()), task_success_after=bool(obs.oracle["success"]))
    print("SMOKE " + json.dumps(rep), flush=True)
    with open(os.path.join(a.out, "smoke.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    backend.close()


def deploy(env, args, a, cfg, graphs, scenes, entries):
    from compose_and_execute import model_backend
    from entry_vla.deploy.entry_selectors import (NearestDemoEntryPredictor, PredictedEntryPredictor, _FramePerception,
                                                  load_train_demos, perceived_side)
    from entry_vla.deploy.monitor import GripperEventMonitor, NoMonitor, VideoMonitor
    from entry_vla.deploy.runtime import ExecConfig, Scheduler
    from entry_vla.evaluation.deploy_metrics import markdown as metrics_md, summarize as metrics
    from entry_vla.sim.robotwin.deploy_backend import RoboTwinCuroboPlanner, RoboTwinDeployBackend

    if a.smoke_steps:
        return smoke(env, args, a, cfg, scenes)
    rt, mon = cfg["robotwin"], cfg["monitor"]
    src, perceive = entry_source(cfg), needs_perception(cfg)
    args.update(need_plan=True, render_freq=0, save_data=False)
    demo_seeds = read_seed_file(rel(rt["seed_file"]) if rt.get("seed_file") else os.path.join(args["save_path"], "seed.txt")) \
        if any(s["episode"] is not None for s in scenes) else []
    bc = dict(rt["backend"], live_rgbd_at_reset=bool(rt["backend"].get("live_rgbd_at_reset", False) or perceive))
    backend = RoboTwinDeployBackend(env, args, bc)
    planner = RoboTwinCuroboPlanner(backend)
    policy = make_policy(cfg, mon)
    frame0 = {"path": None}
    model = make_entry_model(cfg, a) if perceive else None
    em = rt.get("entry_model") or {}
    learned = None
    if src == "predicted":
        learned = PredictedEntryPredictor(model, lambda: frame0["path"], int(em.get("max_candidates", 8)), model.describe())
    elif src == "nearest_demo":
        learned = NearestDemoEntryPredictor(model, lambda: frame0["path"], load_train_demos(rel(em["train_cache"])),
                                            rt["task"], int(em.get("max_candidates", 8)), rel(em["train_cache"]))
    side_perception = learned.perception if learned is not None else (
        _FramePerception(model, lambda: frame0["path"]) if perceive else None)
    open_loop = bool(cfg["execution"].get("vla_open_loop_steps"))
    term = "open_loop" if open_loop else rt.get("termination", "vlm")
    vlm = model_backend(cfg, "monitor", a.base_url, **mon.get("generation", {})) if term == "vlm" else None

    def make_monitor():
        if term == "open_loop":
            return NoMonitor()
        if term == "gripper_event":
            return GripperEventMonitor(**(rt.get("gripper_event") or {}))
        return VideoMonitor(vlm, mon["views"], mon["period_s"], mon["window_s"], mon["frames_per_view"],
                            mon["max_side"], mon["confirm_success"], mon["confirm_failure"], mon["context"],
                            mon["retries"])

    ex = ExecConfig(**cfg["execution"])
    cams = [mon["views"]["ego"][0], mon["views"]["wrist"]["left"], mon["views"]["wrist"]["right"]]
    fps = 1.0 / (rt["backend"]["steps_per_action"] * 0.004)
    trials = int(rt.get("trials_per_scene", 1))
    base_seed = int(rt["policy"].get("seed", 0))
    summary, records = [], []
    for sc in scenes:
        seed = sc["seed"] if sc["seed"] is not None else demo_seeds[sc["episode"]]
        for t in range(trials):
            key = sc["scene"] + (f"_t{t}" if trials > 1 or sc["episode"] is None else "")
            t0, writer, out, side, g = time.time(), None, {}, None, graphs[sc["scene"]]
            policy.log.clear()
            if hasattr(policy, "trial_seed"):
                policy.trial_seed = base_seed + t
            if model is not None:
                model.seed = int(em.get("seed", 0)) + t
            for p in (learned, side_perception):
                if p is not None:
                    p.new_trial()
            try:
                if rt["video"]:
                    hd = None
                    if (rt.get("video_hd") or {}).get("enabled"):
                        from entry_vla.sim.robotwin.hd_camera import HDSceneCamera
                        hd_cam = HDSceneCamera(rt["video_hd"])
                        hd = lambda: hd_cam(backend.env)  # noqa: E731
                    backend.frame_sink = writer = VideoSink(os.path.join(a.out, f"{key}.mp4"), fps, cams,
                                                            tile=rt.get("video_tile") or (320, 240),
                                                            crf=rt.get("video_crf"), hd=hd)
                obs = backend.reset(seed=seed, episode=sc["episode"] if sc["episode"] is not None else 0)
                if perceive:
                    frame0["path"] = backend.save_frame0(os.path.join(a.out, f"{key}_frame0_rgbd.npz"))
                entry = learned if learned is not None else entries[sc["scene"]]
                if rt.get("arm_allocation", "plan") == "perceived_side":
                    side = perceived_side(side_perception.query, g, **(rt.get("side_rule") or {}))
                    g, swapped = arm_swap_for_side(g, side)
                    side = dict(side or {}, swapped=swapped)
                    if swapped and learned is None:          # dataset entry on the other arm: re-match in the demo
                        g, entry = prepare_scene(g, dict(rt, arm_allocation="plan"), sc, verbose=False)
                if entry is None:
                    raise RuntimeError(f"{sc['scene']}: no entry selector")
                out = Scheduler(g, entry, planner, policy, make_monitor, ex).run(backend, obs)
            except Exception:
                out = {"error": traceback.format_exc(), "terminated_by": "error"}
                print(out["error"], flush=True)
            finally:
                if writer is not None:
                    writer.release()
                    backend.frame_sink = None
            out["ready_at_start"] = dict(backend.ready_info)
            out.update({"scene": sc["scene"], "episode": sc["episode"], "trial": t, "seed": seed,
                        "seed_source": sc["seed_source"], "entry_condition": src, "termination": term,
                        "arm_side": side, "frame0_rgbd": frame0["path"] if perceive else None,
                        "graph_arms": {n["id"]: n["arms"] for n in g.nodes},
                        "vla_instructions": {n["id"]: n.get("vla_instruction_by_arm") or n["vla_instruction"]
                                             for n in g.nodes},
                        "task": rt["task"], "task_config": rt["task_config"], "graph": os.path.abspath(a.graph),
                        "labels": labels(cfg), "wall_time_s": round(time.time() - t0, 1),
                        "policy_checkpoint": rt["policy"]["checkpoint"], "policy_kind": rt["policy"].get("kind", "pi05"),
                        "policy_queries": list(policy.log),
                        "entry_predictor_calls": list(model.calls) if model is not None else []})
            if model is not None:
                model.calls.clear()
            path = os.path.join(a.out, f"{key}.json")
            with open(path, "w") as fh:
                json.dump(out, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
            records.append(json.load(open(path)))
            if writer is not None:
                jobs = [(writer.path, f"{key}_annotated.mp4")]
                if writer.hd_w is not None:
                    jobs.append((writer.hd_path, f"{key}_hd_annotated.mp4"))
                for vin, vout in jobs:
                    try:
                        n = annotate_video(records[-1], vin, os.path.splitext(vin)[0] + "_cams.npz",
                                           os.path.join(a.out, vout), crf=rt.get("video_crf"))
                        print(f"annotated video {vout}: {n} frames", flush=True)
                    except Exception:
                        print(traceback.format_exc(), flush=True)
            row = {"scene": sc["scene"], "trial": t, "seed": seed,
                   "task_success": out.get("task_success_predicate", {}).get("value"),
                   "all_skills_succeeded": out.get("all_skills_succeeded"), "terminated_by": out.get("terminated_by"),
                   "skills": {r["id"]: r.get("terminated_by") for r in out.get("skills", [])},
                   "wall_time_s": out["wall_time_s"]}
            summary.append(row)
            print(json.dumps(row), flush=True)
            try:
                backend.close()
            except Exception:
                print(traceback.format_exc(), flush=True)
    m = metrics(records)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump({"episodes": summary, "metrics": m, "labels": labels(cfg), "config": cfg}, fh, indent=1)
    with open(os.path.join(a.out, "metrics.md"), "w") as fh:
        fh.write(metrics_md(f"{rt['task']}: entry {src}", m) + "\n\nLabels: " + "; ".join(labels(cfg)) + "\n")
    print(metrics_md(f"{rt['task']}: entry {src}", m), flush=True)
    close = getattr(policy, "close", None)
    if callable(close):
        close()
    print("ALL_DONE", flush=True)


def dry_run_checks(cfg, scenes):
    """Paths the run will need (no models, no simulator)."""
    rt, out = cfg["robotwin"], {}
    pol = rt["policy"]
    out["policy"] = {"kind": pol.get("kind", "pi05"), "checkpoint": pol["checkpoint"],
                     "exists_here": os.path.exists(rel(pol["checkpoint"]))}
    if needs_perception(cfg):
        em = rt["entry_model"]
        out["entry_model"] = {k: {"path": em[k], "exists_here": os.path.exists(rel(em[k]))}
                              for k in ("script", "config", "ckpt", "train_cache") if em.get(k)}
        out["entry_model"]["python_exists_here"] = os.path.exists(os.path.expanduser(em["python"]))
    if rt.get("seed_file"):
        sf = rel(rt["seed_file"])
        seeds = read_seed_file(sf) if os.path.exists(sf) else None
        out["scene_seeds"] = {s["scene"]: (s["seed"] if s["seed"] is not None else
                                           (seeds[s["episode"]] if seeds and s["episode"] < len(seeds) else "?"))
                              for s in scenes}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", required=True, help="task_graph.json from compose_and_execute.py plan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--episodes", default=None, help="demo episodes, e.g. 0-9 or 0,3 (default: robotwin.episodes)")
    ap.add_argument("--seeds", default=None, help="fresh RoboTwin seeds instead of demo episodes, e.g. 100-109")
    ap.add_argument("--base-url", default=None, help="model server URL for the monitor (default: video_segment.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="check config, graph and dataset entries only")
    ap.add_argument("--smoke-steps", type=int, default=0,
                    help="1-5: one reset of the first scene (no ready move), live frame-0 RGB-D, N hold steps, exit")
    ap.add_argument("overrides", nargs="*", help="dotted key=value config overrides")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    rt = cfg["robotwin"]
    scenes, eps, seeds = scene_list(cfg, a)
    if seeds:
        rt["seeds"] = ",".join(map(str, seeds))          # recorded in the config dump and the labels
    check(cfg, eps, seeds)
    if not 0 <= a.smoke_steps <= 5:
        raise SystemExit("--smoke-steps in [0, 5]")
    graph = tg.TaskGraph.from_dict(json.load(open(a.graph)))
    entries, graphs = {}, {}
    for sc in scenes:
        if a.smoke_steps:
            graphs[sc["scene"]], entries[sc["scene"]] = graph, None
            continue
        graphs[sc["scene"]], entries[sc["scene"]] = prepare_scene(graph, rt, sc)
        g = graphs[sc["scene"]]
        print(f"{sc['scene']} arms:", {n["id"]: n["arms"] for n in g.nodes}, "VLA instructions:",
              {n["id"]: n.get("vla_instruction_by_arm") or n["vla_instruction"] for n in g.nodes})
    print("vla timeouts (s):", {n["id"]: (n.get("library") or {}).get("vla_timeout_s") for n in graph.nodes})
    print("entry source:", entry_source(cfg), "| arm allocation:", rt.get("arm_allocation", "plan"),
          "| policy:", rt["policy"].get("kind", "pi05"), "| termination:",
          "open_loop" if cfg["execution"].get("vla_open_loop_steps") else rt.get("termination", "vlm"),
          "| trials per scene:", rt.get("trials_per_scene", 1))
    print("labels:", labels(cfg))
    if a.dry_run:
        print("checks:", json.dumps(dry_run_checks(cfg, scenes)))
        print("dry run: config, graph and scene entries valid; no simulator, no servers, no models")
        return
    a.out = os.path.abspath(a.out)
    a.graph = os.path.abspath(a.graph)
    os.makedirs(a.out, exist_ok=True)
    if a.smoke_steps and scenes[0]["seed"] is None:
        scenes[0]["seed"] = read_seed_file(rel(rt["seed_file"]))[scenes[0]["episode"]] if rt.get("seed_file") else None
        if scenes[0]["seed"] is None:
            raise SystemExit("--smoke-steps on a demo episode needs robotwin.seed_file (or use --seeds)")
    root = rel(rt["root"])
    cd_path = os.path.join(root, "scripts", "collect_data.py")
    os.chdir(root)
    sys.path[:0] = [root, os.path.join(root, "scripts")]
    spec = importlib.util.spec_from_file_location("robotwin_collect_data", cd_path)
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    cd.run = lambda env, args: deploy(env, args, a, cfg, graphs, scenes, entries)
    cd.main(task_name=rt["task"], task_config=rt["task_config"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""LeRobot dataset of the manipulation (VLA) phases of the RoboTwin fr3-duo skill libraries, for a single-arm pi0.5
(openpi) fine-tune on RGB only: the skill arm's wrist camera + the egocentric head camera (no depth). Which arm runs a skill is decided elsewhere (arm allocation, later): every
segment is one arm's own view and motion, and left and right arm segments share one coordinate convention.

Source per RoboTwin episode (frame i of all three == replay / HDF5 frame i; the HDF5 drops the replay's last frame):
  <libraries>/<task>/<episode>/<tag>/skill_library.json   skills, their arm, vla_instruction and phases
  <states>/<task>/<episode>/states.npz                    tcp_pose/<arm> (xyz + quat wxyz, world), gripper_cmd/<arm>
                                                          (1 = open), finger_qpos/<arm>, sim_time_s
  HDF5 from states.json save_path (or <raw>/<task>/fr3_duo/data/episode_<i>.hdf5): vision/cam_<arm>_wrist/colors,
                                                          vision/cam_head/colors
Segment = one maximal run of consecutive phases with executor "vla" of one skill record (a dual skill has one record
per arm, so it gives one segment per arm). One LeRobot episode per segment, at the native control rate (one step =
one RoboTwin frame, 0.06 s; --fps only labels it).
Per step k of a segment:
  wrist     the skill arm's wrist RGB (uint8), resized to --image-hw (default 240 x 320, aspect kept)
  head      the egocentric head camera RGB (same size; shows both arms), unless --cameras wrist
  state     (10,) measured TCP [xyz, rot6d (R[:, :2] row-major, pi05_rlbench.rot6d_xvla), gripper closedness =
            1 - opening / max opening (measured, continuous)]
  actions   (10,) derived target: measured TCP at k + 1 (the last step repeats its own pose), and the commanded
            gripper (1 = close, from gripper_cmd < 0.5)
  task      the skill's vla_instruction, prefixed with the arm ("right arm: pick up the yellow bottle ...") so the
            policy knows which arm in the head view it drives (arm allocation sets it at run time); --no-arm-prompt
            drops the prefix
--frame entry (default): positions and rotations in the frame of the segment's first TCP (the entry / handoff pose,
pi05_rlbench.to_entry_frame), so left and right arm data look alike; --frame world keeps the world frame (absolute
TCP poses; the arm prefix of the prompt then tells left from right). The frame is written to the index ("frame").
--pre-entry-frames K (default 0): each segment starts K frames before its entry frame, clamped at the start of the
phase just before the entry (the planner transit), at the end of the arm's previous VLA run + 1 and at frame 0, so the
policy also sees states approaching the entry. Those frames keep the recorded gripper command (open before a grasp);
in --frame entry the reference stays the entry TCP (not the first exported frame). The index records per segment
entry_frame (the handoff) and pre_entry_frames (rows 0..pre_entry_frames-1 of the LeRobot episode are pre-entry),
so evaluations can drop them. --full-episode (bare-VLA baseline): one LeRobot episode per acting arm over the whole
demo (frames 0..last, planner and VLA phases alike), prompted with the episode's task instruction (library
"instruction"); combine with --frame world. --min/--max-frames act on the entry..end length, so K does not change which segments
are kept.
Split by RoboTwin episode (scene seed), never by frame: --split val takes --val-eps, --split test takes --test-eps
(default none), train the rest. --skill-alias renames skill labels in the index (e.g. insert=place).
Other robots / libraries: --libraries, --states, --labels (e.g. grounded for the fr3-duo-soft s2gt libraries).
Skills come from the simulator-contact decomposition (Stage 2 on simulator contacts; Stage 3 label kept in the index).
A segment index (task, episode, seed, skill id, arm, label, coordination, frames) is written to
<HF_LEROBOT_HOME>/<repo-id>_segments.json.

Run on the server from the entry-VLA root in the openpi venv (has lerobot, h5py, cv2):
  HF_LEROBOT_HOME=data/pi05 HF_HUB_OFFLINE=1 ~/ws_tony/openpi/.venv/bin/python \\
      scripts/pi05/export_pi05_skill_lerobot.py --split train --repo-id local/robotwin_skill_wristhead_train
  ... --split val --repo-id local/robotwin_skill_wristhead_val
  ... --dry-run          # segment counts and lengths only (no images read, no dataset written)
"""

import argparse
import collections
import glob
import json
import os
import re
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from pi05_rlbench import quat_xyzw_to_R, rot6d_xvla, to_entry_frame  # noqa: E402

ARMS = ("left", "right")


def eps_range(s):
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def vla_runs(skill):
    """[(start_frame, end_frame)] of the maximal runs of consecutive vla phases of one skill record (inclusive)."""
    runs = []
    for p in skill.get("phases", []):
        if p["executor"] != "vla":
            continue
        if runs and p["start_frame"] <= runs[-1][1] + 1:
            runs[-1][1] = max(runs[-1][1], p["end_frame"])
        else:
            runs.append([p["start_frame"], p["end_frame"]])
    return [tuple(r) for r in runs]


def tcp10(tcp_wxyz, closed):
    """(T, 7) xyz + quat wxyz and (T,) gripper value -> (T, 10) [xyz, rot6d, gripper]."""
    q = np.asarray(tcp_wxyz, np.float64)
    R = [quat_xyzw_to_R(np.r_[x[4:7], x[3]]) for x in q]
    return np.concatenate([q[:, :3], np.stack([rot6d_xvla(r) for r in R]), np.asarray(closed, np.float64)[:, None]],
                          1).astype(np.float32)


def segment_arrays(S, arm, s, e, finger_max, frame="entry", entry_k=0, gripper_cmd="binary"):
    """state (n, 10), actions (n, 10) for frames s..e (inclusive) of one arm from a states.npz mapping.
    frame "entry": expressed in the TCP of row entry_k (frame s + entry_k, the handoff); "world": unchanged.
    gripper_cmd "binary": action gripper = 1 (close) where the command < 0.5, else 0; "continuous": the command as
    closedness 1 - command (recorded command 1 = open, so a teleop trigger half pressed gives 0.5), clipped to [0, 1]."""
    if gripper_cmd not in ("binary", "continuous"):
        raise ValueError(f"gripper_cmd must be binary or continuous, got {gripper_cmd!r}")
    if frame not in ("entry", "world"):
        raise ValueError(f"frame must be entry or world, got {frame!r}")
    if not 0 <= entry_k <= e - s:
        raise ValueError(f"entry_k {entry_k} outside the segment {s}..{e}")
    tcp = S[f"tcp_pose/{arm}"][s:e + 1]
    opening = np.asarray(S[f"finger_qpos/{arm}"][s:e + 1]).sum(1)
    closedness = np.clip(1.0 - opening / (2 * finger_max), 0.0, 1.0)
    cmd = np.asarray(S[f"gripper_cmd/{arm}"][s:e + 1], np.float64)
    # commanded gripper as closedness: thresholded (binary) or the raw command (continuous)
    cmd_closed = (cmd < 0.5).astype(np.float64) if gripper_cmd == "binary" else np.clip(1.0 - cmd, 0.0, 1.0)
    state = tcp10(tcp, closedness)
    target = tcp10(np.r_[tcp[1:], tcp[-1:]], np.r_[cmd_closed[1:], cmd_closed[-1:]])
    if frame == "entry":
        entry = state[entry_k].copy()
        state, target = to_entry_frame(entry, state), to_entry_frame(entry, target)
    return state, target


def arm_vla_runs(lib):
    """{arm: sorted [(start, end)]} of the VLA runs of every skill record in a library (any label)."""
    out = collections.defaultdict(list)
    for sk in lib.get("skills", []):
        out[sk.get("arm")] += vla_runs(sk)
    return {a: sorted(r) for a, r in out.items()}


def pre_entry_start(entry, skill, arm_runs, k):
    """First exported frame for a VLA run entered at frame ``entry`` with up to ``k`` pre-entry frames.

    Lower bounds: frame 0, the start of the skill phase that ends right before the entry (the transit), and the
    frame after the end of the same arm's previous VLA run (any skill). Returns (start, lower bound, phase name)."""
    lo, prev_phase = 0, None
    for p in skill.get("phases", []):
        if p["end_frame"] < entry and (prev_phase is None or p["end_frame"] > prev_phase["end_frame"]):
            prev_phase = p
    if prev_phase is not None:
        lo = max(lo, int(prev_phase["start_frame"]))
    for s, e in arm_runs:
        if e < entry:
            lo = max(lo, int(e) + 1)
    name = prev_phase.get("name", prev_phase.get("phase")) if prev_phase is not None else None
    return max(lo, entry - int(k)), lo, name


def split_of(i, val_eps, test_eps):
    """'val' | 'test' | 'train' for RoboTwin episode index i (val and test must not overlap)."""
    if val_eps & test_eps:
        raise ValueError(f"val and test episodes overlap: {sorted(val_eps & test_eps)}")
    return "val" if i in val_eps else "test" if i in test_eps else "train"


# An arm-naming phrase in a VLM instruction ("... with the left arm", "... using the right hand"). Only the phrase
# that names the acting arm is removed; scene words like "the left shoe" or "on the left of the table" stay, because
# they describe the object or goal place, not which arm moves.
ARM_PHRASE = re.compile(r"\s*,?\s*\b(?:with|using|by)\s+(?:the\s+)?(?:left|right)\s+(?:arm|hand|gripper)\b", re.I)
ARM_WORD = re.compile(r"\b(?:left|right)\s+(?:arm|hand|gripper)\b", re.I)


def strip_arm_phrase(prompt):
    """Prompt without its arm-naming phrase(s), whitespace collapsed. Raises if an arm name is still left over
    (a phrasing this rule does not cover), so a prompt that names the arm never reaches a no-arm dataset."""
    out = " ".join(ARM_PHRASE.sub("", prompt).split())
    if ARM_WORD.search(out):
        raise ValueError(f"prompt still names an arm after stripping: {prompt!r} -> {out!r}")
    return out


def parse_alias(s):
    return dict(kv.split("=", 1) for kv in s.split(",") if kv)


def full_episode_segments(lib, task, ep, i, st, n_frames):
    """--full-episode: one segment per arm that runs any skill, frames 0..n_frames-1 (no phase split), prompted with
    the episode's task instruction. The library only names the acting arm(s); its phases are not used."""
    out = []
    for arm in sorted({sk.get("arm") for sk in lib.get("skills", []) if sk.get("arm") in ARMS}):
        out.append({"task": task, "episode": ep, "episode_index": i, "states": st, "skill_id": None, "run": 0,
                    "skill": "full_episode", "arm": arm, "label": None, "coordination": None,
                    "prompt": lib.get("instruction") or task, "start_frame": 0, "end_frame": int(n_frames) - 1,
                    "entry_frame": 0, "pre_entry_frames": 0, "pre_entry_lower_bound": 0, "pre_entry_phase": None})
    return out


def prompt_of(sk, a):
    """Skill prompt: the VLM vla_instruction (or the skill name); --strip-arm-phrases removes "with the left arm"."""
    p = sk.get("vla_instruction") or sk["skill"]
    return strip_arm_phrase(p) if getattr(a, "strip_arm_phrases", False) else p


def collect(a):
    """Segments of the requested split, without reading images."""
    val_eps, test_eps = eps_range(a.val_eps), eps_range(a.test_eps) if a.test_eps else set()
    alias = parse_alias(a.skill_alias)
    labels = set(a.labels.split(","))
    coords = set(a.coordination.split(","))
    segs, skipped, kept_train = [], collections.Counter(), set()
    # --tag may list several libraries (comma-separated, e.g. entry-radius variants of the same demos): each library
    # adds its own segments; the split is still by episode, so a demo's variants all land in the same split
    # numeric episode order within each task (a plain string sort puts episode_10 before episode_2, so
    # --max-train-eps would not keep the first N episodes by index)
    def _ep_key(p):
        task, ep = p.split(os.sep)[-4:-2]
        return task, int(ep.split("_")[-1])
    paths = [p for tag in a.tag.split(",") for p in
             sorted(glob.glob(os.path.join(a.libraries, "*", "episode_*", tag, "skill_library.json")), key=_ep_key)]
    for path in paths:
        task, ep = path.split(os.sep)[-4:-2]
        if a.tasks and task not in a.tasks.split(","):
            continue
        i = int(ep.split("_")[-1])
        if split_of(i, val_eps, test_eps) != a.split:
            continue
        st = os.path.join(a.states, task, ep)
        if not os.path.exists(os.path.join(st, "states.npz")):
            skipped["no_states"] += 1
            continue
        # --max-train-eps N: keep only the first N train episodes (ascending index), so data-scaling subsets are nested
        key = (task, i)
        if a.split == "train" and getattr(a, "max_train_eps", 0) and key not in kept_train:
            if len(kept_train) >= a.max_train_eps:
                skipped["beyond_max_train_eps"] += 1
                continue
            kept_train.add(key)
        lib = json.load(open(path))
        if getattr(a, "full_episode", False):
            # whole demo, frames 0..last; the state length bounds it (the HDF5 bound is applied at export)
            n = len(np.load(os.path.join(st, "states.npz"))[f"tcp_pose/{ARMS[0]}"])
            segs += full_episode_segments(lib, task, ep, i, st, n)
            continue
        runs_of_arm = arm_vla_runs(lib)
        for sk in lib["skills"]:
            runs = vla_runs(sk)
            if not runs:
                skipped["no_vla_phase"] += 1
                continue
            if sk.get("label") not in labels:
                skipped[f"label_{sk.get('label')}"] += 1
                continue
            if sk.get("coordination", "single") not in coords:
                skipped[f"coordination_{sk.get('coordination')}"] += 1
                continue
            for r, (s, e) in enumerate(runs):
                s0, lo, prev = pre_entry_start(s, sk, runs_of_arm.get(sk["arm"], []), getattr(a, "pre_entry_frames", 0))
                segs.append({"task": task, "episode": ep, "episode_index": i, "states": st, "skill_id": sk["id"],
                             "run": r, "skill": alias.get(sk["skill"], sk["skill"]), "arm": sk["arm"], "label": sk.get("label"),
                             "coordination": sk.get("coordination"), "prompt": prompt_of(sk, a),
                             "start_frame": int(s0), "end_frame": int(e), "entry_frame": int(s),
                             "pre_entry_frames": int(s - s0), "pre_entry_lower_bound": int(lo),
                             "pre_entry_phase": prev, "library_tag": path.split(os.sep)[-2]})
    return segs, skipped


def hdf5_path(st, task, ep, raw):
    J = json.load(open(os.path.join(st, "states.json")))
    p = os.path.join(J.get("save_path", ""), "data", f"{ep}.hdf5")
    return p if os.path.exists(p) else os.path.join(raw, task, "fr3_duo", "data", f"{ep}.hdf5"), J.get("seed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--libraries", default="data/entry_process/skill_library")
    ap.add_argument("--tag", default="qwen38_skill_v1", help="library tag; comma-separated = several libraries combined")
    ap.add_argument("--states", default="data/entry_process/robotwin_states")
    ap.add_argument("--raw", default="data/raw/robotwin/demo_robodojo_fr3duo")
    ap.add_argument("--tasks", default="", help="comma-separated RoboTwin tasks (default: all with a library)")
    ap.add_argument("--split", choices=("train", "val", "test"), required=True)
    ap.add_argument("--val-eps", default="18-19", help="RoboTwin episode indices held out as val (scene seeds)")
    ap.add_argument("--test-eps", default="", help="RoboTwin episode indices held out as test (default none)")
    ap.add_argument("--skill-alias", default="", help="index skill renames, e.g. insert=place")
    ap.add_argument("--labels", default="accepted,needs_review",
                    help="skill labels to keep (both are grounded on simulator contacts; needs_review = Stage 3 "
                         "did not confirm it)")
    ap.add_argument("--coordination", default="single,dual_parallel,dual_same_object")
    ap.add_argument("--frame", choices=("entry", "world"), default="entry",
                    help="entry: the segment's entry TCP frame (relative); world: absolute world-frame TCP")
    ap.add_argument("--pre-entry-frames", type=int, default=0,
                    help="start segments up to this many frames before the entry (0 = at the entry)")
    ap.add_argument("--cameras", default="wrist,head", help="wrist (skill arm) and/or head (egocentric)")
    ap.add_argument("--no-arm-prompt", action="store_true", help="prompt without the 'left arm: ' prefix")
    ap.add_argument("--strip-arm-phrases", action="store_true",
                    help="also remove arm-naming phrases inside the instruction ('with the left arm'); scene words "
                         "('the left shoe', 'on the left') stay; errors if an arm name would remain")
    ap.add_argument("--image-hw", type=int, nargs=2, default=[240, 320], metavar=("H", "W"))
    ap.add_argument("--fps", type=int, default=17, help="LeRobot fps label (RoboTwin frames are 0.06 s apart)")
    ap.add_argument("--min-frames", type=int, default=5, help="drop segments shorter than this")
    ap.add_argument("--max-frames", type=int, default=300,
                    help="drop segments longer than this (0 = keep all); the long tail is open_microwave demos whose "
                         "expert retries the door for up to ~90 s, which would otherwise be ~1/3 of all frames")
    ap.add_argument("--finger-max-opening", type=float, default=0.04, help="m per finger (configs/event_segment.yaml)")
    ap.add_argument("--gripper-cmd", choices=("binary", "continuous"), default="binary",
                    help="action gripper: thresholded command (1 = close) or the continuous command as closedness")
    ap.add_argument("--step-s", type=float, default=0.06, help="seconds per frame, recorded in the index "
                    "(RoboTwin 0.06; real teleop rosbags ~0.067 = 15 Hz EGO frames)")
    ap.add_argument("--max-segments", type=int, default=0, help="0 = all (small values for a smoke test)")
    ap.add_argument("--repo-id", default=None, help="local LeRobot repo id under $HF_LEROBOT_HOME")
    ap.add_argument("--max-train-eps", type=int, default=0,
                    help="train split only: keep the first N train episodes by index (0 = all); nested subsets for data scaling")
    ap.add_argument("--full-episode", action="store_true",
                    help="bare-VLA baseline: one segment per acting arm over the whole demo (no phase split), task "
                         "instruction as prompt; use with --frame world")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.full_episode and a.pre_entry_frames:
        ap.error("--full-episode starts at frame 0; --pre-entry-frames does not apply")
    if not 0 <= a.pre_entry_frames <= 100:
        ap.error("--pre-entry-frames must be in [0, 100]")
    segs, skipped = collect(a)
    n = lambda s: s["end_frame"] - s["entry_frame"] + 1  # noqa: E731   entry..end, independent of the pre-entry option
    short = [s for s in segs if n(s) < a.min_frames]
    long_ = [s for s in segs if a.max_frames and n(s) > a.max_frames]
    segs = [s for s in segs if n(s) >= a.min_frames and not (a.max_frames and n(s) > a.max_frames)]
    if a.max_segments:
        segs = segs[:a.max_segments]
    lens = np.array([s["end_frame"] - s["start_frame"] + 1 for s in segs])
    pre = np.array([s["pre_entry_frames"] for s in segs])
    count = lambda k: dict(collections.Counter(s[k] for s in segs).most_common())  # noqa: E731
    print(json.dumps({"split": a.split, "segments": len(segs), "frames": int(lens.sum()) if len(segs) else 0,
                      "len_min_med_max": [int(lens.min()), int(np.median(lens)), int(lens.max())] if len(segs) else [],
                      "frame": a.frame, "pre_entry_frames_requested": a.pre_entry_frames,
                      "pre_entry_added": {"total": int(pre.sum()) if len(segs) else 0,
                                          "per_segment": dict(sorted(collections.Counter(pre.tolist()).items())),
                                          "clamped_segments": int((pre < a.pre_entry_frames).sum()) if len(segs) else 0,
                                          "phase_before_entry": count("pre_entry_phase")},
                      "episodes": len({(s["task"], s["episode"]) for s in segs}), "dropped_short": len(short),
                      "dropped_long": dict(collections.Counter(s["task"] for s in long_)),
                      "skipped": dict(skipped), "arm": count("arm"), "skill": count("skill"), "label": count("label"),
                      "coordination": count("coordination"), "task": count("task"),
                      # prompts still naming an arm ("left arm") vs only a scene side ("on the left")
                      "prompts_naming_arm": sum(bool(ARM_WORD.search(s["prompt"])) for s in segs),
                      "prompts_with_left_right_word": sum(bool(re.search(r"\b(left|right)\b", s["prompt"], re.I))
                                                          for s in segs)}, indent=1))
    if a.dry_run:
        return
    if not a.repo_id:
        ap.error("--repo-id is required unless --dry-run")
    import cv2
    import h5py
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    out = HF_LEROBOT_HOME / a.repo_id
    if out.exists():
        shutil.rmtree(out)
    H, W = a.image_hw
    cams = a.cameras.split(",")
    feats = {**{c: {"dtype": "image", "shape": (H, W, 3), "names": ["height", "width", "channel"]} for c in cams},
             "state": {"dtype": "float32", "shape": (10,), "names": ["state"]},
             "actions": {"dtype": "float32", "shape": (10,), "names": ["actions"]}}
    ds = LeRobotDataset.create(repo_id=a.repo_id, robot_type="fr3", fps=a.fps, features=feats,
                               image_writer_threads=8, image_writer_processes=4)
    index, n_frames = [], 0
    by_ep = collections.defaultdict(list)
    for s in segs:
        by_ep[(s["task"], s["episode"], s["states"])].append(s)
    for (task, ep, st), group in by_ep.items():
        S = np.load(os.path.join(st, "states.npz"))
        h5, seed = hdf5_path(st, task, ep, a.raw)
        with h5py.File(h5, "r") as f:
            for s in group:
                arm = s["arm"]
                colors = {c: f[f"vision/cam_{arm}_wrist/colors" if c == "wrist" else "vision/cam_head/colors"]
                          for c in cams}
                e = min(s["end_frame"], min(len(v) for v in colors.values()) - 1)   # the HDF5 drops the last frame
                state, actions = segment_arrays(S, arm, s["start_frame"], e, a.finger_max_opening, a.frame,
                                                s["pre_entry_frames"], a.gripper_cmd)
                prompt = s["prompt"] if a.no_arm_prompt else f"{arm} arm: {s['prompt']}"
                for k, fi in enumerate(range(s["start_frame"], e + 1)):
                    frame = {"state": state[k], "actions": actions[k], "task": prompt}
                    for c, col in colors.items():
                        img = cv2.cvtColor(cv2.imdecode(np.frombuffer(col[fi], np.uint8), cv2.IMREAD_COLOR),
                                           cv2.COLOR_BGR2RGB)
                        frame[c] = img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                    ds.add_frame(frame)
                ds.save_episode()
                index.append({**{k: v for k, v in s.items() if k != "states"}, "prompt": prompt, "end_frame": e, "seed": seed,
                              "lerobot_episode": len(index), "frames": e - s["start_frame"] + 1})
                n_frames += e - s["start_frame"] + 1
        print(f"{task}/{ep}: {len(group)} segments ({len(index)}/{len(segs)})", flush=True)
    meta = {"split": a.split, "val_eps": a.val_eps, "test_eps": a.test_eps, "skill_alias": a.skill_alias, "frame": a.frame, "pre_entry_frames": a.pre_entry_frames,
            "full_episode": a.full_episode, "max_train_eps": a.max_train_eps, "libraries": a.libraries, "tag": a.tag,
            "cameras": cams, "arm_prompt": not a.no_arm_prompt, "strip_arm_phrases": a.strip_arm_phrases,
            "labels": a.labels, "coordination": a.coordination, "min_max_frames": [a.min_frames, a.max_frames],
            "dropped_long": [{k: s[k] for k in ("task", "episode", "skill_id", "start_frame", "end_frame")} for s in long_], "image_hw": [H, W], "fps_label": a.fps,
            "step_s": a.step_s, "state": "measured TCP [xyz, rot6d, gripper closedness]",
            "finger_max_opening": a.finger_max_opening, "gripper_cmd": a.gripper_cmd,
            "actions": "derived: measured TCP at k+1 + commanded gripper (" + (
                "1 = close" if a.gripper_cmd == "binary" else "closedness 1 - command, continuous") + ")",
            "frame_note": "entry: poses in the segment's entry (handoff) TCP frame; world: absolute world-frame TCP",
            "pre_entry_note": "rows 0..pre_entry_frames-1 of each LeRobot episode precede the entry (transit)",
            "segments": index}
    with open(f"{out}_segments.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"done: {len(index)} segments, {n_frames} frames -> {out} (index {out}_segments.json)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 1 demonstration segmentation: ask a video-language model (Cosmos 3 via vLLM, or Qwen3-VL) for the
coarse, object-centric actions in one demonstration video, validate the JSON answer and save it.
Library: src/entry_vla/perception/video_segment.py. Stage 2 (keyframe refinement) is not part of this.

The instruction comes from --instruction, or from a RoboTwin instruction JSON (--instruction-json, key
--instruction-key, entry --instruction-index; default: the first "seen" instruction).
Output: --output, else <video stem>.coarse_actions.json beside the video. --clips also writes one labelled
clip per action (H.264 .mp4 by default; <output stem>_clips/, index.json); --clips-from <result.json> cuts clips without a model call. A failed run writes
<output>.failed.json with every raw answer and validation error, and exits 1.

  # Cosmos 3 served by vLLM on the server (tunnel or local); RoboTwin hanging_mug episode 0
  python scripts/phase_split/video_language_segment.py \\
      --video data/raw/robotwin/demo_robodojo_fr3duo/hanging_mug/fr3_duo/video/episode_0000000.mp4 \\
      --instruction-json data/raw/robotwin/demo_robodojo_fr3duo/hanging_mug/fr3_duo/instruction/episode_0000000.json \\
      --backend cosmos3 --base-url http://localhost:8000/v1 \\
      --output data/entry_process/robotwin_coarse/hanging_mug/episode_0000000/cosmos3.json
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.perception import video_segment as vs  # noqa: E402
from entry_vla.utils.config import load_config  # noqa: E402

DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "video_segment.yaml")


def positive_float_or_none(s):
    if s.lower() in ("none", "null", "0"):
        return None
    v = float(s)
    if not 0 < v <= 60:
        raise argparse.ArgumentTypeError(f"sample fps must be in (0, 60], got {v}")
    return v


def bounded_int(lo, hi):
    def parse(s):
        v = int(s)
        if not lo <= v <= hi:
            raise argparse.ArgumentTypeError(f"must be in [{lo}, {hi}], got {v}")
        return v
    return parse


def read_instruction(a):
    if a.instruction:
        return a.instruction, {"source": "cli"}
    if not a.instruction_json:
        raise SystemExit("error: give --instruction or --instruction-json")
    with open(a.instruction_json) as f:
        items = json.load(f)[a.instruction_key]
    return items[a.instruction_index], {"source": os.path.abspath(a.instruction_json), "key": a.instruction_key,
                                        "index": a.instruction_index}


def write_clips(a, res, out_dir):
    idx = vs.write_action_clips(res, a.video, out_dir, label=not a.no_label,
                                ffmpeg=None if a.ffmpeg in ("none", "") else a.ffmpeg, codec=a.clip_codec)
    for c in idx["clips"]:
        logging.info("%s %s: %s", c["id"], c["action"], c["clip"] or c["skipped"])
    logging.info("clips (%s, %.2f fps) in %s", idx["codec"], idx["clip_fps"], out_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--video", default=None, help="video to segment (or --arm-video per arm)")
    ap.add_argument("--arm-video", action="append", default=[], metavar="ARM=PATH",
                    help="per-arm mode (prompt coarse_v2_arm): one video per arm, fixed view + that arm's wrist view; "
                         "the context comes from PATH's sidecar .json (camera_context). Repeat for each arm.")
    ap.add_argument("--instruction", default=None, help="task instruction text")
    ap.add_argument("--instruction-json", default=None, help="RoboTwin instruction file (instead of --instruction)")
    ap.add_argument("--instruction-key", default="seen")
    ap.add_argument("--instruction-index", type=bounded_int(0, 10000), default=0)
    ap.add_argument("--backend", choices=sorted(vs.BACKENDS), default=None, help="default: config 'backend'")
    ap.add_argument("--output", default=None, help="default: <video stem>.coarse_actions.json beside the video")
    ap.add_argument("--input-mode", choices=["frames", "video"], default=None)
    ap.add_argument("--sample-fps", type=positive_float_or_none, default=argparse.SUPPRESS,
                    help="frames mode sampling rate on real timestamps (none = every frame)")
    ap.add_argument("--max-frames", type=bounded_int(1, 256), default=None)
    ap.add_argument("--retries", type=bounded_int(0, 3), default=None)
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible backends")
    ap.add_argument("--device", default=None, help="qwen3vl backend")
    ap.add_argument("--seed", type=int, default=None, help="sampling seed (OpenAI-compatible backends)")
    ap.add_argument("--prompt-version", choices=vs.PROMPT_VERSIONS, default=None, help="default: config 'prompt_version'")
    ap.add_argument("--context", default=None, help="camera / scene description inserted into coarse_v2")
    ap.add_argument("--context-file", default=None,
                    help="JSON with a 'camera_context' string, e.g. the sidecar of scripts/robotwin/make_multiview_video.py")
    ap.add_argument("--clips", action="store_true",
                    help="also write one labelled mp4 per coarse action (for checking against the demo)")
    ap.add_argument("--clips-dir", default=None, help="default: <output stem>_clips/ beside the output JSON")
    ap.add_argument("--clips-from", default=None, metavar="JSON",
                    help="only cut clips from an existing result JSON for --video (no model call)")
    ap.add_argument("--no-label", action="store_true", help="clips without the burned-in label")
    ap.add_argument("--ffmpeg", default="auto",
                    help="ffmpeg binary (auto = PATH, then the running env's bin/; none = OpenCV writer)")
    ap.add_argument("--clip-codec", choices=sorted(vs.CLIP_CODECS), default="h264",
                    help="h264 = .mp4 (plays in VS Code), vp9 = .webm")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate the config and print the prompt; no video decode, model or network call")
    ap.add_argument("overrides", nargs="*", help="dotted key=value config overrides, e.g. sampling.max_frames=32")
    a = ap.parse_args()
    arm_videos = dict(x.split("=", 1) for x in a.arm_video)
    if bool(arm_videos) == bool(a.video):
        ap.error("give exactly one of --video or --arm-video ARM=PATH")
    if arm_videos and (set(arm_videos) - {"left", "right"}):
        ap.error("--arm-video arms must be left / right")
    a.video = a.video or next(iter(arm_videos.values()))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if a.clips_from:
        with open(a.clips_from) as f:
            res = json.load(f)
        write_clips(a, res, a.clips_dir or os.path.splitext(a.clips_from)[0] + "_clips")
        return

    cfg = load_config(a.config, a.overrides)
    name = a.backend or cfg["backend"]
    if name not in vs.BACKENDS:
        raise SystemExit(f"error: unknown backend {name!r}")
    bopts = dict(cfg.get("backends", {}).get(name, {}))
    if a.base_url and name != "qwen3vl":
        bopts["base_url"] = a.base_url
    if a.device and name == "qwen3vl":
        bopts["device"] = a.device
    if a.seed is not None and name != "qwen3vl":
        bopts["seed"] = a.seed
    samp = cfg.get("sampling", {})
    opts = dict(input_mode=a.input_mode or cfg.get("input_mode", "frames"),
                sample_fps=a.sample_fps if hasattr(a, "sample_fps") else samp.get("fps", 2.0),
                max_frames=a.max_frames or int(samp.get("max_frames", 48)), max_side=samp.get("max_side", 640),
                retries=a.retries if a.retries is not None else int(cfg.get("retries", 1)),
                actions=tuple(cfg.get("action_vocabulary") or vs.DEFAULT_ACTIONS),
                time_tolerance=float(cfg.get("time_tolerance_s", 0.25)), video_reader=cfg.get("video_reader", "auto"))
    instruction, instr_meta = read_instruction(a)
    opts["prompt_version"] = a.prompt_version or cfg.get("prompt_version", "coarse_v1")
    opts["context"] = a.context
    if a.context_file:
        with open(a.context_file) as f:
            opts["context"] = json.load(f)["camera_context"]
    out_path = a.output or vs.default_output_path(a.video)

    backend = vs.make_backend(name, **bopts)  # constructors load nothing
    if opts["input_mode"] not in backend.supports:
        raise SystemExit(f"error: backend {name} does not support input_mode={opts['input_mode']}")
    if a.dry_run:
        print(vs.build_prompt(instruction, duration=float("nan"), input_mode=opts["input_mode"],
                              n_frames=opts["max_frames"], actions=opts["actions"], version=opts["prompt_version"],
                              context=opts["context"]))
        print(json.dumps({"backend": backend.describe(), "options": {**opts, "actions": list(opts["actions"])},
                          "instruction": instr_meta, "video": a.video, "output": out_path,
                          "prompt_version": opts["prompt_version"]}, indent=2))
        return

    try:
        if arm_videos:
            ctx = {}
            for arm_, pth in arm_videos.items():
                side = os.path.splitext(pth)[0] + ".json"
                if os.path.exists(side):
                    with open(side) as f:
                        ctx[arm_] = json.load(f)["camera_context"]
            o2 = {k: v for k, v in opts.items() if k not in ("prompt_version", "context")}
            res = vs.segment_video_per_arm(arm_videos, instruction, backend, contexts=ctx, **o2)
        else:
            res = vs.segment_video(a.video, instruction, backend, **opts)
    except vs.SegmentationFailed as e:
        e.record["metadata"]["instruction_source"] = instr_meta
        p = vs.save_json(e.record, os.path.splitext(out_path)[0] + ".failed.json")
        logging.error("%s; raw answers in %s", e, p)
        raise SystemExit(1)
    res["metadata"]["instruction_source"] = instr_meta
    vs.save_json(res, out_path)
    logging.info("wrote %s (%d coarse actions)", out_path, len(res["coarse_actions"]))
    print(json.dumps({k: res[k] for k in ("task_instruction", "coarse_actions")}, indent=2))
    if a.clips:
        cdir = a.clips_dir or os.path.splitext(out_path)[0] + "_clips"
        if arm_videos:  # each arm's actions from its own video, one subfolder per arm
            for arm_, pth in arm_videos.items():
                sub = {**res, "coarse_actions": [x for x in res["coarse_actions"] if x["active_arm"] == arm_]}
                a.video = pth
                write_clips(a, sub, os.path.join(cdir, arm_))
        else:
            write_clips(a, res, cdir)


if __name__ == "__main__":
    main()

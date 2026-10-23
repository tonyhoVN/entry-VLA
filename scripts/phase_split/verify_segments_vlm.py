#!/usr/bin/env python3
"""Stage 3: ask the video-language model (Qwen by default) to verify the segments Stage 2 produced, then write the
combined benchmark annotation. Library: src/entry_vla/perception/segment_verify.py; method: docs/event_base_segment.md.

Items verified (from Stage 2's event_segments.json):
  refined       Stage 1 actions placed by Stage 2 (arm and frames from Stage 2, action and object text from Stage 1)
  unverified    Stage 1 actions Stage 2 could not place (Stage 1 arm and frames)
  unexplained   Stage 2 interactions no Stage 1 action covers, split into pick (grasp..lift) and place
                (transport..release) parts, named from the replay's object names
Outputs next to event_segments.json (or --out-dir): verification.json (every question and raw answer) and
annotation.json (Stage 1 timeline / discrepancies, Stage 2 segments, Stage 3 verdicts, benchmark label per action).

  python scripts/phase_split/verify_segments_vlm.py \\
      --event data/entry_process/robotwin_fine/hanging_mug/episode_0000000/qwen38_v2/event_segments.json \\
      --base-url http://localhost:8000/v1
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.perception import segment_verify as sv  # noqa: E402
from entry_vla.perception import video_segment as vs  # noqa: E402
from entry_vla.utils.config import load_config  # noqa: E402

HERE = os.path.dirname(__file__)
DEFAULT_CONFIG = os.path.join(HERE, "..", "..", "configs", "segment_verify.yaml")
STAGE1_CONFIG = os.path.join(HERE, "..", "..", "configs", "video_segment.yaml")
PICK = ("grasp", "lift")
PLACE = ("transport", "place", "release")


def other_busy(ev, arm, s, e, group, pad=15):
    """Whether the other arm has a segment of the same kind (pick / place part) overlapping [s - pad, e + pad]."""
    other = "left" if arm == "right" else "right"
    labs = PICK if group == "pick" else PLACE
    return any(g["candidate"] in labs and g["end_frame"] >= s - pad and g["start_frame"] <= e + pad
               for g in ev["arms"][other]["segments"])


def neutral_name(name):
    """Replay object names may carry side words from task attributes (left_shoe = the left-foot shoe); in a claim
    they read as image or arm sides, so they are dropped ("left shoe" -> "shoe")."""
    words = [w for w in name.split() if w not in ("left", "right")]
    return " ".join(words) or name


def build_items(ev):
    names = ev["signals"].get("object_names", {})
    items = []
    for r in ev["refined_coarse"]:
        grp = sv.GROUP.get(r["action"], r["action"])
        if r["status"] in ("refined", "arm_corrected"):
            items.append({"id": r["id"], "source": "refined", "arm": r["arm"], "action": r["action"],
                          "object": r["object"] or "object", "start_frame": r["start_frame"], "end_frame": r["end_frame"],
                          "other_arm_busy": other_busy(ev, r["arm"], r["start_frame"], r["end_frame"], grp)})
        elif r["status"] == "unverified" and r.get("start_frame") is not None and r.get("arm") in ("left", "right"):
            items.append({"id": r["id"], "source": "unverified", "arm": r["arm"], "action": r["action"],
                          "object": r["object"] or "object", "start_frame": r["start_frame"], "end_frame": r["end_frame"],
                          "other_arm_busy": other_busy(ev, r["arm"], r["start_frame"], r["end_frame"], grp)})
    # unexplained Stage 2 interactions: contiguous segments per (arm, object), split into pick and place parts
    k = 0
    for arm in ("left", "right"):
        un = sorted([u for u in ev["unexplained_interactions"] if u["arm"] == arm], key=lambda u: u["start_frame"])
        for part, labs, action in (("pick", PICK, "pick_up"), ("place", PLACE, "place")):
            cur = None
            for u in un + [None]:
                if u is not None and u["label"] in labs and cur and u["object"] == cur["object"] \
                        and u["start_frame"] <= cur["end_frame"] + 1:
                    cur["end_frame"] = u["end_frame"]
                    continue
                if cur:
                    k += 1
                    items.append({"id": f"U{k}", "source": "unexplained", "arm": arm, "action": action,
                                  "object": neutral_name(names.get(cur["object"], cur["object"] or "object")),
                                  "actor": cur["object"], "start_frame": cur["start_frame"],
                                  "end_frame": cur["end_frame"],
                                  "other_arm_busy": other_busy(ev, arm, cur["start_frame"], cur["end_frame"], part)})
                    cur = None
                if u is not None and u["label"] in labs:
                    cur = {"object": u["object"], "start_frame": u["start_frame"], "end_frame": u["end_frame"]}
    return items


def label_for(item, rec_conf, cfg):
    st = item["status"]
    if item["source"] == "refined":
        if st == "verified" and rec_conf >= cfg["accept_min_confidence"]:
            return "accepted"
        return "needs_review"
    if item["source"] == "unexplained":
        return "added" if st == "verified" else "needs_review"
    return "dropped" if st == "rejected" else "needs_review"  # Stage 1 claim with no physical evidence


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--event", required=True, help="Stage 2 event_segments.json")
    ap.add_argument("--coarse", default=None, help="Stage 1 result JSON (default: the one Stage 2 used)")
    ap.add_argument("--video", default=None, help="default: the Stage 1 video")
    ap.add_argument("--arm-video", action="append", default=[], metavar="ARM=PATH",
                    help="per-arm verification videos (context from PATH's sidecar .json), e.g. wrist-only clips")
    ap.add_argument("--backend", default=None, choices=sorted(vs.BACKENDS))
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dry-run", action="store_true", help="list the items and claims; no video decode or model call")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config, a.overrides)
    ev = json.load(open(a.event))
    coarse = json.load(open(a.coarse or ev["coarse"]))
    if a.arm_video:
        video = dict(x.split("=", 1) for x in a.arm_video)
        context = {k: json.load(open(os.path.splitext(v)[0] + ".json"))["camera_context"] for k, v in video.items()}
    elif coarse["metadata"].get("arm_videos") and not a.video:  # Stage 1 ran per arm: verify per arm as well
        video, context = coarse["metadata"]["arm_videos"], coarse["metadata"]["contexts"]
    else:
        video = a.video or coarse["metadata"]["video"]["path"]
        context = coarse["metadata"].get("context") or "Camera views of a robot workspace."
    items = build_items(ev)
    out_dir = a.out_dir or os.path.dirname(os.path.abspath(a.event))
    if a.dry_run:
        for it in items:
            print(it["id"], it["source"], it["arm"], sv.claim_text(None if coarse["metadata"].get("arm_videos") else it["arm"],
                                                                   it["action"], it["object"]),
                  (it["start_frame"], it["end_frame"]), "other arm busy" if it["other_arm_busy"] else "")
        return
    name = a.backend or cfg["backend"]
    bopts = {**load_config(STAGE1_CONFIG, []).get("backends", {}).get(name, {}), **cfg.get("backend_options", {})}
    if a.base_url:
        bopts["base_url"] = a.base_url
    backend = vs.make_backend(name, **bopts)
    res = sv.verify_items(items, video, backend, context, cfg["pad_s"], cfg["max_frames"], cfg["max_side"],
                          retries=cfg["retries"])
    res.update({"backend": backend.describe(), "video": video if isinstance(video, dict) else os.path.abspath(video),
                "event": os.path.abspath(a.event)})
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "verification.json"), "w") as f:
        json.dump(res, f, indent=1)
    conf = {r["id"]: r.get("confidence", 0.0) for r in ev["refined_coarse"]}
    actions = []
    for it in res["items"]:
        r = next((x for x in ev["refined_coarse"] if x["id"] == it["id"]), {})
        actions.append({"id": it["id"], "source": it["source"], "arm": it["arm"], "action": it["action"],
                        "object": it["object"], "actor": it.get("actor") or r.get("matched_object"),
                        "start_frame": it["start_frame"], "end_frame": it["end_frame"],
                        "stage1_arm": r.get("coarse_arm"), "stage2_status": r.get("status", "unexplained"),
                        "stage2_confidence": conf.get(it["id"]), "primitives": r.get("primitives"),
                        "end_object_state": r.get("end_object_state"), "vlm_status": it["status"],
                        "vlm_controls_accepted": it["controls_accepted"], "vlm_describe": it["describe_activity"],
                        "benchmark_label": label_for(it, conf.get(it["id"]) or 0.0, cfg)})
    ann = {"format": "entry_vla.decomposition_annotation/1", "instruction": coarse["task_instruction"],
           "video": video if isinstance(video, dict) else os.path.abspath(video), "stage1": {"prompt_version": coarse["metadata"]["prompt_version"],
                                                       "backend": coarse["metadata"]["backend"],
                                                       "timeline": coarse.get("timeline"),
                                                       "instruction_discrepancies": coarse.get("instruction_discrepancies"),
                                                       "actions": coarse["coarse_actions"]},
           "stage2": {"signals": ev["signals"], "arms": {k: v["segments"] for k, v in ev["arms"].items()},
                      "entries": {k: v["entries"] for k, v in ev["arms"].items()},
                      "cooperative_overlaps": ev["cooperative_overlaps"]},
           "stage3": {"version": res["version"], "summary": res["summary"], "backend": res["backend"]},
           "actions": sorted(actions, key=lambda x: (x["start_frame"], x["arm"]))}
    with open(os.path.join(out_dir, "annotation.json"), "w") as f:
        json.dump(ann, f, indent=1)
    for x in ann["actions"]:
        print(f"{x['id']:4s} {x['source']:11s} {x['arm']:5s} {x['action']:8s} {x['object'][:22]:22s} "
              f"{x['start_frame']:4d}-{x['end_frame']:<4d} stage2={x['stage2_status']:12s} vlm={x['vlm_status']:12s} "
              f"ctrl_yes={x['vlm_controls_accepted']} describe={x['vlm_describe']} -> {x['benchmark_label']}")
    print("summary", json.dumps(res["summary"]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fine-tune SmolVLA (lerobot 0.6.1, lerobot/smolvla_base) on a single-arm RoboTwin skill-phase dataset.

Data: the train split written by scripts/pi05/export_pi05_skill_lerobot.py (10D TCP state in the export's frame,
entry or world, read from the export index; 10D derived next-TCP actions, skill wrist + head RGB, prompts "<arm> arm: <instruction>" or, with export --no-arm-prompt, the bare
instruction; the format is stored as arm_prompt in the checkpoint contract); contract in
src/entry_vla/policies/smolvla_skill.py. The parquet is read directly (no lerobot dataset conversion).
Action chunk = actions[k:k+H] of the same segment, past-the-end steps padded and masked out of the loss.
Normalisation: mean/std of state and actions over the TRAIN split only, applied by the SmolVLA pre-processor;
the pre/post-processors are saved with each checkpoint, so deployment loads the same statistics.
The frame (and pre-entry setting) of the export is recorded in train_config.json and in each checkpoint's
entry_vla_contract.json; the policy server / deploy client pick the matching state and action transform from it.
Gripper state (--gripper-state, default binary): 1 (shut) once the measured opening is more than --closed-margin-m
(0.5 mm) below the max opening (0.08 m), else 0; "continuous" keeps the export's 1 - opening / 0.08 (runs before
2026-11-04). Gripper action (--gripper-action, default direction): 1 = close when the fingers move inward from step k
to k + 1, 0 = open when they move outward, the previous command while they move less than --gripper-motion-eps-m
(the segment's first row starts from its binary state); "commanded" keeps the demo's gripper command (earlier runs).
Recorded as gripper_state / gripper_action / closed_margin_m / gripper_motion_eps_m in train_config.json and
entry_vla_contract.json.

  ~/miniconda3/envs/smolvla/bin/python scripts/smolvla/train_smolvla_skill.py \\
      --config configs/train/smolvla_place_mug_cardbox.yaml --dry-run      # config + data check, no weights / GPU
  ... --config configs/train/smolvla_place_mug_cardbox.yaml               # train
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from entry_vla.deploy.smolvla_io import (CLOSED_MARGIN_M, CONTRACT_FILE, GRIPPER_ACTIONS,  # noqa: E402
                                         GRIPPER_MAX_OPENING_M, GRIPPER_MOTION_EPS_M, GRIPPER_STATES)
from entry_vla.policies.smolvla_skill import (ACTION_DIM, STATE_DIM, apply_gripper_state, fit_stats,  # noqa: E402
                                              load_split, make_torch_dataset, pre_entry_mask, split_frame)
from entry_vla.utils.cli_config import apply_yaml_defaults  # noqa: E402

MAX_STEPS = 100_000   # bounded option; raised from 50k for the 60k-step bare-VLA scaling run (2026-11-19)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML file, section 'train:' (flags override)")
    ap.add_argument("--train-root", default=None, help="exported train split (LeRobot dir)")
    ap.add_argument("--val-root", default=None, help="exported val split, only checked here (eval script uses it)")
    ap.add_argument("--checkpoint", default="lerobot/smolvla_base")
    ap.add_argument("--cameras", nargs="+", default=["wrist", "head"])
    ap.add_argument("--horizon", type=int, default=16, help="action chunk length (steps of 0.06 s)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--decay-lr", type=float, default=2.5e-6)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=1e-10)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--freeze-vision-encoder", type=int, default=1)
    ap.add_argument("--train-expert-only", type=int, default=1)
    ap.add_argument("--gripper-state", choices=GRIPPER_STATES, default="binary",
                    help="state gripper slot: binary 0/1 (1 = opening > margin below max) or continuous closedness")
    ap.add_argument("--closed-margin-m", type=float, default=CLOSED_MARGIN_M,
                    help="binary: shut once the opening is this far below the max opening (m)")
    ap.add_argument("--gripper-action", choices=GRIPPER_ACTIONS, default="direction",
                    help="action gripper: finger motion direction (inward = close) or the demo's commanded gripper")
    ap.add_argument("--gripper-motion-eps-m", type=float, default=GRIPPER_MOTION_EPS_M,
                    help="direction: opening change per step below which the previous command holds (m)")
    ap.add_argument("--gripper-max-opening-m", type=float, default=GRIPPER_MAX_OPENING_M,
                    help="both fingers (m); must match the export's 2 x --finger-max-opening")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--resume-from", default=None,
                    help="checkpoint_NNNNNN dir of THIS run: load its weights and continue from its step (the LR "
                         "schedule continues; AdamW moments restart, they are not saved with checkpoints)")
    ap.add_argument("--dry-run", action="store_true", help="validate config and data only (no weights, GPU, optimizer)")
    return ap


def validate(a):
    problems = []
    if not 1 <= a.steps <= MAX_STEPS:
        problems.append(f"steps must be in [1, {MAX_STEPS}]")
    if a.batch_size < 1 or a.grad_accum < 1 or a.horizon < 1:
        problems.append("batch_size, grad_accum and horizon must be >= 1")
    if not (a.device.startswith("cuda") or a.device == "cpu"):
        problems.append("device must be cuda:N or cpu")
    if not 0.0 < a.closed_margin_m < a.gripper_max_opening_m <= 0.2:
        problems.append("need 0 < closed_margin_m < gripper_max_opening_m <= 0.2 m")
    if not 0.0 <= a.gripper_motion_eps_m < 0.01:
        problems.append("gripper_motion_eps_m must be in [0, 0.01) m")
    if not set(a.cameras) <= {"wrist", "head"} or not a.cameras:
        problems.append("cameras must be a non-empty subset of wrist, head")
    if getattr(a, "resume_from", None):
        # resume: the checkpoint must hold weights + its contract (which records the step it was saved at)
        if not os.path.exists(os.path.join(a.resume_from, "model.safetensors")):
            problems.append(f"--resume-from {a.resume_from}: no model.safetensors")
        elif not os.path.exists(os.path.join(a.resume_from, CONTRACT_FILE)):
            problems.append(f"--resume-from {a.resume_from}: no {CONTRACT_FILE} (step unknown)")
        elif not 0 < resume_step(a.resume_from) < a.steps:
            problems.append(f"--resume-from step {resume_step(a.resume_from)} must be in (0, steps={a.steps})")
    for k in ("train_root", "run_dir"):
        if not getattr(a, k):
            problems.append(f"--{k.replace('_', '-')} is required")
    return problems


def resume_step(ckpt_dir):
    """Training step a checkpoint was saved at (recorded in its contract)."""
    with open(os.path.join(ckpt_dir, CONTRACT_FILE)) as fh:
        return int(json.load(fh)["step"])


def lr_at(step, a):
    """Linear warmup to lr, cosine decay to decay_lr at the last step (step is 0-based)."""
    if step < a.warmup_steps:
        return a.lr * (step + 1) / a.warmup_steps
    t = (step - a.warmup_steps) / max(1, a.steps - a.warmup_steps)
    return a.decay_lr + 0.5 * (a.lr - a.decay_lr) * (1 + math.cos(math.pi * min(1.0, t)))


def stats_dict(train):
    return {"observation.state": fit_stats(train["state"]), "action": fit_stats(train["actions"])}


def gripper_contract(a):
    return {"gripper_state": a.gripper_state, "closed_margin_m": a.closed_margin_m,
            "gripper_action": a.gripper_action, "gripper_motion_eps_m": a.gripper_motion_eps_m,
            "gripper_max_opening_m": a.gripper_max_opening_m}


def load_train_split(a, root, decode_images=True):
    """Exported split with the gripper slots set to --gripper-state / --gripper-action."""
    d = load_split(root, decode_images=decode_images)
    fm = d.get("meta", {}).get("finger_max_opening")
    if fm is not None and abs(2 * float(fm) - a.gripper_max_opening_m) > 1e-9:
        raise ValueError(f"{root}: export finger_max_opening {fm} x 2 != --gripper-max-opening-m {a.gripper_max_opening_m}")
    return apply_gripper_state(d, a.gripper_state, a.gripper_max_opening_m, a.closed_margin_m, a.gripper_action,
                               a.gripper_motion_eps_m)


def export_arm_prompt(d):
    """True when the export's task text is "<arm> arm: <instruction>" (exports without the key predate the
    exporter's --no-arm-prompt flag and always had the prefix)."""
    v = d.get("meta", {}).get("arm_prompt")
    return True if v is None else bool(v)


def data_contract(tr):
    """Frame, pre-entry and prompt facts of the train export (raises when the index has no frame)."""
    m = tr.get("meta", {})
    return {"frame": split_frame(tr), "pre_entry_frames": int(m.get("pre_entry_frames", 0)),
            "pre_entry_rows": int(pre_entry_mask(tr).sum()), "arm_prompt": export_arm_prompt(tr),
            "cameras_exported": m.get("cameras"), "image_hw_exported": m.get("image_hw")}


def build_policy(a, stats, image_hw):
    import torch
    from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
    from lerobot.policies.smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(a.checkpoint)
    H, W = image_hw
    cfg.input_features = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
                          **{f"observation.images.{c}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, H, W))
                             for c in a.cameras}}
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))}
    cfg.chunk_size = cfg.n_action_steps = a.horizon
    cfg.empty_cameras = 0
    cfg.freeze_vision_encoder = bool(a.freeze_vision_encoder)
    cfg.train_expert_only = bool(a.train_expert_only)
    cfg.device = a.device
    cfg.use_amp = a.precision != "fp32"
    policy = SmolVLAPolicy.from_pretrained(a.checkpoint, config=cfg)
    policy.to(a.device)
    t_stats = {k: {s: torch.as_tensor(v) for s, v in d.items()} for k, d in stats.items()}
    pre, post = make_smolvla_pre_post_processors(cfg, dataset_stats=t_stats)
    return policy, pre, post, cfg


def main(argv=None):
    ap = build_parser()
    apply_yaml_defaults(ap, "train", argv)
    a = ap.parse_args(argv)
    problems = validate(a)
    report = {"config": vars(a), "problems": problems, "effective_batch": a.batch_size * a.grad_accum}
    if not problems:
        try:
            tr = load_train_split(a, a.train_root, decode_images=False)
            report["data_contract"] = {**data_contract(tr), **gripper_contract(a)}
            report["state_gripper_closed_fraction"] = round(float(np.mean(tr["state"][:, 9] > 0.5)), 4)
            report["action_gripper_close_fraction"] = round(float(np.mean(tr["actions"][:, 9] > 0.5)), 4)
        except ValueError as e:
            problems.append(f"train export: {e}")
            print(json.dumps(report, indent=1, default=str))
            raise SystemExit(f"config problems: {problems}")
        # Prompt format (with or without "<arm> arm: ") is recorded in the contract; deploy formats tasks to match.
        report["prompt_example"] = tr["task"][0] if tr.get("task") else None
        report["train"] = {"frames": len(tr["state"]), "segments": len(set(tr["episode_index"].tolist())),
                           "arms": {arm: sum(s["arm"] == arm for s in tr["segments"]) for arm in ("left", "right")},
                           "source_episodes": sorted({s["episode_index"] for s in tr["segments"]})}
        if a.val_root:
            va = load_train_split(a, a.val_root, decode_images=False)
            overlap = set(report["train"]["source_episodes"]) & {s["episode_index"] for s in va["segments"]}
            report["val"] = {"frames": len(va["state"]), "overlap_with_train": sorted(overlap),
                             "frame": va["meta"].get("frame"), "pre_entry_rows": int(pre_entry_mask(va).sum())}
            if "data_contract" in report and va["meta"].get("frame") != report["data_contract"]["frame"]:
                problems.append(f"val frame {va['meta'].get('frame')!r} != train frame {report['data_contract']['frame']!r}")
            # val must use the same prompt format as train (else val loss mixes two prompt distributions)
            if "data_contract" in report and export_arm_prompt(va) != report["data_contract"]["arm_prompt"]:
                problems.append(f"val arm_prompt {export_arm_prompt(va)} != train arm_prompt "
                                f"{report['data_contract']['arm_prompt']}")
            if overlap:
                problems.append(f"train and val share RoboTwin episodes {sorted(overlap)}")
        st = stats_dict(tr)
        report["stats_preview"] = {k: {"mean": np.round(v["mean"], 4).tolist(), "std": np.round(v["std"], 4).tolist()}
                                   for k, v in st.items()}
    print(json.dumps(report, indent=1, default=str))
    if problems:
        raise SystemExit(f"config problems: {problems}")
    if a.dry_run:
        return 0

    import torch
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.run_dir, exist_ok=True)
    train = load_train_split(a, a.train_root)
    contract = {**data_contract(train), **gripper_contract(a), "train_root": a.train_root, "horizon": a.horizon,
                "cameras": a.cameras,
                "state": ("measured TCP [xyz, rot6d (R[:, :2] row-major), gripper] in `frame`; gripper binary: 1 = "
                          "opening < max - closed_margin_m, else 0" if a.gripper_state == "binary" else
                          "measured TCP [xyz, rot6d (R[:, :2] row-major), closedness = 1 - opening / max] in `frame`"),
                "actions": "absolute next-TCP targets in `frame` + gripper command (> 0.5 = close); " + (
                    "gripper = finger motion direction k -> k+1 (inward = close, outward = open, still = previous)"
                    if a.gripper_action == "direction" else
                    "gripper = the demo's continuous command as closedness (0 = open, 1 = closed)"
                    if a.gripper_action == "continuous" else "gripper = the demo's commanded gripper"),
                "prompt": "<left|right> arm: <instruction>" if export_arm_prompt(train) else "<instruction>"}
    image_hw = train["images"][a.cameras[0]].shape[1:3]
    stats = stats_dict(train)
    with open(os.path.join(a.run_dir, "train_stats.json"), "w") as fh:
        json.dump({k: {s: v.tolist() for s, v in d.items()} for k, d in stats.items()}, fh, indent=1)
    with open(os.path.join(a.run_dir, "train_config.json"), "w") as fh:
        json.dump({**vars(a), "image_hw": list(image_hw), "train_frames": len(train["state"]),
                   "frame": contract["frame"], "pre_entry_frames": contract["pre_entry_frames"],
                   "pre_entry_rows": contract["pre_entry_rows"], "arm_prompt": contract["arm_prompt"]}, fh, indent=1)
    policy, pre, post, cfg = build_policy(a, stats, image_hw)
    start = 0
    if a.resume_from:
        # resume (weights only): the policy was built from the base checkpoint with this run's config; now its
        # weights are replaced by the saved ones. Strict load = same architecture / config as the original run.
        from safetensors.torch import load_model
        load_model(policy, os.path.join(a.resume_from, "model.safetensors"), strict=True, device=a.device)
        start = resume_step(a.resume_from)
        print(f"resumed weights from {a.resume_from} at step {start}", flush=True)
    ds, _, _ = make_torch_dataset(train, a.horizon, a.cameras)
    g = torch.Generator().manual_seed(a.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=True, drop_last=True, generator=g,
                                         num_workers=a.num_workers, persistent_workers=a.num_workers > 0)
    params = [p for p in policy.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=a.weight_decay)
    amp = a.precision == "bf16" and a.device.startswith("cuda")
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    # resume: append to the existing log (rows after the resume step are recomputed and written again)
    log = open(os.path.join(a.run_dir, "train_log.jsonl"), "a" if start else "w")
    print(f"trainable params {n_train / 1e6:.1f} M; {len(ds)} samples; effective batch {a.batch_size * a.grad_accum}",
          flush=True)
    policy.train()
    # step counts optimizer updates; a resumed run continues the count (and so the LR schedule) from `start`
    it, t0, step = iter(loader), time.time(), start
    while step < a.steps:
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step, a)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(a.grad_accum):
            try:
                b = next(it)
            except StopIteration:
                it = iter(loader)
                b = next(it)
            b = pre(b)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                loss, _ = policy.forward(b)
            (loss / a.grad_accum).backward()
            tot += float(loss.detach()) / a.grad_accum
        gn = float(torch.nn.utils.clip_grad_norm_(params, a.grad_clip))
        opt.step()
        step += 1
        if step % a.log_every == 0 or step == 1:
            rec = {"step": step, "loss": tot, "grad_norm": gn, "lr": opt.param_groups[0]["lr"],
                   "elapsed_s": round(time.time() - t0, 1)}
            if dev.type == "cuda":
                rec["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)
                rec["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved(dev) / 2**30, 2)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            out = os.path.join(a.run_dir, f"checkpoint_{step:06d}")
            # lerobot 0.6.1 refuses 'cuda:N' when it re-parses config.json, so the saved config says 'cuda'
            # (loaders pick the GPU with torch.cuda.set_device); training itself keeps a.device.
            policy.config.device = "cuda" if a.device.startswith("cuda") else a.device
            policy.save_pretrained(out)
            policy.config.device = a.device
            pre.save_pretrained(out)
            post.save_pretrained(out)
            with open(os.path.join(out, CONTRACT_FILE), "w") as fh:
                json.dump({**contract, "step": step}, fh, indent=1)
            print(f"saved {out}", flush=True)
    log.close()
    print(json.dumps({"done": step, "resumed_from": start or None, "run_dir": a.run_dir, "minutes": round((time.time() - t0) / 60, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

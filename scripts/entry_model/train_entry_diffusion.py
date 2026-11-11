#!/usr/bin/env python3
"""Train the conditional entry-pose diffusion model (entry_vla.models.entry_diffusion) on the cache from
scripts/entry_model/build_entry_diffusion_cache.py + scripts/entry_model/embed_vlm_features.py.

Target canonicalisation: the parallel gripper is symmetric under a pi rotation about the TCP z axis, so
each target rotation is replaced by whichever of {R, R Rz(pi)} is closer to the train chordal mean;
errors are symmetric geodesic angles. VLM features are standardised with train statistics.
Augmentation: point subsampling + jitter, random camera-crop dropout.

Evaluation (val for model selection, test once at the end with the best-val checkpoint), K = --samples each
(entry_vla.evaluation.entry_pose_eval):
  medoid      sample with minimum summed distance to the other samples (no oracle; what deployment uses)
  sample1     error of one random sample          min_over_K  oracle minimum over the K samples
  baselines   task_mean (mean train entry of the group) and nearest_demo (entry of the train demo of the same group
              with the nearest object centroid), both relative to the query object centroid
Pose frame: the cache's (index "pose_frame"): centroid (p_C = p_W - centroid, R_C = R_W) or f2g_object
(scripts/entry_model/build_object_frame_cache.py: cloud and target relative to the F2G object pose); errors in either
frame equal world errors for that frame's transform.
Groups: the cache index's "group" per sample (RoboTwin: task/kind/arm), else the task.
--config FILE: YAML whose "train:" section sets the defaults of these options (command-line flags still win).

  python scripts/entry_model/train_entry_diffusion.py --cache data/entry_train/diffusion_select_single --out runs/entry_diffusion
  python scripts/entry_model/train_entry_diffusion.py --config configs/entry_model/robotwin_place_mug_cardbox.yaml --dry-run
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from entry_vla.evaluation.entry_pose_eval import RZ_PI, geodesic, pose_metrics, so3_project, summary_line  # noqa: E402
from entry_vla.utils.cli_config import apply_yaml_defaults  # noqa: E402


def canonicalize(R, ref):
    flip = geodesic(ref, R @ RZ_PI) < geodesic(ref, R)
    out = R.copy()
    out[flip] = R[flip] @ RZ_PI
    return out


def load(cache, index, max_views, geo=False):
    out = {}
    for split in ("train", "val", "test"):
        eps = [e for e in index["episodes"] if e["split"] == split]
        rows = {k: [] for k in ("obj_points", "centroid", "text_feat", "crop_feat", "crop_mask", "tgt_pos_C", "tgt_rot", "task")
                + (("geo_feat",) if geo else ())}
        for e in eps:
            z = np.load(os.path.join(cache, e["file"]))
            if "text_feat" not in z:
                raise SystemExit(f"{e['file']} has no VLM features: run scripts/entry_model/embed_vlm_features.py")
            cf = z["crop_feat"].astype(np.float32)[:max_views]
            pad = np.zeros((max_views, cf.shape[1]), np.float32)
            pad[:len(cf)] = cf
            rows["obj_points"].append(z["obj_points"])
            rows["centroid"].append(z["centroid"])
            rows["text_feat"].append(z["text_feat"].astype(np.float32))
            rows["crop_feat"].append(pad)
            rows["crop_mask"].append(np.arange(max_views) < len(cf))
            rows["tgt_pos_C"].append(z["tgt_pos_C"])
            rows["tgt_rot"].append(z["tgt_rot"])
            rows["task"].append(e.get("group", e["task"]))
            if geo:
                if "geo_feat" not in z:
                    raise SystemExit(f"{e['file']} has no F2G feature: run scripts/entry_model/embed_f2g_features.py")
                rows["geo_feat"].append(z["geo_feat"].astype(np.float32))
        out[split] = {k: np.stack(v) if k != "task" else np.array(v) for k, v in rows.items()} if eps else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="data/entry_train/diffusion_select_single")
    ap.add_argument("--out", default="runs/entry_diffusion")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n-points", type=int, default=1024)
    ap.add_argument("--max-views", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--diffusion-steps", type=int, default=100)
    ap.add_argument("--ddim-steps", type=int, default=25)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--guidance", type=float, default=1.0, help="classifier-free guidance weight (1 = off)")
    ap.add_argument("--cond-dropout", type=float, default=0.1)
    ap.add_argument("--view-dropout", type=float, default=0.3, help="drop each crop view with this probability")
    ap.add_argument("--jitter-m", type=float, default=0.002)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--no-centroid", action="store_true")
    ap.add_argument("--point-encoder", default="pointnet", choices=["pointnet", "f2g", "both"],
                    help="object-shape condition: PointNet++ on the merged cloud, the frozen F2G-Pose feature "
                         "(cache key geo_feat, scripts/entry_model/embed_f2g_features.py), or both")
    ap.add_argument("--precision", default="bf16", choices=["fp32", "bf16"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=0,
                    help="early stop after this many evaluations without val improvement (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all-data", action="store_true",
                    help="final model: train on every split (train + val + test), no validation, no early stop; "
                         "the weights at --steps are saved as last.pt and best.pt; nothing is held out")
    ap.add_argument("--config", default=None, help="YAML; its train: section sets defaults")
    ap.add_argument("--dry-run", action="store_true", help="validate config and cache index only (no data, model)")
    apply_yaml_defaults(ap, "train")
    a = ap.parse_args()
    if not 1 <= a.steps <= 200_000:
        raise SystemExit("--steps must be in [1, 200000]")
    if not 1 <= a.samples <= 256 or not 1 <= a.batch_size <= 1024:
        raise SystemExit("--samples must be in [1, 256] and --batch-size in [1, 1024]")
    idx_path = os.path.join(a.cache, "index.json")
    if a.dry_run and not os.path.exists(idx_path):
        print(json.dumps({"dry_run": True, "args": vars(a), "cache_index": f"missing: {idx_path} (build the cache first)"}))
        return
    index = json.load(open(idx_path))
    counts = index.get("sample_counts") or index["episode_counts"]     # RLBench: one sample per episode
    print(json.dumps({"cache": a.cache, "episodes": counts, "samples": index.get("sample_counts"), "vlm": index.get("vlm"),
                      "detector": index.get("detector"), "split_rule": index.get("split_rule"),
                      "pose_frame": (index.get("pose_frame") or {}).get("kind", "centroid")}))
    if not counts.get("train") or (not counts.get("val") and not a.all_data):
        raise SystemExit("the cache needs train and val samples")
    if a.point_encoder != "pointnet" and "geo" not in index:
        msg = f"{a.cache} has no F2G features (index 'geo'): run scripts/entry_model/embed_f2g_features.py"
        if not a.dry_run:
            raise SystemExit(msg)
        print(json.dumps({"warning": msg}))
    if a.dry_run:
        print(json.dumps({"dry_run": True, "args": vars(a)}))
        return
    import torch
    from entry_vla.models.entry_diffusion import EntryDiffusion, EntryDiffusionConfig

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    use_geo = a.point_encoder in ("f2g", "both")
    data = load(a.cache, index, a.max_views, geo=use_geo)
    if a.all_data:
        # merge every split into the training set; no held-out data is left, so no evaluation below
        parts = [d for d in (data["train"], data["val"], data["test"]) if d is not None]
        data = {"train": {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}, "val": None, "test": None}
        print(json.dumps({"all_data": True, "train_samples": int(len(data["train"]["task"]))}), flush=True)
    tr = data["train"]
    R_ref = so3_project(tr["tgt_rot"].sum(0))
    for _ in range(3):
        R_ref = so3_project(canonicalize(tr["tgt_rot"], R_ref).sum(0))
    mu_t, sd_t = tr["text_feat"].mean(0), tr["text_feat"].std(0) + 1e-3
    vm = tr["crop_feat"][tr["crop_mask"]]
    mu_v, sd_v = vm.mean(0), vm.std(0) + 1e-3
    feat_norm = {"mu_t": mu_t, "sd_t": sd_t, "mu_v": mu_v, "sd_v": sd_v}
    if use_geo:
        feat_norm |= {"mu_g": tr["geo_feat"].mean(0), "sd_g": tr["geo_feat"].std(0) + 1e-3}
    for d in data.values():
        if d is None:
            continue
        d["tgt_rot_c"] = canonicalize(d["tgt_rot"], R_ref).astype(np.float32)
        d["text_feat"] = ((d["text_feat"] - mu_t) / sd_t).astype(np.float32)
        d["crop_feat"] = np.where(d["crop_mask"][..., None], (d["crop_feat"] - mu_v) / sd_v, 0).astype(np.float32)
        if use_geo:
            d["geo_feat"] = ((d["geo_feat"] - feat_norm["mu_g"]) / feat_norm["sd_g"]).astype(np.float32)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    cfg = EntryDiffusionConfig(vlm_dim=tr["text_feat"].shape[1], n_steps=a.diffusion_steps, cond_dropout=a.cond_dropout,
                               use_vision=not a.no_vision, use_text=not a.no_text, use_centroid=not a.no_centroid,
                               point_encoder=a.point_encoder,
                               geo_dim=int(tr["geo_feat"].shape[1]) if use_geo else EntryDiffusionConfig.geo_dim)
    model = EntryDiffusion(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    os.makedirs(a.out, exist_ok=True)
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=a.precision == "bf16" and dev.type == "cuda")

    def to_batch(d, idx, train):
        n_store = d["obj_points"].shape[1]
        sel = np.stack([rng.choice(n_store, a.n_points, replace=n_store < a.n_points) for _ in idx]) if train else \
            np.broadcast_to(np.linspace(0, n_store - 1, a.n_points).astype(int), (len(idx), a.n_points))
        pts = np.take_along_axis(d["obj_points"][idx], sel[..., None], 1).copy()
        mask = d["crop_mask"][idx].copy()
        if train:
            pts[..., :3] += rng.normal(0, a.jitter_m, pts[..., :3].shape).astype(np.float32)
            drop = rng.random(mask.shape) < a.view_dropout
            keep_one = mask & ~drop
            mask = np.where(keep_one.any(1, keepdims=True), keep_one, mask)   # never drop every view
        T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev)  # noqa: E731
        b = {"obj_points": T(pts), "centroid": T(d["centroid"][idx]), "text_feat": T(d["text_feat"][idx]),
             "crop_feat": T(d["crop_feat"][idx]), "crop_mask": T(mask),
             "tgt_pos_C": T(d["tgt_pos_C"][idx]), "tgt_rot": T(d["tgt_rot_c"][idx])}
        if use_geo:
            b["geo_feat"] = T(d["geo_feat"][idx])
        return b

    def evaluate(d, seed=123):
        model.eval()
        g = torch.Generator(device=dev).manual_seed(seed)
        P, R = [], []
        for i in range(0, len(d["task"]), 32):
            idx = np.arange(i, min(i + 32, len(d["task"])))
            with torch.autocast(**amp):
                p, r = model.sample(to_batch(d, idx, False), a.samples, a.ddim_steps, a.guidance, g)
            P.append(p.float().cpu().numpy())
            R.append(r.float().cpu().numpy())
        model.train()
        P, R = np.concatenate(P), np.concatenate(R)                        # (B,K,3), (B,K,3,3)
        return pose_metrics(P, R, d["tgt_pos_C"], d["tgt_rot"], d["task"], d["centroid"],
                            {"group": tr["task"], "centroid": tr["centroid"], "tgt_pos_C": tr["tgt_pos_C"],
                             "tgt_rot": tr["tgt_rot_c"]})

    def save(name, step):
        # the text template travels with the weights: prediction rebuilds the same text from it
        torch.save({"model": model.state_dict(), "config": vars(cfg), "args": vars(a), "step": step,
                    "R_ref": R_ref, "feat_norm": feat_norm, "text_template": index.get("text_template")},
                   os.path.join(a.out, name))

    log = open(os.path.join(a.out, "train_log.jsonl"), "w")
    best, stale, t0, n = None, 0, time.time(), len(tr["task"])
    for step in range(1, a.steps + 1):
        idx = rng.choice(n, a.batch_size, replace=n < a.batch_size)
        with torch.autocast(**amp):
            loss = model.loss(to_batch(tr, idx, True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if a.all_data:                              # no validation: log the loss only
            if step % a.eval_every == 0 or step == a.steps:
                rec = {"step": step, "loss": float(loss.detach()), "elapsed_s": round(time.time() - t0, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
            continue
        if step % a.eval_every == 0 or step == a.steps:
            v = evaluate(data["val"])
            rec = {"step": step, "loss": float(loss),
                   **{f"val_{k}": round(x, 4) for k, x in v.items() if isinstance(x, float)},
                   "elapsed_s": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            score = v["medoid_pos_m"] + 0.1 * v["medoid_rot_rad"]
            if best is None or score < best[0]:     # save on improvement (was saved on non-improvement before)
                best, stale = (score, step), 0
                save("best.pt", step)
            else:
                stale += 1
            if a.patience and stale >= a.patience:
                print(f"early stop at step {step}: no val improvement for {stale} evaluations (best {best[1]})", flush=True)
                break
    if a.all_data:
        # final weights under both names, so configs pointing at best.pt load them; report = fit on training data
        save("last.pt", step)
        save("best.pt", step)
        report = {"all_data": True, "step": step, "selection": "none (fixed --steps, no held-out data)",
                  "sample_counts": index.get("sample_counts"), "episodes": index["episode_counts"],
                  "conditions": {"vision": cfg.use_vision, "text": cfg.use_text, "centroid": cfg.use_centroid,
                                 "point_encoder": cfg.point_encoder}, "seed": a.seed,
                  "pose_frame": (index.get("pose_frame") or {"kind": "centroid"}),
                  "text_template": index.get("text_template"), "cache": a.cache,
                  "train_fit": evaluate(tr), "notes": "train_fit is agreement on the training demos, not held-out"}
        json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1)
        print("train fit (not held-out)", summary_line(report["train_fit"]))
        print(f"done in {time.time() - t0:.0f}s -> {a.out}/report.json")
        return
    # last.pt: the weights at the final step (a.steps, or the early-stop step), same format as best.pt
    save("last.pt", step)
    last = {"step": step, "val": evaluate(data["val"]),
            "test": evaluate(data["test"]) if data["test"] is not None else None}
    ck = torch.load(os.path.join(a.out, "best.pt"), map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    report = {"best_step": best[1], "selection": "val medoid_pos_m + 0.1 * medoid_rot_rad", "K": a.samples,
              "split_rule": index.get("split_rule"), "sample_counts": index.get("sample_counts"),
              "episodes": index["episode_counts"], "detector": index.get("detector"), "vlm": index.get("vlm"),
              "conditions": {"vision": cfg.use_vision, "text": cfg.use_text, "centroid": cfg.use_centroid,
                             "point_encoder": cfg.point_encoder}, "geo": index.get("geo"), "seed": a.seed,
              "pose_frame": (index.get("pose_frame") or {"kind": "centroid"}), "text_template": index.get("text_template"), "cache": a.cache,
              "val": evaluate(data["val"]), "test": evaluate(data["test"]) if data["test"] is not None else None,
              "last": last,                                  # the same metrics for last.pt (final step)
              "notes": "offline agreement with demo entry poses; Euclidean m, symmetric geodesic rad; "
                       "test evaluated once with the best-val checkpoint and once with last.pt (not used for selection)"}
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    for s in ("val", "test"):
        r = report[s]
        if r:
            print(s, summary_line(r))
    print(f"done in {time.time() - t0:.0f}s -> {a.out}/report.json")


if __name__ == "__main__":
    main()

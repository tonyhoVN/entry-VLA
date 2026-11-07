#!/usr/bin/env python3
"""Compare entry-diffusion runs from their report.json files (train_entry_diffusion.py): medoid position (m) and
gripper-symmetric rotation (rad) on val and test, mean +- std over seeds, overall and per arm, plus the nearest-demo
and mean-entry baselines (train split only; they do not depend on the model, taken from the first run).

Per-arm numbers average the per-query values whose group ("task/kind/arm") ends with that arm. Offline agreement
with demo entries, not task success.

  python scripts/entry_model/compare_entry_reports.py --run "A=dir1,dir2,dir3" --run "B=dir4,dir5" [--out x.json]
"""

import argparse
import json
import os

import numpy as np

METRICS = {"model": ("medoid_pos_m", "medoid_rot_rad"), "nearest demo": ("nearest_demo_pos_m", "nearest_demo_rot_rad"),
           "mean entry": ("task_mean_pos_m", "task_mean_rot_rad")}


def arms_of(index, split):
    """Arm of each query, in report order (the cache split order = index episodes of that split)."""
    return np.array([e["group"].split("/")[-1] for e in index["episodes"] if e["split"] == split])


def cache_of_ckpt(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)["args"]["cache"]


def summarise(dirs, split, key_pos, key_rot):
    """{subset: (pos mean, pos std, rot mean, rot std, n)} over seeds for subsets all / left / right."""
    out = {}
    per_seed = {}
    for d in dirs:
        rep = json.load(open(os.path.join(d, "report.json")))
        r = rep[split]
        # the cache the run was trained on (report.json "cache" since 2026-11-07, else the checkpoint's args)
        cache = rep.get("cache") or cache_of_ckpt(os.path.join(d, "best.pt"))
        index = json.load(open(os.path.join(cache, "index.json")))
        arms = arms_of(index, split)
        pq = r["per_query"]
        p, q = np.asarray(pq[key_pos]), np.asarray(pq[key_rot])
        if len(arms) != len(p):
            raise SystemExit(f"{d}: {len(p)} {split} queries but {len(arms)} {split} samples in the cache index")
        for sub in ("all", "left", "right"):
            m = np.ones(len(p), bool) if sub == "all" else arms == sub
            if m.any():
                per_seed.setdefault(sub, []).append((p[m].mean(), q[m].mean(), int(m.sum())))
    for sub, v in per_seed.items():
        v = np.array(v, float)
        out[sub] = {"pos_m": round(v[:, 0].mean(), 4), "pos_std": round(v[:, 0].std(), 4),
                    "rot_rad": round(v[:, 1].mean(), 3), "rot_std": round(v[:, 1].std(), 3),
                    "n_queries": int(v[0, 2]), "n_seeds": len(v)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="NAME=run_dir[,run_dir...] (one dir per seed)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = [(s.split("=", 1)[0], s.split("=", 1)[1].split(",")) for s in a.run]
    res = {}
    for split in ("val", "test"):
        for name, dirs in runs:
            res.setdefault(split, {})[name] = summarise(dirs, split, *METRICS["model"])
        for b in ("nearest demo", "mean entry"):                 # baselines: model-independent
            res[split][b] = summarise(runs[0][1][:1], split, *METRICS[b])
    for split, rows in res.items():
        print(f"== {split}: position m / rotation rad (mean over seeds +- std)")
        for name, subs in rows.items():
            print(f"  {name:14s} " + "  ".join(
                f"{sub} {v['pos_m']:.3f}±{v['pos_std']:.3f} / {v['rot_rad']:.2f}±{v['rot_std']:.2f} (n={v['n_queries']})"
                for sub, v in subs.items()))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
        print(a.out)


if __name__ == "__main__":
    main()

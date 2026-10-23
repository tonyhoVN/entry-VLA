#!/usr/bin/env python3
"""Wrist depth sidecars for the X-VLA manipulation export, for the depth pi0.5 (scripts/pi05/pi0_depth.py).

For every hdf5 of an X-VLA meta (scripts/xvla/export_xvla_manip.py) the raw RLBench episode
<raw-root>/<task>/variation<V>/seed<S>/episodes/episode<E> is read at the hdf5's frame_index frames:
wrist_depth/depth_XXXX.png (24-bit RGB-packed linear buffer) -> metres with the per-frame near/far of
obs.misc -> pi05_rlbench.wrist_depth_u8 (clip [0.05, 0.5] m, [0, 1], uint8). Written next to the hdf5 as
<name>.wrist_depth.npz (key "depth_u8", (T, H, W) uint8, aligned with the hdf5 frames); the hdf5 is untouched.

Run in an env with entry_vla deps (no RLBench needed), from the repo root:
  ~/miniconda3/envs/entryproc/bin/python scripts/pi05/cache_wrist_depth.py --meta data/xvla/rlbench_manip_all/meta_train.json
"""

import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
from pi05_rlbench import DEPTH_FAR, DEPTH_NEAR, wrist_depth_unit  # noqa: E402

NAME = re.compile(r"variation(\d+)_seed(\d+)_episode(\d+)\.hdf5$")


def sidecar(h5_path, near=DEPTH_NEAR, far=DEPTH_FAR):
    """<name>.wrist_depth.npz for the default [0.05, 0.5] m clip, else <name>.wrist_depth_<near>_<far>.npz."""
    tag = "" if (near, far) == (DEPTH_NEAR, DEPTH_FAR) else f"_{near:g}_{far:g}"
    return h5_path[:-len(".hdf5")] + f".wrist_depth{tag}.npz"


def raw_episode(h5_path, raw_root):
    m = NAME.search(os.path.basename(h5_path))
    if not m:
        raise ValueError(f"unexpected hdf5 name {h5_path}")
    task = os.path.basename(os.path.dirname(h5_path))
    return os.path.join(raw_root, task, f"variation{m[1]}", f"seed{m[2]}", "episodes", f"episode{m[3]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", nargs="+", required=True, help="X-VLA meta_<split>.json file(s)")
    ap.add_argument("--raw-root", default="data/raw/rlbench_single")
    ap.add_argument("--near", type=float, default=DEPTH_NEAR, help="clip range (m)")
    ap.add_argument("--far", type=float, default=DEPTH_FAR)
    ap.add_argument("--max-episodes", type=int, default=0, help="0 = all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="resolve raw episodes and print depth stats of one")
    a = ap.parse_args()
    import h5py
    from PIL import Image

    from entry_vla.data.peract2_raw import demo_observations, load_pickle
    from entry_vla.geometry.camera import decode_depth

    files = [p for m in a.meta for p in json.load(open(m))["datalist"]]
    if a.max_episodes:
        files = files[:a.max_episodes]
    print(f"{len(files)} episodes", flush=True)
    for k, p in enumerate(files[:1] if a.dry_run else files):
        out = sidecar(p, a.near, a.far)
        if os.path.exists(out) and not a.force and not a.dry_run:
            continue
        raw = raw_episode(p, a.raw_root)
        with h5py.File(p, "r") as f:
            idx = f["frame_index"][()]
        obs = demo_observations(load_pickle(os.path.join(raw, "low_dim_obs.pkl")))
        frames, metres = [], []
        for t in idx:
            o = obs[int(t)]
            near, far = float(o.misc["wrist_camera_near"]), float(o.misc["wrist_camera_far"])
            png = np.asarray(Image.open(os.path.join(raw, "wrist_depth", f"depth_{int(t):04d}.png")))[..., :3]
            d = decode_depth(png, "rgb24_linear_buffer", near=near, far=far)
            metres.append(d)
            frames.append(np.round(255.0 * wrist_depth_unit(d, a.near, a.far)).astype(np.uint8))
        if a.dry_run:
            m = np.stack(metres)
            print(f"{raw}: {len(idx)} frames, near/far {near:.3f}/{far:.3f} m, depth m min/median/max "
                  f"{m.min():.3f}/{np.median(m):.3f}/{m.max():.3f}, in [{a.near:g}, {a.far:g}]: "
                  f"{np.mean((m >= a.near) & (m <= a.far)):.1%}")
            return
        np.savez_compressed(out, depth_u8=np.stack(frames))
        print(f"[{k + 1}/{len(files)}] {out} {len(idx)} frames", flush=True)
    print("done")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fine-tune openpi pi0.5 (pi05_base, JAX, full fine-tune) on the RLBench manipulation phase.

Steps: (1) normalization stats of state/actions over the train dataset (skipped if present),
(2) openpi's own training loop (scripts/train.py of the openpi checkout) with the config from
pi05_rlbench.make_train_config. Checkpoints: <ckpt-dir>/pi05_rlbench_manip/<exp>/<step>/.
openpi has no validation loop: select / early-stop with eval_pi05_offline.py on meta_val per checkpoint.

Run from the entry-VLA repo root in the openpi venv, one GPU:
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 ~/ws_tony/openpi/.venv/bin/python \\
      scripts/pi05/train_pi05.py --openpi-root ../openpi --steps 20000 --batch-size 32
  ... --dry-run          # build + print the config, check the dataset exists; no weights, no training
"""

import argparse
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import pi05_rlbench  # noqa: E402


def load_script(openpi_root, name):
    # a real importable module (top-level name from openpi/scripts on sys.path) so classes defined in it
    # can be pickled into the spawned data-loader workers
    d = os.path.abspath(os.path.join(openpi_root, "scripts"))
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--openpi-root", default=os.path.join(REPO, "..", "openpi"))
    ap.add_argument("--repo-id", default="local/rlbench_manip_all_train")
    ap.add_argument("--exp-name", default="rlbench_manip_all")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--epochs", type=float, default=0,
                    help="if > 0, steps = ceil(epochs * dataset frames / batch size) (overrides --steps)")
    ap.add_argument("--lora", action="store_true", help="LoRA on the Gemma VLM and the action expert")
    ap.add_argument("--depth", action="store_true",
                    help="pi0_depth.Pi0Depth: + wrist depth image paired with the wrist RGB (dataset from --wrist-depth export)")
    ap.add_argument("--depth-adapter", action="store_true",
                    help="pi0_depth.Pi0DepthAdapter: own depth encoder, zero-gated residual on the wrist RGB tokens")
    ap.add_argument("--defm-npz", default=None,
                    help="with --depth-adapter: frozen DeFM ViT (defm_jax.py convert) as the depth encoder "
                         "(pi0_depth.Pi0DepthDeFM)")
    ap.add_argument("--pointcloud", action="store_true",
                    help="pi0_depth.Pi0PointCloud: wrist point-cloud tokens (depth 0.07-0.2 m) read only by the actions")
    ap.add_argument("--state-history", type=int, default=1,
                    help="stack the last N measured TCP states (current last) as the state; written to "
                         "<ckpt-dir>/state_history.json after training for the policy server")
    ap.add_argument("--history-stride", type=int, default=1, help="frames (30 Hz) between stacked states")
    ap.add_argument("--max-token-len", type=int, default=0, help="prompt tokens (0 = 200, or 448 with --state-history > 1)")
    ap.add_argument("--init-ckpt", default=None,
                    help="warm start from this trained checkpoint step dir (e.g. .../lora_split/10000)")
    ap.add_argument("--lr-offset", type=int, default=0,
                    help="with --init-ckpt: read the cosine LR curve at step + offset (continue the source run)")
    ap.add_argument("--lr-decay-steps", type=int, default=0, help="with --init-ckpt: cosine length (0 = offset + steps)")
    ap.add_argument("--no-wandb", action="store_true", help="disable the offline wandb log (loss curves)")
    ap.add_argument("--cameras", default=",".join(pi05_rlbench.CAMERAS),
                    help="dataset cameras fed to the model, comma-separated (e.g. 'wrist,head' for the RoboTwin "
                         "skill dataset of export_pi05_skill_lerobot.py); other image slots are masked out")
    ap.add_argument("--config-name", default=pi05_rlbench.CONFIG_NAME,
                    help="openpi config name (checkpoints under <out>/checkpoints/<config-name>/<exp-name>)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--save-interval", type=int, default=2000)
    ap.add_argument("--action-horizon", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(REPO, "runs", "pi05"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--norm-stats-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    pi05_rlbench.env_defaults(REPO)
    if a.epochs > 0:
        import json
        import math
        info = json.load(open(os.path.join(os.environ["HF_LEROBOT_HOME"], a.repo_id, "meta", "info.json")))
        a.steps = math.ceil(a.epochs * info["total_frames"] / a.batch_size)
        print(f"{a.epochs} epochs x {info['total_frames']} frames / batch {a.batch_size} -> {a.steps} steps", flush=True)
    if not a.no_wandb:
        os.environ.setdefault("WANDB_MODE", "offline")          # local loss curves, no network
        os.environ.setdefault("WANDB_DIR", os.path.join(a.out, "wandb"))
        os.makedirs(os.environ["WANDB_DIR"], exist_ok=True)
    if not 1 <= a.steps <= 200_000:
        raise SystemExit("--steps must be in [1, 200000]")
    if not (1 <= a.state_history <= 32 and 1 <= a.history_stride <= 30 and 0 <= a.max_token_len <= 1024):
        raise SystemExit("--state-history in [1, 32], --history-stride in [1, 30], --max-token-len in [0, 1024]")
    pi05_rlbench.env_defaults(REPO)            # before any lerobot import
    cfg = pi05_rlbench.register(pi05_rlbench.make_train_config(
        repo_id=a.repo_id, exp_name=a.exp_name, steps=a.steps, batch_size=a.batch_size, peak_lr=a.lr,
        save_interval=a.save_interval, action_horizon=a.action_horizon, lora=a.lora, depth=a.depth, depth_adapter=a.depth_adapter, pointcloud=a.pointcloud,
        cameras=tuple(a.cameras.split(",")), config_name=a.config_name, init_ckpt=a.init_ckpt, lr_offset=a.lr_offset, lr_decay_steps=a.lr_decay_steps or None, wandb=not a.no_wandb,
        defm=bool(a.defm_npz), defm_npz=a.defm_npz and os.path.abspath(a.defm_npz),
        state_history=a.state_history, max_token_len=a.max_token_len or None,
        checkpoint_base_dir=os.path.join(a.out, "checkpoints"), assets_base_dir=os.path.join(a.out, "assets")))
    if a.resume:
        import dataclasses
        cfg = pi05_rlbench.register(dataclasses.replace(cfg, resume=True))
    ds_dir = os.path.join(os.environ["HF_LEROBOT_HOME"], a.repo_id)
    print(f"config {cfg.name}/{cfg.exp_name}: steps {cfg.num_train_steps}, batch {cfg.batch_size}, "
          f"horizon {cfg.model.action_horizon}, cameras {a.cameras}, model {type(cfg.model).__name__}, dataset {ds_dir} (exists: {os.path.isdir(ds_dir)}), "
          f"state history {a.state_history} x stride {a.history_stride}, max_token_len {cfg.model.max_token_len}", flush=True)
    if a.dry_run:
        return
    if a.state_history > 1:
        pi05_rlbench.install_state_history(a.state_history, a.history_stride)
    stats = os.path.join(str(cfg.assets_dirs), a.repo_id, "norm_stats.json")
    if not os.path.exists(stats):
        print("computing norm stats ->", stats, flush=True)
        load_script(a.openpi_root, "compute_norm_stats").main(cfg.name)
    if a.norm_stats_only:
        return
    load_script(a.openpi_root, "train").main(cfg)
    if a.state_history > 1:              # after training: openpi refuses an existing checkpoint dir at the start
        import json
        json.dump({"state_history": a.state_history, "history_stride": a.history_stride},
                  open(os.path.join(str(cfg.checkpoint_dir), "state_history.json"), "w"))


if __name__ == "__main__":
    main()

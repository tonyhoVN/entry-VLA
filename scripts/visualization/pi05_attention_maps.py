#!/usr/bin/env python3
"""Action-to-image attention maps of pi0.5 checkpoints on the observation at the manipulation entry.

Input: entry requests saved by scripts/xvla/rollout_xvla_rlbench.py --dump-entry-request (the first phase-2 policy
request at the handoff: front / overhead / wrist RGB, wrist metric depth, TCP state, instruction). Every model gets
the same request, prepared exactly as scripts/pi05/pi05_policy_server.py does (JPEG q95 round trip, resize 256;
depth -> pi05_rlbench.wrist_depth_u8, nearest resize).

Attention: the flow-matching sampler is run step by step (10 steps, fixed noise), with the prefix (images +
language + discretised state) in the KV cache. In every suffix pass, the softmax attention of the action tokens
over the prefix keys is recorded in each Gemma layer, then averaged over layers, heads, action tokens and
denoising steps. The attention on each camera's 256 SigLIP tokens is reshaped to the 16 x 16 patch grid. The
depth models have no depth tokens: the depth feature is added to the wrist RGB tokens patch by patch, so the
wrist-depth panel shows the attention on those fused wrist tokens over the depth image. Colour scale: 0 to the
99th percentile of each model's patch attention over all its panels of one scene.

Run on the server in the openpi venv (one GPU, ~3 x 6 GB; models loaded one at a time):
  CUDA_VISIBLE_DEVICES=1 ~/ws_tony/openpi/.venv/bin/python scripts/visualization/pi05_attention_maps.py \\
      --requests runs/attention_open_microwave/requests/*.pkl --out runs/attention_open_microwave \\
      --model "RGB only=rgb:runs/pi05_lora/checkpoints/pi05_rlbench_manip/lora_split/15999" \\
      --model "Point-map adapter=adapter:runs/pi05_lora/checkpoints/pi05_rlbench_manip/lora_split_depthadapter/5999" \\
      --model "DeFM=defm:runs/pi05_lora/checkpoints/pi05_rlbench_manip/lora_split_defm/5999"
  ... --dry-run   # parse arguments and requests only (no model, no GPU)
"""

import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "pi05"))
import pi05_rlbench  # noqa: E402

CAMS = ("front", "overhead", "wrist")               # request image order (rollout VIEWS)
KINDS = {"rgb": {}, "adapter": {"depth_adapter": True}, "defm": {"depth_adapter": True, "defm": True}}
GRID = 16                                            # 224 / 14 SigLIP patches per side


def prep_rgb(rgb, size=256, quality=95):
    """As pi05_policy_server.prep: JPEG round trip in RGB order (as the export), INTER_AREA resize."""
    import cv2
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb), [cv2.IMWRITE_JPEG_QUALITY, quality])
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return im if im.shape[0] == size else cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)


def prep_depth(depth_m, size=256):
    import cv2
    im = pi05_rlbench.wrist_depth_u8(depth_m)
    return im if im.shape[0] == size else cv2.resize(im, (size, size), interpolation=cv2.INTER_NEAREST)


def model_inputs(req, depth):
    inp = dict(zip(CAMS, (prep_rgb(im) for im in req["images"])))
    inp.update(state=np.asarray(req["proprio"], np.float32)[:10], prompt=req["instruction"])
    if depth:
        inp["wrist_depth"] = prep_depth(req["wrist_depth"])
    return inp


def action_attention(policy, inp, num_steps=10, seed=0):
    """{camera: (16, 16) mean attention of the action tokens}, {camera: share of all prefix attention},
    {camera: (layers, 16, 16) per-layer attention (mean over denoising steps)}."""
    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask
    from pi0_depth import DEPTH_KEY

    model = policy._model
    x = policy._input_transform(dict(inp))
    x = jax.tree.map(lambda v: jnp.asarray(v)[np.newaxis, ...], x)
    obs = _model.Observation.from_dict(x)
    if hasattr(model, "_preprocess"):
        obs = model._preprocess(None, obs, False)
        tokens, pmask, par, seg = model._embed_prefix_seg(obs)
        attn = model._prefix_mask(make_attn_mask(pmask, par), seg)
    else:
        obs = _model.preprocess_observation(None, obs, train=False)
        tokens, pmask, par = model.embed_prefix(obs)
        attn = make_attn_mask(pmask, par)
    names = [n for n in obs.images if n != DEPTH_KEY]                 # prefix order: images, then language
    span = tokens.shape[1] - obs.tokenized_prompt.shape[1]
    assert span == GRID * GRID * len(names), (span, names)
    P = tokens.shape[1]
    _, kv = model.PaliGemma.llm([tokens, None], mask=attn, positions=jnp.cumsum(pmask, axis=1) - 1)

    captured, orig = [], jax.nn.softmax

    def softmax_capture(v, axis=-1, **kw):
        p = orig(v, axis=axis, **kw)
        red = p[..., :P].astype(jnp.float32).mean(axis=(1, 2, 3))[0]     # (P,) over heads, queries
        jax.debug.callback(lambda r: captured.append(np.asarray(r)), red)  # layers run inside a scan (traced)
        return p

    x_t = jax.random.normal(jax.random.key(seed), (1, model.action_horizon, model.action_dim))
    dt, t = -1.0 / num_steps, 1.0
    for _ in range(num_steps):
        suf, smask, sar, cond = model.embed_suffix(obs, x_t, jnp.full((1,), t))
        full = jnp.concatenate([jnp.repeat(pmask[:, None, :], suf.shape[1], 1), make_attn_mask(smask, sar)], -1)
        pos = jnp.sum(pmask, axis=-1)[:, None] + jnp.cumsum(smask, axis=-1) - 1
        jax.nn.softmax = softmax_capture
        try:
            (_, out), _ = model.PaliGemma.llm([None, suf], mask=full, positions=pos, kv_cache=kv, adarms_cond=[None, cond])
        finally:
            jax.nn.softmax = orig
        x_t = x_t + dt * model.action_out_proj(out[:, -model.action_horizon:])
        t += dt
    per_layer = np.asarray(captured).reshape(num_steps, -1, P).mean(0)   # (layers, P), steps averaged
    a = per_layer.mean(0)                                                # (P,), layers averaged
    slot2cam = {v: k for k, v in pi05_rlbench.SLOTS.items() if k in CAMS}
    maps, share, layers = {}, {}, {}
    for i, n in enumerate(names):
        if n in slot2cam:
            sl = slice(i * GRID * GRID, (i + 1) * GRID * GRID)
            maps[slot2cam[n]] = a[sl].reshape(GRID, GRID)
            layers[slot2cam[n]] = per_layer[:, sl].reshape(-1, GRID, GRID)
            share[slot2cam[n]] = float(a[sl].sum() / a.sum())
    share["language+state"] = float(a[span:].sum() / a.sum())
    return maps, share, layers


def overlay(ax, img, amap, vmax, title, gray=False):
    import cv2
    ax.imshow(img, cmap="gray" if gray else None)
    if amap is not None:
        up = cv2.resize(amap.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
        ax.imshow(np.clip(up / vmax, 0, 1), cmap="jet", alpha=0.5, vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", nargs="+", required=True, help="entry request pickles (--dump-entry-request)")
    ap.add_argument("--model", action="append", required=True, metavar="LABEL=KIND:CKPT",
                    help=f"KIND in {sorted(KINDS)}; repeat per model (rows in the order given)")
    ap.add_argument("--repo-id", default="local/rlbench_manip_all_train", help="RGB run's dataset (norm stats)")
    ap.add_argument("--depth-repo-id", default="local/rlbench_manip_all_depth_train", help="depth runs' dataset")
    ap.add_argument("--num-steps", type=int, default=10, help="denoising steps (as served)")
    ap.add_argument("--seed", type=int, default=0, help="noise seed, the same for every model and scene")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    files = sorted(f for p in a.requests for f in glob.glob(p))
    models = []
    for m in a.model:
        label, _, rest = m.partition("=")
        kind, _, ckpt = rest.partition(":")
        if kind not in KINDS or not ckpt:
            raise SystemExit(f"bad --model {m!r}")
        models.append((label, kind, ckpt))
    if not files:
        raise SystemExit("no request files")
    if not 1 <= a.num_steps <= 50:
        raise SystemExit("--num-steps must be in [1, 50]")
    reqs = {os.path.splitext(os.path.basename(f))[0]: pickle.load(open(f, "rb")) for f in files}
    print(f"{len(reqs)} requests, models: {[(l, k) for l, k, _ in models]}")
    if a.dry_run:
        return
    os.makedirs(a.out, exist_ok=True)
    pi05_rlbench.env_defaults(REPO)
    from openpi.policies import policy_config

    res = {name: {} for name in reqs}
    for label, kind, ckpt in models:
        depth = kind != "rgb"
        cfg = pi05_rlbench.register(pi05_rlbench.make_train_config(
            action_horizon=30, lora=True, repo_id=a.depth_repo_id if depth else a.repo_id, **KINDS[kind]))
        policy = policy_config.create_trained_policy(cfg, ckpt)
        for name, req in reqs.items():
            maps, share, layers = action_attention(policy, model_inputs(req, depth), a.num_steps, a.seed)
            res[name][label] = {"maps": maps, "share": share, "kind": kind}
            np.savez(os.path.join(a.out, f"{name}__{kind}.npz"), **{f"{c}_layers": v for c, v in layers.items()})
            print(label, name, {k: round(v, 3) for k, v in share.items()}, flush=True)
        del policy

    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summary = {}
    for name, req in reqs.items():
        imgs = dict(zip(CAMS, (prep_rgb(im) for im in req["images"])))
        dimg = prep_depth(req["wrist_depth"])[..., 0]
        fig, axes = plt.subplots(len(models), 4, figsize=(11, 2.9 * len(models) + 0.4), squeeze=False)
        for r, (label, kind, _) in enumerate(models):
            R = res[name][label]
            vmax = np.percentile(np.concatenate([v.ravel() for v in R["maps"].values()]), 99)
            for c, cam in enumerate(CAMS):
                overlay(axes[r, c], imgs[cam], R["maps"][cam], vmax, f"{cam} RGB  ({100 * R['share'][cam]:.0f}%)")
            if kind == "rgb":
                overlay(axes[r, 3], dimg, None, vmax, "wrist depth (not an input)", gray=True)
            else:
                overlay(axes[r, 3], dimg, R["maps"]["wrist"], vmax, "wrist depth (fused wrist tokens)", gray=True)
            axes[r, 0].set_ylabel(label, fontsize=11)
        fig.suptitle(f"{req.get('task', '')} {name}: action-token attention at the entry  \"{req['instruction']}\"",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"{name}.png"), dpi=130)
        plt.close(fig)
        summary[name] = {label: res[name][label]["share"] for label, _, _ in models}
        base = next((l for l, k, _ in models if k == "rgb"), None)
        others = [(l, k) for l, k, _ in models if k != "rgb"]
        if base and others:                         # where each depth model attends more / less than RGB only
            B = res[name][base]["maps"]
            D = {l: {c: res[name][l]["maps"][c] - B[c] for c in CAMS} for l, _ in others}
            lim = max(np.abs(v).max() for d in D.values() for v in d.values())
            fig, axes = plt.subplots(len(others), 4, figsize=(11, 2.9 * len(others) + 0.6), squeeze=False)
            for r, (label, _) in enumerate(others):
                for c, cam in enumerate(CAMS + ("wrist",)):
                    img = imgs[cam] if c < 3 else dimg
                    ax = axes[r, c]
                    ax.imshow(img, cmap="gray" if c == 3 else None)
                    up = cv2.resize(D[label][cam].astype(np.float32), (img.shape[1], img.shape[0]),
                                    interpolation=cv2.INTER_CUBIC)
                    im = ax.imshow(up, cmap="RdBu_r", alpha=0.6, vmin=-lim, vmax=lim)
                    ax.set_title(f"{cam} {'depth' if c == 3 else 'RGB'}", fontsize=9)
                    ax.set_xticks([]), ax.set_yticks([])
                axes[r, 0].set_ylabel(f"{label} − {base}", fontsize=10)
            fig.colorbar(im, ax=axes, fraction=0.02, label="attention difference (red: depth model attends more)")
            fig.suptitle(f"{req.get('task', '')} {name}: attention difference to {base}", fontsize=10)
            fig.savefig(os.path.join(a.out, f"{name}_diff.png"), dpi=130)
            plt.close(fig)
    json.dump({"note": "share of action-token attention on each camera's tokens (rest: language + state)",
               "models": [{"label": l, "kind": k, "ckpt": c} for l, k, c in models], "shares": summary},
              open(os.path.join(a.out, "attention_shares.json"), "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

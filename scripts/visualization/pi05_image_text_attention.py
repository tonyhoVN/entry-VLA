#!/usr/bin/env python3
"""Prefix image/text attention on saved entry observations, with explicit Q/K direction.

Captures a single prefix forward per checkpoint, without denoising, actions, a simulator,
or dataset iteration. Instruction tokens exclude prompt controls and discretized state.
Raw softmax probabilities retain their original all-prefix normalization. Attention is
an association diagnostic, not a causal explanation.
"""

import argparse
import glob
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pi05_attention_maps import CAMS, GRID, KINDS, REPO, model_inputs, prep_rgb  # noqa: E402
import pi05_rlbench  # noqa: E402


def cross_attention_blocks(probabilities, image_span, text_indices, xp=np):
    """Return [image patch, instruction token] blocks for both query directions.

    Input is [batch=1, head axes..., queries, keys]. Average heads only, never
    normalize over the selected keys. The second block transposes text-query rows
    so both returned arrays have identical coordinates.
    """
    if probabilities.ndim < 4 or probabilities.shape[0] != 1:
        raise ValueError("expected batch=1 attention with explicit head axes")
    if probabilities.shape[-2] != probabilities.shape[-1]:
        raise ValueError("expected square prefix attention")
    if not 0 < image_span < probabilities.shape[-1] or not len(text_indices):
        raise ValueError("nonempty image and instruction spans are required")
    if any(i < image_span or i >= probabilities.shape[-1] for i in text_indices):
        raise ValueError("instruction indices must be inside the language span")
    heads = tuple(range(1, probabilities.ndim - 2))
    indices = xp.asarray(text_indices)
    image_to_text = xp.take(probabilities[..., :image_span, :], indices, axis=-1)
    text_to_image = xp.take(probabilities, indices, axis=-2)[..., :image_span]
    return image_to_text.mean(axis=heads)[0], text_to_image.mean(axis=heads)[0].T


def instruction_indices(ids, valid, tokenizer, instruction):
    """Locate instruction text by decoded character overlap, including split words."""
    valid_positions = np.flatnonzero(np.asarray(valid, bool))
    ids = [int(np.asarray(ids)[i]) for i in valid_positions]
    decoded = tokenizer.decode(ids)
    clean = instruction.strip().replace("_", " ").replace("\n", " ")
    start = decoded.find(clean)
    if start < 0 or not clean:
        raise ValueError(f"instruction not found intact in decoded prompt: {decoded!r}")
    end = start + len(clean)
    lengths = [len(tokenizer.decode(ids[:i])) for i in range(len(ids) + 1)]
    indices = [i for i in range(len(ids)) if lengths[i + 1] > start and lengths[i] < end]
    if not indices:
        raise ValueError("no instruction tokens found")
    return [int(valid_positions[i]) for i in indices], [tokenizer.id_to_piece(ids[i]) for i in indices], decoded


def find_tokenizer(transform):
    """Reuse the policy's loaded SentencePiece processor without downloading assets."""
    if hasattr(transform, "_tokenizer") and hasattr(transform._tokenizer, "decode"):
        return transform._tokenizer
    if hasattr(transform, "tokenizer"):
        found = find_tokenizer(transform.tokenizer)
        if found is not None:
            return found
    for child in getattr(transform, "transforms", ()):
        found = find_tokenizer(child)
        if found is not None:
            return found
    return None


def prefix_attention(policy, inp):
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_lib
    from openpi.models.pi0 import make_attn_mask

    # Match policy preprocessing, and identify image/token spans before tracing.
    model = policy._model
    transformed = policy._input_transform(dict(inp))
    batched = jax.tree.map(lambda v: jnp.asarray(v)[None], transformed)
    obs = model_lib.Observation.from_dict(batched)
    if hasattr(model, "_preprocess"):
        obs = model._preprocess(None, obs, False)
        tokens, pmask, par, seg = model._embed_prefix_seg(obs)
        mask = model._prefix_mask(make_attn_mask(pmask, par), seg)
    else:
        obs = model_lib.preprocess_observation(None, obs, train=False)
        tokens, pmask, par = model.embed_prefix(obs)
        mask = make_attn_mask(pmask, par)
    names = [n for n in obs.images if n != pi05_rlbench.DEPTH_KEY]
    image_span = tokens.shape[1] - obs.tokenized_prompt.shape[1]
    if image_span != GRID * GRID * len(names):
        raise ValueError(f"unexpected image token layout: {image_span}, {names}")
    tokenizer = find_tokenizer(policy._input_transform)
    if tokenizer is None:
        raise ValueError("cannot locate the policy's loaded tokenizer")
    indices, pieces, prompt = instruction_indices(
        np.asarray(obs.tokenized_prompt)[0], np.asarray(obs.tokenized_prompt_mask)[0], tokenizer, inp["prompt"])
    absolute = [image_span + i for i in indices]

    # Capture only cross-modal blocks, avoiding host copies of full P-by-P matrices.
    captured = []
    original = jax.nn.softmax

    def capture(logits, axis=-1, **kwargs):
        probabilities = original(logits, axis=axis, **kwargs)
        forward, reverse = cross_attention_blocks(probabilities, image_span, absolute, xp=jnp)
        jax.debug.callback(lambda a, b: captured.append((np.asarray(a), np.asarray(b))),
                           forward, reverse, ordered=True)
        return probabilities

    jax.nn.softmax = capture
    try:
        output = model.PaliGemma.llm([tokens, None], mask=mask, positions=jnp.cumsum(pmask, axis=1) - 1)
        jax.block_until_ready(output)
        jax.effects_barrier()
    finally:
        jax.nn.softmax = original
    if not captured:
        raise RuntimeError("no Transformer attention captured")
    forward = np.stack([a for a, _ in captured])
    reverse = np.stack([b for _, b in captured])

    # Keep per-layer and per-token probabilities for later inspection and replotting.
    result = {"pieces": pieces, "indices": indices, "decoded_prompt": prompt,
              "layer_count": len(captured), "image_to_text": {}, "text_to_image": {}}
    slots = {v: k for k, v in pi05_rlbench.SLOTS.items() if k in CAMS}
    for i, name in enumerate(names):
        if name not in slots or not bool(np.asarray(obs.image_masks[name])[0]):
            continue
        sl = slice(i * GRID * GRID, (i + 1) * GRID * GRID)
        result["image_to_text"][slots[name]] = forward[:, sl].reshape(-1, GRID, GRID, len(pieces))
        result["text_to_image"][slots[name]] = reverse[:, sl].reshape(-1, GRID, GRID, len(pieces))
    return result


def render_results(req, results, out, name):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images = dict(zip(CAMS, (prep_rgb(im) for im in req["images"])))
    title = f'{req.get("task", "")} {name}: {req["instruction"]}'

    # Comparable scales across checkpoints within each direction, never per-panel min/max.
    for direction, caption in [("image_to_text", "Q=image patch, K=instruction tokens (sum over instruction keys)"),
                               ("text_to_image", "Q=instruction tokens, K=image patch (mean over instruction queries)")]:
        maps = {label: {cam: (layers.mean(0).sum(-1) if direction == "image_to_text"
                              else layers.mean(0).mean(-1)) for cam, layers in r[direction].items()}
                for label, r in results.items()}
        vmax = max(float(np.percentile(a, 99)) for row in maps.values() for a in row.values())
        vmax = max(vmax, 1e-12)
        height = 3.2 * len(results) + 1.2
        fig, axes = plt.subplots(len(results), 3, figsize=(12, height), squeeze=False)
        for row, (label, cams) in enumerate(maps.items()):
            for col, cam in enumerate(CAMS):
                ax = axes[row, col]
                ax.imshow(images[cam])
                if cam in cams:
                    up = cv2.resize(cams[cam], (images[cam].shape[1], images[cam].shape[0]), interpolation=cv2.INTER_NEAREST)
                    ax.imshow(up, cmap="magma", alpha=.65, vmin=0, vmax=vmax)
                ax.set_title(f'{cam}{" (RGB + depth fused)" if cam == "wrist" and results[label]["kind"] != "rgb" else ""}', fontsize=11)
                ax.set_xticks([]); ax.set_yticks([])
            axes[row, 0].set_ylabel(label, fontsize=12)
        fig.suptitle(title + "\n" + caption + "\nMean over layers and heads. One prefix forward. State tokens excluded.", fontsize=11)
        fig.subplots_adjust(top=1 - 1.1 / height, bottom=.04, left=.08, right=.9, hspace=.3)
        cax = fig.add_axes([.93, .15, .015, .62])
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap="magma"), cax=cax, label="raw softmax probability")
        fig.savefig(out / f"{name}_{direction}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Literal image-to-text matrix: instruction key tokens against raster-order patch queries.
    vmax = max(float(np.percentile(a.mean(0), 99)) for r in results.values() for a in r["image_to_text"].values())
    fig, axes = plt.subplots(len(results), 3, figsize=(16, max(3, 2.8 * len(results))), squeeze=False)
    for row, (label, result) in enumerate(results.items()):
        for col, cam in enumerate(CAMS):
            ax = axes[row, col]
            a = result["image_to_text"][cam].mean(0).reshape(GRID * GRID, -1).T
            ax.imshow(a, aspect="auto", cmap="magma", vmin=0, vmax=max(vmax, 1e-12))
            ax.set_yticks(range(len(result["pieces"])), result["pieces"], fontsize=9)
            ax.set_title(f"{label}: {cam}", fontsize=11)
            ax.set_xlabel("Image query patch (row-major 0–255)")
            if col == 0:
                ax.set_ylabel("Instruction key token")
    fig.suptitle(title + "\nImage queries → instruction keys. Raw probability, mean over layers and heads.", fontsize=12)
    fig.tight_layout(rect=(0, 0, .94, .91))
    cax = fig.add_axes([.95, .16, .012, .62])
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, max(vmax, 1e-12)), cmap="magma"), cax=cax)
    fig.savefig(out / f"{name}_image_to_text_tokens.png", dpi=150)
    plt.close(fig)

    # Show each instruction key spatially, rather than only its sum over the prompt.
    for label, result in results.items():
        count = len(result["pieces"])
        height = 3.0 * count + 1.1
        fig, axes = plt.subplots(count, 3, figsize=(12, height), squeeze=False)
        for row, piece in enumerate(result["pieces"]):
            for col, cam in enumerate(CAMS):
                ax = axes[row, col]
                ax.imshow(images[cam])
                a = result["image_to_text"][cam].mean(0)[..., row]
                up = cv2.resize(a, (images[cam].shape[1], images[cam].shape[0]), interpolation=cv2.INTER_NEAREST)
                ax.imshow(up, cmap="magma", alpha=.65, vmin=0, vmax=max(vmax, 1e-12))
                ax.set_title(cam, fontsize=11)
                ax.set_xticks([]); ax.set_yticks([])
            axes[row, 0].set_ylabel(f'Key: {piece.replace("▁", " ").strip()}', fontsize=12)
        fig.suptitle(title + f"\n{label}: image query patches → individual instruction key tokens\nRaw softmax probability, averaged over layers and heads.", fontsize=11)
        fig.subplots_adjust(top=1 - 1.0 / height, bottom=.04, left=.1, right=.9, hspace=.3)
        cax = fig.add_axes([.93, .15, .015, .62])
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, max(vmax, 1e-12)), cmap="magma"), cax=cax)
        fig.savefig(out / f'{name}__{result["kind"]}_word_maps.png', dpi=150, bbox_inches="tight")
        plt.close(fig)


def load_saved_results(directories, name):
    """Reload raw blocks for offline comparison plots, without any model dependencies."""
    results = {}
    for directory in directories:
        directory = Path(directory)
        meta = json.loads((directory / "metadata.json").read_text())
        for label, entry in meta["requests"][name].items():
            if label in results:
                raise ValueError(f"duplicate model label: {label}")
            result = dict(entry)
            with np.load(directory / f'{name}__{entry["kind"]}.npz', allow_pickle=False) as arrays:
                for direction in ("image_to_text", "text_to_image"):
                    result[direction] = {cam: arrays[f"{direction}_{cam}"] for cam in CAMS}
            results[label] = result
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--requests", nargs="+", required=True)
    ap.add_argument("--model", action="append", default=[], metavar="LABEL=KIND:CHECKPOINT")
    ap.add_argument("--plot-from", nargs="+", help="replot/compare saved result directories, no model loading")
    ap.add_argument("--repo-id", default="local/rlbench_manip_all_train")
    ap.add_argument("--depth-repo-id", default="local/rlbench_manip_all_depth_train")
    ap.add_argument("--max-requests", type=int, default=1, help="bounded saved observations, 1–10")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="validate local paths and request metadata only")
    args = ap.parse_args()
    if bool(args.model) == bool(args.plot_from):
        ap.error("provide either --model or --plot-from")
    if not 1 <= args.max_requests <= 10:
        ap.error("--max-requests must be 1–10")
    files = sorted({f for pattern in args.requests for f in glob.glob(pattern)})[:args.max_requests]
    if not files:
        ap.error("no request files matched")
    models = []
    for spec in args.model:
        label, sep, rest = spec.partition("=")
        kind, colon, checkpoint = rest.partition(":")
        if not sep or not colon or not label or kind not in KINDS or not Path(checkpoint).is_dir():
            ap.error(f"invalid model or missing local checkpoint: {spec!r}")
        if label in [m[0] for m in models] or kind in [m[1] for m in models]:
            ap.error("model labels and kinds must be unique")
        models.append((label, kind, checkpoint))
    # Request pickles are trusted local rollout artifacts, never downloaded inputs.
    requests = {}
    for file in files:
        with open(file, "rb") as handle:
            req = pickle.load(handle)
        if len(req["images"]) != len(CAMS) or not req["instruction"]:
            ap.error(f"bad observation metadata: {file}")
        if any(kind != "rgb" for _, kind, _ in models) and "wrist_depth" not in req:
            ap.error(f"depth checkpoint needs wrist_depth: {file}")
        requests[Path(file).stem] = req
    print(json.dumps({"requests": list(requests), "models": models, "prefix_forwards": len(models) * len(requests)}, indent=2), flush=True)
    if args.plot_from:
        saved = {name: load_saved_results(args.plot_from, name) for name in requests}
        if args.dry_run:
            return
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, req in requests.items():
            render_results(req, saved[name], out, name)
        print("replotted", out, flush=True)
        return
    if args.dry_run:
        return

    pi05_rlbench.env_defaults(REPO)
    from openpi.policies import policy_config
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {name: {} for name in requests}
    for label, kind, checkpoint in models:
        cfg = pi05_rlbench.register(pi05_rlbench.make_train_config(
            action_horizon=30, lora=True, repo_id=args.depth_repo_id if kind != "rgb" else args.repo_id,
            **KINDS[kind]))
        policy = policy_config.create_trained_policy(cfg, checkpoint)
        for name, req in requests.items():
            result = prefix_attention(policy, model_inputs(req, kind != "rgb"))
            result["kind"] = kind
            results[name][label] = result
            arrays = {f"{direction}_{cam}": a for direction in ("image_to_text", "text_to_image")
                      for cam, a in result[direction].items()}
            np.savez_compressed(out / f"{name}__{kind}.npz", **arrays,
                                token_pieces=np.asarray(result["pieces"]), token_indices=np.asarray(result["indices"]))
            print(label, name, result["layer_count"], result["pieces"], flush=True)
        del policy
    for name, req in requests.items():
        render_results(req, results[name], out, name)
    meta = {"note": "Single prefix forward per checkpoint; no actions or denoising. Raw softmax over all prefix keys. Instruction only, excluding state/control/padding. Attention is not a causal attribution.",
            "models": models, "requests": {name: {label: {k: v for k, v in result.items() if k not in ("image_to_text", "text_to_image")}
                                                      for label, result in rows.items()} for name, rows in results.items()}}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Frozen DeFM depth ViT (github.com/leggedrobotics/defm, Apache-2.0; Patel et al. 2026, arXiv:2601.18923) in JAX
(flax nnx), so pi0.5 (openpi, JAX) can embed the wrist depth image with it inside the model.

DeFM is a DINOv2-style ViT pretrained by self-distillation on ~60M depth images. This file re-implements its
forward pass (patch embed 14 x 14 -> + cls token + position embedding -> blocks [LayerNorm -> attention ->
LayerScale; LayerNorm -> SwiGLU -> LayerScale] -> final LayerNorm; the patch tokens of the last layer, as
DeFM's get_intermediate_layers(n=1, norm=True)) and its metric-aware 3-channel input:
    log = log1p(clip(Z, 0, 100 m)); c1 = log / log1p(100); c2 = clip(log / log1p(9), 0, 1);
    c3 = per-image min-max of log; then (c - DEFM_MEAN) / DEFM_STD.
At 224 x 224 the token grid is 16 x 16, the same grid as SigLIP's wrist tokens in pi0.5.

The weights are DefmWeight variables (not nnx.Param), so openpi never trains them (its trainable filter is
nnx.Param minus the freeze filter), keeps no optimizer state for them and does not cast them to bf16 in
training. They come from a .npz written by this script's `convert` command.

Convert (server, openpi venv, which has torch; DeFM source cloned to ext/defm; downloads the weights once from
the Hugging Face repo leggedrobotics/defm):
  ~/ws_tony/openpi/.venv/bin/python scripts/pi05/defm_jax.py convert --defm-root ext/defm --model defm_vit_s14 \\
      --out data/pi05/defm/defm_vit_s14.npz
`convert` also runs the torch and JAX models on the same random depth images (CPU) and prints the max error.
"""

import argparse
import os
import sys

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

DEFM_MEAN = (0.248880, 0.495620, 0.492858)
DEFM_STD = (0.139357, 0.271314, 0.297177)
ARCH = {"defm_vit_s14": dict(dim=384, depth=12, heads=6), "defm_vit_l14": dict(dim=1024, depth=24, heads=16)}
PATCH, GRID = 14, 16                       # 224 x 224 input -> 16 x 16 patch tokens


def ffn_hidden(dim):
    """SwiGLUFFNFused hidden width of DeFM / DINOv2 (mlp_ratio 4)."""
    return (int(4 * dim * 2 / 3) + 7) // 8 * 8


def weight_shapes(dim, depth, heads=None):
    h = ffn_hidden(dim)
    s = {"patch_w": (PATCH, PATCH, 3, dim), "patch_b": (dim,), "cls": (1, 1, dim), "pos": (1, 1 + GRID * GRID, dim),
         "norm_w": (dim,), "norm_b": (dim,)}
    for i in range(depth):
        s.update({f"b{i}_n1_w": (dim,), f"b{i}_n1_b": (dim,), f"b{i}_qkv_w": (dim, 3 * dim), f"b{i}_qkv_b": (3 * dim,),
                  f"b{i}_proj_w": (dim, dim), f"b{i}_proj_b": (dim,), f"b{i}_ls1": (dim,),
                  f"b{i}_n2_w": (dim,), f"b{i}_n2_b": (dim,), f"b{i}_w12_w": (dim, 2 * h), f"b{i}_w12_b": (2 * h,),
                  f"b{i}_w3_w": (h, dim), f"b{i}_w3_b": (dim,), f"b{i}_ls2": (dim,)})
    return s


def defm_input(depth_img, near, far, z_noise=None):
    """depth_img (b, H, W, 3) in [-1, 1] (pi05_rlbench.wrist_depth_u8 after openpi's normalisation: [near, far] m
    -> [0, 1]) -> (b, H, W, 3) DeFM input. z_noise (b, H, W) metres, optional."""
    Z = near + (depth_img[..., 0].astype(jnp.float32) + 1.0) / 2.0 * (far - near)
    if z_noise is not None:
        Z = Z + z_noise
    lg = jnp.log1p(jnp.clip(Z, 0.0, 100.0))
    c1 = lg / np.log1p(100.0)
    c2 = jnp.clip(lg / np.log1p(9.0), 0.0, 1.0)
    lo, hi = lg.min(axis=(1, 2), keepdims=True), lg.max(axis=(1, 2), keepdims=True)
    c3 = jnp.where(hi > lo, (lg - lo) / jnp.maximum(hi - lo, 1e-12), 0.0)
    return (jnp.stack([c1, c2, c3], -1) - jnp.asarray(DEFM_MEAN)) / jnp.asarray(DEFM_STD)


class DefmWeight(nnx.Variable):
    """A frozen pretrained weight: not an nnx.Param, so openpi neither trains nor casts it."""


class DefmViT(nnx.Module):
    def __init__(self, rngs: nnx.Rngs, model="defm_vit_s14"):
        arch = ARCH[model]
        self.dim, self.depth, self.heads = arch["dim"], arch["depth"], arch["heads"]
        for k, shp in weight_shapes(**arch).items():   # placeholders; real values from the .npz
            v = 0.02 * jax.random.normal(rngs.params(), shp)
            if k.endswith(("n1_w", "n2_w", "norm_w")):
                v = v + 1.0
            setattr(self, k, DefmWeight(v))

    def _w(self, k):
        return getattr(self, k).value.astype(jnp.float32)

    @staticmethod
    def _ln(x, w, b):
        mu = x.mean(-1, keepdims=True)
        var = jnp.square(x - mu).mean(-1, keepdims=True)
        return (x - mu) * jax.lax.rsqrt(var + 1e-6) * w + b

    def __call__(self, x):
        """x (b, 224, 224, 3) DeFM input (defm_input) -> (b, 256, dim) last-layer patch tokens, row-major."""
        w = self._w
        x = jax.lax.conv_general_dilated(x.astype(jnp.float32), w("patch_w"), (PATCH, PATCH), "VALID",
                                         dimension_numbers=("NHWC", "HWIO", "NHWC")) + w("patch_b")
        b = x.shape[0]
        x = x.reshape(b, -1, self.dim)
        x = jnp.concatenate([jnp.broadcast_to(w("cls"), (b, 1, self.dim)), x], 1) + w("pos")
        hd = self.dim // self.heads
        for i in range(self.depth):
            y = self._ln(x, w(f"b{i}_n1_w"), w(f"b{i}_n1_b"))
            qkv = (y @ w(f"b{i}_qkv_w") + w(f"b{i}_qkv_b")).reshape(b, -1, 3, self.heads, hd)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]                    # (b, N, heads, hd)
            att = jax.nn.softmax(jnp.einsum("bqhd,bkhd->bhqk", q * hd ** -0.5, k), -1)
            y = jnp.einsum("bhqk,bkhd->bqhd", att, v).reshape(b, -1, self.dim)
            x = x + w(f"b{i}_ls1") * (y @ w(f"b{i}_proj_w") + w(f"b{i}_proj_b"))
            y = self._ln(x, w(f"b{i}_n2_w"), w(f"b{i}_n2_b"))
            x1, x2 = jnp.split(y @ w(f"b{i}_w12_w") + w(f"b{i}_w12_b"), 2, -1)
            x = x + w(f"b{i}_ls2") * ((jax.nn.silu(x1) * x2) @ w(f"b{i}_w3_w") + w(f"b{i}_w3_b"))
        return self._ln(x, w("norm_w"), w("norm_b"))[:, 1:]


def load_npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


# ---------------------------------------------------------------- torch -> npz
def torch_to_npz(model, dim, depth):
    """DeFM torch ViT -> {name: array} in the layout of weight_shapes."""
    blocks = [b for chunk in model.blocks for b in (chunk if hasattr(chunk, "__iter__") else [chunk])
              if b.__class__.__name__ != "Identity"]
    assert len(blocks) == depth, (len(blocks), depth)
    t = lambda p: p.detach().float().cpu().numpy()                   # noqa: E731
    lin = lambda m: (t(m.weight).T, t(m.bias))                        # noqa: E731
    out = {"patch_w": t(model.patch_embed.proj.weight).transpose(2, 3, 1, 0), "patch_b": t(model.patch_embed.proj.bias),
           "cls": t(model.cls_token), "pos": t(model.pos_embed), "norm_w": t(model.norm.weight), "norm_b": t(model.norm.bias)}
    for i, bl in enumerate(blocks):
        out[f"b{i}_n1_w"], out[f"b{i}_n1_b"] = t(bl.norm1.weight), t(bl.norm1.bias)
        out[f"b{i}_qkv_w"], out[f"b{i}_qkv_b"] = lin(bl.attn.qkv)
        out[f"b{i}_proj_w"], out[f"b{i}_proj_b"] = lin(bl.attn.proj)
        out[f"b{i}_ls1"], out[f"b{i}_ls2"] = t(bl.ls1.gamma), t(bl.ls2.gamma)
        out[f"b{i}_n2_w"], out[f"b{i}_n2_b"] = t(bl.norm2.weight), t(bl.norm2.bias)
        out[f"b{i}_w12_w"], out[f"b{i}_w12_b"] = lin(bl.mlp.w12)
        out[f"b{i}_w3_w"], out[f"b{i}_w3_b"] = lin(bl.mlp.w3)
    want = weight_shapes(dim, depth)
    assert set(out) == set(want) and all(out[k].shape == want[k] for k in want), "layout mismatch"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="DeFM torch checkpoint -> npz for DefmViT, with a torch/JAX parity check")
    c.add_argument("--defm-root", default="ext/defm", help="clone of github.com/leggedrobotics/defm")
    c.add_argument("--model", default="defm_vit_s14", choices=sorted(ARCH))
    c.add_argument("--weights", help="local <model>.pth (default: download from the HF repo leggedrobotics/defm)")
    c.add_argument("--out", required=True)
    c.add_argument("--dry-run", action="store_true", help="random-init torch model: layout + parity only, "
                                                          "no download, nothing written")
    a = ap.parse_args()
    os.environ.setdefault("XFORMERS_DISABLED", "1")           # plain torch attention / SwiGLU (as the JAX port)
    sys.path.insert(0, os.path.abspath(a.defm_root))
    import torch
    from defm.model_factory import create_defm_model, get_defm_config, load_defm_weights
    from defm.utils.utils import convert_to_3channel_metric
    arch = ARCH[a.model]
    if a.dry_run:
        model = create_defm_model(a.model, pretrained=False)
        for p in model.parameters():                            # non-trivial values everywhere
            torch.nn.init.normal_(p, std=0.05)
    else:
        model = create_defm_model(a.model, pretrained=False)
        path = a.weights
        if path is None:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(repo_id="leggedrobotics/defm", filename=f"{a.model}.pth")
        load_defm_weights(model, path)
    cfg = get_defm_config(a.model)
    assert cfg.patch_size == PATCH and cfg.num_register_tokens == 0 and cfg.global_crops_size == PATCH * GRID, cfg
    model.eval()
    w = torch_to_npz(model, arch["dim"], arch["depth"])

    # parity: same depth images through DeFM's own preprocessing + torch model and through defm_input + DefmViT
    from pi05_rlbench import DEPTH_FAR, DEPTH_NEAR
    rng = np.random.default_rng(0)
    u8 = rng.integers(0, 256, (2, 224, 224)).astype(np.uint8)
    u8[1, :50] = 0                                                  # clipped-near band
    Z = DEPTH_NEAR + u8.astype(np.float32) / 255 * (DEPTH_FAR - DEPTH_NEAR)
    ref_in = np.stack([(convert_to_3channel_metric(z) - DEFM_MEAN) / DEFM_STD for z in Z]).astype(np.float32)
    with torch.no_grad():
        ref = model.get_intermediate_layers(torch.from_numpy(ref_in).permute(0, 3, 1, 2), n=1)[0].numpy()
    vit = DefmViT(nnx.Rngs(0), a.model)
    for k, v in w.items():
        getattr(vit, k).value = jnp.asarray(v)
    img = np.repeat((u8.astype(np.float32) / 255 * 2 - 1)[..., None], 3, -1)
    jin = np.asarray(defm_input(jnp.asarray(img), DEPTH_NEAR, DEPTH_FAR))
    out = np.asarray(vit(jnp.asarray(jin)))
    print(f"{a.model}: {len(w)} arrays, {sum(v.size for v in w.values()) / 1e6:.1f}M params; tokens {out.shape}; "
          f"max |input diff| {np.abs(jin - ref_in).max():.2e}; max |token diff| {np.abs(out - ref).max():.2e} "
          f"(token std {ref.std():.3f})")
    assert np.abs(out - ref).max() < 1e-3 * max(1.0, np.abs(ref).max()), "JAX port disagrees with torch DeFM"
    if a.dry_run:
        print("dry run: nothing written")
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **w)
    print("wrote", a.out)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()

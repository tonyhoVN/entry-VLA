#!/usr/bin/env python3
"""Action-to-image attention of a SmolVLA skill checkpoint, simulation frames vs real deployment frames, plus a
background-ablation test of whether the head-camera background changes the predicted chunk.

Question: does the real background (lab clutter above the table in the ego/head view) pull the action expert's
attention, and does it change the prediction? Attention alone cannot answer the second part (high attention is not
the same as influence), so every frame is also re-run with the head-image background painted a flat colour and the
action change is compared to the change caused by a different flow-matching noise seed.

Inputs (configs/visualization/smolvla_attention_realcam_left50.yaml):
  sim:  frames of the checkpoint's LeRobot training export (head, wrist, state, task index)
  real: ros_deploy bare-VLA records runs/ros_deploy/bare_vla/<run>/vla_task_<call>.npz (head, wrist, state = what the
        server received) + bare_vla_task.json (instruction, arm)
Every request is prepared exactly as scripts/smolvla/smolvla_policy_server.py does it (the same Runner class):
JPEG round trip (real frames, as served; the sim export frames are already decoded demo images, so none), INTER_AREA
resize to 240 x 320, then lerobot resizes with LEFT/TOP padding to 512 x 512 (240 x 320 -> 384 x 512 + 128 black
rows on top).

Attention (lerobot 0.6.1 SmolVLA, attention_mode cross_attn, 16 VLM layers):
  prefix tokens = [head image 64][wrist image 64][language 48 (padded)][state 1] (no image special tokens),
  suffix tokens = 16 noisy action tokens. In each of the 10 denoising steps, every expert layer runs one attention
  call whose queries are the 16 action tokens (cross-attention layers: keys = prefix only; self-attention layers:
  keys = prefix + suffix). We recompute the softmax of those calls (same math as eager_attention_forward) and keep
  the probabilities on the prefix keys, averaged over heads and action tokens. Maps average over layers and steps.
  Each image's 64 tokens form an 8 x 8 grid over the padded 512 x 512 canvas (SigLIP 32 x 32 patches of 16 px,
  pixel-shuffled 4 x 4 -> one token per 64 x 64 px cell, row-major); --check-token-order verifies the order.
  Only the top 2 grid rows are padding (head and wrist alike); a token row covers 40 rows of the 240-row image.

Outputs (--out): attention_<label>.png per frame (original + ablated, head + wrist), summary_maps.png (all frames,
one shared colour scale), modality_fractions.png, layer_fractions.png, summary.json.

Run on the server in the smolvla env (one GPU, < 3 GB; HF_HUB_OFFLINE stops implicit downloads):
  HF_HUB_OFFLINE=1 ~/miniconda3/envs/smolvla/bin/python scripts/visualization/smolvla_attention_maps.py \\
      --config configs/visualization/smolvla_attention_realcam_left50.yaml --device cuda:1
  ... --dry-run            # config, sample files and checkpoint metadata only (no torch model, no GPU)
  ... --check-token-order  # also verify the image-token grid order with a vision-only probe
  ... --plot-only OUT      # figures only, from OUT/summary.json + arrays.npz (the smolvla env has no matplotlib:
                           # copy OUT and plot in an env that has it, e.g. entryvla)
"""

import argparse
import importlib.util
import io
import json
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from entry_vla.deploy.smolvla_io import format_task, prepare_image  # noqa: E402

CANVAS = 512                 # lerobot SmolVLA resize_imgs_with_padding (checked against the checkpoint config)
MAX_SAMPLES = 24             # bound: each sample costs 3 forward passes
SEGMENTS = ("head", "wrist", "language", "state")


# ----------------------------------------------------------------------------------------------------------------
# Geometry: where each image token sits in the original image
# ----------------------------------------------------------------------------------------------------------------
def pad_geometry(h, w, canvas=CANVAS):
    """lerobot resize_with_pad (left/top padding): the image is scaled by s = min(canvas/h, canvas/w) to (rh, rw)
    and placed at the bottom-right of the canvas. Returns (scale, pad_top, pad_left, rh, rw)."""
    s = min(canvas / h, canvas / w)
    rh, rw = int(h * s), int(w * s)
    return s, canvas - rh, canvas - rw, rh, rw


def cell_regions(grid, h, w, bg_frac, canvas=CANVAS):
    """Label each grid cell by where its centre falls in the ORIGINAL image:
    'pad' (black padding), 'bg' (image rows above bg_frac * h, i.e. above the table line), 'scene' (the rest).
    Returns a (grid, grid) array of strings."""
    _, pt, pl, rh, rw = pad_geometry(h, w, canvas)
    cell = canvas / grid
    out = np.empty((grid, grid), dtype=object)
    for r in range(grid):
        for c in range(grid):
            # centre of the cell in canvas pixels -> fractional position inside the resized image
            yc, xc = (r + 0.5) * cell, (c + 0.5) * cell
            fy, fx = (yc - pt) / rh, (xc - pl) / rw
            if fy < 0 or fx < 0:
                out[r, c] = "pad"
            elif fy < bg_frac:
                out[r, c] = "bg"
            else:
                out[r, c] = "scene"
    return out


def padded_display(img_chw01, canvas=CANVAS):
    """The exact picture SigLIP sees (before the [-1, 1] shift), as uint8 HWC: resize to fit, pad left/top black."""
    import cv2
    img = (np.asarray(img_chw01).transpose(1, 2, 0) * 255).round().astype(np.uint8)
    _, pt, pl, rh, rw = pad_geometry(img.shape[0], img.shape[1], canvas)
    out = np.zeros((canvas, canvas, 3), np.uint8)
    out[pt:, pl:] = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Attention math (same as lerobot SmolVLMWithExpertModel.eager_attention_forward, probabilities only)
# ----------------------------------------------------------------------------------------------------------------
def attention_probs(q, k, mask, num_heads, num_kv_heads):
    """q (B, L, Hq, D), k (B, S, Hkv, D), mask (B, L, S) bool -> probs (B, Hq, L, S) float32.
    Grouped-query attention: each KV head serves num_heads // num_kv_heads consecutive query heads (the
    expand + reshape in lerobot is a repeat_interleave on the head axis)."""
    import torch
    groups = num_heads // num_kv_heads
    k = k.repeat_interleave(groups, dim=2)                         # (B, S, Hq, D)
    qf = q.to(torch.float32).transpose(1, 2)                       # (B, Hq, L, D)
    kf = k.to(torch.float32).transpose(1, 2)                       # (B, Hq, S, D)
    logits = torch.matmul(qf, kf.transpose(2, 3)) * (q.shape[-1] ** -0.5)
    logits = torch.where(mask[:, None, :, :], logits, torch.finfo(torch.float32).min)
    return torch.softmax(logits, dim=-1)


def split_prefix(vec, seg_lens):
    """Cut a per-key vector over the prefix into the named segments (head, wrist, language, state)."""
    out, i = {}, 0
    for name, n in seg_lens:
        out[name] = vec[i:i + n]
        i += n
    if i != len(vec):
        raise ValueError(f"segments cover {i} keys, prefix has {len(vec)}")
    return out


def summarise(calls, prefix_len, seg_lens, grid, regions):
    """calls: list of (S,) attention vectors (mean over heads and action tokens), one per expert attention call.
    Returns maps and fractions:
      raw fractions:    share of ALL attention mass (self-attention layers also attend to the action tokens)
      prefix fractions: share of the attention that lands on the prefix
      per-image maps:   (grid, grid) mean attention per token
      bg_share:         share of an image's attention on its 'bg' cells (above the table line), and on 'pad' cells"""
    A = np.stack([c[:prefix_len] for c in calls])                  # (n_calls, prefix_len)
    suffix_mass = np.array([c[prefix_len:].sum() for c in calls])  # 0 in cross-attention layers
    mean = A.mean(0)
    seg = split_prefix(mean, seg_lens)
    total_prefix = mean.sum()
    res = {"suffix_mass": float(suffix_mass.mean()),
           "raw_fraction": {k: float(v.sum()) for k, v in seg.items()},
           "prefix_fraction": {k: float(v.sum() / total_prefix) for k, v in seg.items()},
           "maps": {}, "region_share": {}}
    for cam in ("head", "wrist"):
        m = seg[cam].reshape(grid, grid)
        res["maps"][cam] = m
        tot = m.sum()
        res["region_share"][cam] = {r: float(m[regions[cam] == r].sum() / tot) for r in ("pad", "bg", "scene")}
    # per-call (layer, step) image fractions, for the layer plot
    res["per_call_prefix_fraction"] = [
        {k: float(v.sum() / max(a.sum(), 1e-12)) for k, v in split_prefix(a, seg_lens).items()} for a in A]
    return res


# ----------------------------------------------------------------------------------------------------------------
# Samples
# ----------------------------------------------------------------------------------------------------------------
def load_sim(root, episode, frame):
    """One frame of a LeRobot v2.1 export: head / wrist RGB uint8, state (10,), task text."""
    import pandas as pd
    from PIL import Image
    f = os.path.join(root, "data", "chunk-000", f"episode_{episode:06d}.parquet")
    df = pd.read_parquet(f, columns=["head", "wrist", "state", "task_index"])
    if not 0 <= frame < len(df):
        raise ValueError(f"{f}: frame {frame} outside [0, {len(df)})")
    row = df.iloc[frame]
    img = {c: np.array(Image.open(io.BytesIO(row[c]["bytes"])).convert("RGB")) for c in ("head", "wrist")}
    tasks = {}
    with open(os.path.join(root, "meta", "tasks.jsonl")) as fh:
        for line in fh:
            t = json.loads(line)
            tasks[int(t["task_index"])] = t["task"]
    return {"images": img, "state": np.asarray(row["state"], np.float32), "task": tasks[int(row["task_index"])]}


def load_real(runs_dir, run, call, arm_prompt):
    """One policy query of a ros_deploy bare-VLA run: the head / wrist RGB and the state the server received, and
    the task text built the way the client sends it ('<arm> arm: <instruction>' when the checkpoint expects it)."""
    d = os.path.join(runs_dir, run)
    z = np.load(os.path.join(d, f"vla_task_{call:03d}.npz"))
    meta = json.load(open(os.path.join(d, "bare_vla_task.json")))
    return {"images": {"head": z["head"], "wrist": z["wrist"]}, "state": np.asarray(z["state"], np.float32),
            "task": format_task(meta["instruction"], meta["arm"], arm_prompt)}


def paint_background(img, bg_frac, color):
    """Ablation: replace image rows above bg_frac * H (the area behind the table) with one flat colour."""
    out = np.array(img, copy=True)
    out[: int(round(bg_frac * out.shape[0]))] = np.asarray(color, np.uint8)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Model wrapper: Runner from the policy server + attention capture
# ----------------------------------------------------------------------------------------------------------------
def load_server_module():
    """Import scripts/smolvla/smolvla_policy_server.py so requests are prepared by the served code path."""
    p = os.path.join(REPO, "scripts", "smolvla", "smolvla_policy_server.py")
    spec = importlib.util.spec_from_file_location("smolvla_policy_server", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AttentionProbe:
    """Wraps vlm_with_expert.eager_attention_forward and embed_image on the loaded policy (instance attributes, so
    the class and other models are untouched). Output of the wrapped calls is the original output."""

    def __init__(self, runner):
        self.runner = runner
        self.vwe = runner.policy.model.vlm_with_expert
        self.H = runner.H
        self._attn, self._embed = self.vwe.eager_attention_forward, self.vwe.embed_image
        self.vwe.eager_attention_forward = self._attn_hook
        self.vwe.embed_image = self._embed_hook
        self.clear()

    def clear(self):
        self.calls, self.img_tokens, self.prefix_len = [], [], None

    def _embed_hook(self, img):
        out = self._embed(img)
        self.img_tokens.append(int(out.shape[1]))           # tokens per image, in image_features order
        return out

    def _attn_hook(self, attention_mask, batch_size, head_dim, q, k, v):
        L, S = q.shape[1], k.shape[1]
        if L == S and self.prefix_len is None:
            self.prefix_len = S                               # prefix prefill: queries = keys = prefix tokens
        elif L == self.H:
            # denoising pass: the 16 action tokens query the prefix (+ themselves in self-attention layers)
            p = attention_probs(q, k, attention_mask, self.vwe.num_attention_heads, self.vwe.num_key_value_heads)
            self.calls.append(p[0].mean(dim=(0, 1)).detach().cpu().numpy())   # mean over heads, action tokens
        return self._attn(attention_mask, batch_size, head_dim, q, k, v)

    def run(self, req, jpeg, seed):
        """One served forward pass with a reseeded noise generator; returns (actions (16, 10), calls, layout)."""
        self.clear()
        self.runner.jpeg = jpeg
        self.runner.reset(seed)                               # same noise for every request with the same seed
        actions = self.runner.act(req)
        n_img = sum(self.img_tokens)
        lang = self.prefix_len - n_img - 1                    # 1 state token closes the prefix
        cams = self.runner.cams
        seg_lens = [(c, n) for c, n in zip(cams, self.img_tokens)] + [("language", lang), ("state", 1)]
        return actions, list(self.calls), {"prefix_len": self.prefix_len, "seg_lens": seg_lens}


def check_token_order(runner, img_hw):
    """Vision-only probe of the token grid order: brighten one cell of a grey image and find which of the 64 tokens
    changes most. Row-major order means cell (r, c) -> token r * grid + c."""
    import torch
    vwe = runner.policy.model.vlm_with_expert
    dev = next(vwe.parameters()).device
    from lerobot.policies.common.vla_utils import resize_with_pad
    base = torch.full((1, 3) + tuple(img_hw), 0.5, device=dev)
    results = []
    for (fy, fx) in ((0.9, 0.1), (0.5, 0.9)):                 # bottom-left and right-middle of the image
        probe = base.clone()
        y, x = int(fy * img_hw[0]), int(fx * img_hw[1])
        probe[..., max(0, y - 20):y + 20, max(0, x - 20):x + 20] = 1.0
        e = []
        for im in (base, probe):
            im = resize_with_pad(im, CANVAS, CANVAS, pad_value=0) * 2 - 1
            with torch.no_grad():
                e.append(vwe.embed_image(im.to(dtype=next(vwe.parameters()).dtype)).float())
        diff = (e[1] - e[0]).norm(dim=-1)[0].cpu().numpy()
        grid = int(round(len(diff) ** 0.5))
        _, pt, pl, rh, rw = pad_geometry(*img_hw)
        cell = CANVAS / grid
        expect = (int((pt + fy * rh) // cell), int((pl + fx * rw) // cell))
        got = divmod(int(diff.argmax()), grid)
        results.append({"probe_frac_yx": [fy, fx], "expected_cell": list(expect), "argmax_cell": list(got),
                        "ok": tuple(expect) == tuple(got)})
    return results


# ----------------------------------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------------------------------
def overlay(ax, img, amap, vmax, regions, title, crop=(0, 0)):
    """Image the model saw + attention per token, nearest-upsampled so cells stay visible; the table line
    (bg/scene boundary) is drawn in cyan. crop = (pad_top, pad_left): drop the black padding of the canvas from
    both the image and the upsampled map, so only the original picture is shown."""
    from matplotlib import cm
    pt, pl = crop
    up = np.kron(amap, np.ones((CANVAS // amap.shape[0], CANVAS // amap.shape[1])))
    ax.imshow(img[pt:, pl:])
    ax.imshow(cm.inferno(np.clip(up[pt:, pl:] / vmax, 0, 1)), alpha=0.55)
    cell = CANVAS // amap.shape[0]
    for r in range(amap.shape[0] - 1):                        # boundary between a 'bg' row and a 'scene' row
        if (regions[r] == "bg").any() and (regions[r + 1] == "scene").all():
            ax.axhline((r + 1) * cell - pt - 0.5, color="cyan", lw=1, ls="--")
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="required unless --plot-only")
    ap.add_argument("--plot-only", default=None, metavar="OUT",
                    help="only draw the figures from OUT/summary.json + arrays.npz (needs matplotlib, no model)")
    ap.add_argument("--show-padding", action="store_true",
                    help="figures: keep the black letterbox padding (default: original image area only)")
    ap.add_argument("--ablation-panels", action="store_true",
                    help="figures: add the background-painted head / wrist panels (default: original images only)")
    ap.add_argument("--checkpoint", default=None, help="override config checkpoint")
    ap.add_argument("--device", default=None, help="override config device (cpu or cuda:N)")
    ap.add_argument("--seed", type=int, default=None, help="override config noise seed")
    ap.add_argument("--out", default=None, help="override config output directory")
    ap.add_argument("--check-token-order", action="store_true", help="vision-only probe of the token grid order")
    ap.add_argument("--dry-run", action="store_true", help="config, sample files, checkpoint metadata only")
    a = ap.parse_args()
    if a.plot_only:
        make_figures(a.plot_only, a.show_padding, a.ablation_panels)
        return
    if not a.config:
        raise SystemExit("--config is required (or --plot-only OUT)")

    # ---- 1. config + bounds -------------------------------------------------------------------------------------
    cfg = yaml.safe_load(open(a.config))
    ckpt = a.checkpoint or cfg["checkpoint"]
    device = a.device or cfg.get("device", "cuda:1")
    seed = int(cfg.get("seed", 0) if a.seed is None else a.seed)
    out = a.out or cfg["out"]
    bg_frac = float(cfg["background_rows_frac"])
    abl = cfg.get("ablation", {})
    if not (device == "cpu" or device.startswith("cuda")):
        raise SystemExit("device must be cpu or cuda:N")
    if not 0.0 < bg_frac < 1.0:
        raise SystemExit("background_rows_frac must be in (0, 1)")
    sim_s = [dict(s, kind="sim") for s in cfg.get("sim", {}).get("samples", [])]
    real_s = [dict(s, kind="real", run=str(s["run"])) for s in cfg.get("real", {}).get("samples", [])]
    samples = sim_s + real_s
    if not samples or len(samples) > MAX_SAMPLES:
        raise SystemExit(f"need 1..{MAX_SAMPLES} samples, got {len(samples)}")

    # ---- 2. checkpoint metadata (no torch) + sample files --------------------------------------------------------
    srv = load_server_module()
    info = srv.check_checkpoint(ckpt)
    ccfg = json.load(open(os.path.join(ckpt, "config.json")))
    if ccfg.get("add_image_special_tokens"):
        raise SystemExit("checkpoint uses image special tokens: the prefix layout here assumes none")
    if list(ccfg.get("resize_imgs_with_padding", [])) != [CANVAS, CANVAS]:
        raise SystemExit(f"resize_imgs_with_padding {ccfg.get('resize_imgs_with_padding')} != [{CANVAS}, {CANVAS}]")
    missing = []
    for s in samples:
        if s["kind"] == "sim":
            p = os.path.join(cfg["sim"]["root"], "data", "chunk-000", f"episode_{int(s['episode']):06d}.parquet")
        else:
            p = os.path.join(cfg["real"]["runs_dir"], s["run"], f"vla_task_{int(s['call']):03d}.npz")
        if not os.path.exists(p):
            missing.append(p)
    if missing:
        raise SystemExit("missing sample files:\n  " + "\n  ".join(missing))
    if a.dry_run:
        print(json.dumps({"dry_run": True, "checkpoint": ckpt, "device": device, "seed": seed, "out": out,
                          "n_sim": len(sim_s), "n_real": len(real_s), "background_rows_frac": bg_frac,
                          "ablation": abl, "arm_prompt": info.get("arm_prompt")}, indent=1))
        return

    # ---- 3. model, served code path ------------------------------------------------------------------------------
    img_hw = tuple(cfg.get("image_hw", [240, 320]))
    runner = srv.Runner(ckpt, device, seed, 0, img_hw,
                        {k: info[k] for k in ("frame", "frame_source", "gripper_state", "closed_margin_m",
                                              "gripper_state_source", "arm_prompt", "arm_prompt_source")})
    probe = AttentionProbe(runner)
    os.makedirs(out, exist_ok=True)
    token_order = check_token_order(runner, img_hw) if a.check_token_order else None

    # ---- 4. load requests; the ablation colour defaults to the median sim head-background pixel -------------------
    reqs = []
    for s in samples:
        if s["kind"] == "sim":
            r = load_sim(cfg["sim"]["root"], int(s["episode"]), int(s["frame"]))
            jpeg, label = 0, f"sim_ep{int(s['episode']):03d}_f{int(s['frame']):03d}"
        else:
            r = load_real(cfg["real"]["runs_dir"], s["run"], int(s["call"]), bool(info.get("arm_prompt", True)))
            jpeg, label = int(cfg["real"].get("jpeg_quality", 95)), f"real_{s['run']}_c{int(s['call']):02d}"
        reqs.append((s, r, jpeg, s.get("label", label)))
    color = abl.get("fill_rgb", "auto")
    if color == "auto":
        bg = [r["images"]["head"][: int(bg_frac * r["images"]["head"].shape[0])].reshape(-1, 3)
              for s, r, _, _ in reqs if s["kind"] == "sim"]
        if not bg:
            raise SystemExit("ablation.fill_rgb auto needs at least one sim sample")
        color = np.median(np.concatenate(bg), axis=0).round().astype(int).tolist()

    # ---- 5. per frame: original pass, noise-baseline pass, background-ablated pass ------------------------------
    results, arrays = [], {}
    for i, (s, r, jpeg, label) in enumerate(reqs):
        A0, calls0, lay = probe.run(r, jpeg, seed)
        grid = int(round(lay["seg_lens"][0][1] ** 0.5))
        regions = {cam: cell_regions(grid, *img_hw, bg_frac) for cam in ("head", "wrist")}
        s0 = summarise(calls0, lay["prefix_len"], lay["seg_lens"], grid, regions)
        # noise baseline: same input, another noise draw -> how much the chunk moves by chance alone
        A1, _, _ = probe.run(r, jpeg, seed + 1)
        dn = np.linalg.norm(A1[:, :3] - A0[:, :3], axis=1)
        rec = {"label": label, "kind": s["kind"], "task": r["task"], "state": r["state"].round(4).tolist(),
               "layout": {"prefix_len": lay["prefix_len"], "seg_lens": lay["seg_lens"], "grid": grid,
                          "n_attention_calls": len(calls0)},
               "original": {k: v for k, v in s0.items() if k != "maps"},
               "noise_baseline": {"mean_dxyz_m": float(dn.mean()), "max_dxyz_m": float(dn.max()),
                                  "mean_dgrip": float(np.abs(A1[:, 9] - A0[:, 9]).mean())},
               "actions_xyz_first_last": [A0[0, :3].round(4).tolist(), A0[-1, :3].round(4).tolist()]}
        # what SigLIP saw (padded canvas) + the token maps, kept for plotting (possibly on another machine)
        for cam in ("head", "wrist"):
            arrays[f"{i}/disp_{cam}"] = padded_display(prepare_image(r["images"][cam], img_hw, jpeg))
            arrays[f"{i}/map_{cam}"] = s0["maps"][cam]
        arrays[f"{i}/actions"] = A0
        if abl.get("enabled", True):
            # ablation: head background flattened (the wrist view is left as is); same noise as the original
            r2 = dict(r, images=dict(r["images"], head=paint_background(r["images"]["head"], bg_frac, color)))
            A2, calls2, _ = probe.run(r2, jpeg, seed)
            s2 = summarise(calls2, lay["prefix_len"], lay["seg_lens"], grid, regions)
            d = np.linalg.norm(A2[:, :3] - A0[:, :3], axis=1)
            rec["ablated"] = {k: v for k, v in s2.items() if k not in ("maps", "per_call_prefix_fraction")}
            rec["ablation_effect"] = {"mean_dxyz_m": float(d.mean()), "max_dxyz_m": float(d.max()),
                                      "mean_dgrip": float(np.abs(A2[:, 9] - A0[:, 9]).mean()),
                                      "ratio_to_noise": float(d.mean() / max(dn.mean(), 1e-9))}
            arrays[f"{i}/disp_abl_head"] = padded_display(prepare_image(r2["images"]["head"], img_hw, jpeg))
            arrays[f"{i}/map_abl_head"] = s2["maps"]["head"]
            arrays[f"{i}/map_abl_wrist"] = s2["maps"]["wrist"]
            arrays[f"{i}/actions_abl"] = A2
        results.append(rec)
        o, rs = rec["original"]["prefix_fraction"], rec["original"]["region_share"]["head"]
        print(f"{label:30s} head {o['head']:.2f} wrist {o['wrist']:.2f} lang {o['language']:.2f} "
              f"state {o['state']:.2f} | head-img bg {rs['bg']:.2f} pad {rs['pad']:.2f}"
              + (f" | ablation dxyz {rec['ablation_effect']['mean_dxyz_m'] * 100:.2f} cm "
                 f"(noise {dn.mean() * 100:.2f} cm)" if "ablation_effect" in rec else ""), flush=True)

    # ---- 6. save, then plot if matplotlib is importable here (else: --plot-only OUT on a machine that has it) -----
    n_layers = results[0]["layout"]["n_attention_calls"] // int(ccfg.get("num_steps", 10))
    summary = {"checkpoint": os.path.abspath(ckpt), "seed": seed, "background_rows_frac": bg_frac,
               "image_hw": list(img_hw), "ablation_fill_rgb": color, "token_order_check": token_order,
               "n_layers_per_step": n_layers, "frames": results}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(out, "arrays.npz"), **arrays)
    print(f"wrote {out}/summary.json, arrays.npz")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print(f"matplotlib missing in this env: copy {out} and run --plot-only {out} where it is installed")
        return
    make_figures(out, a.show_padding, a.ablation_panels)


def make_figures(out, show_padding=False, ablation_panels=False):
    """All figures from summary.json + arrays.npz. One shared colour scale (99th percentile of every token
    attention, all frames, head and wrist) so sim and real panels compare directly."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summ = json.load(open(os.path.join(out, "summary.json")))
    arr = np.load(os.path.join(out, "arrays.npz"))
    results, hw, bg_frac = summ["frames"], tuple(summ["image_hw"]), summ["background_rows_frac"]
    grid = results[0]["layout"]["grid"]
    regions = cell_regions(grid, *hw, bg_frac)                  # same for head and wrist (same size)
    allv = np.concatenate([arr[f"{i}/map_{c}"].ravel() for i in range(len(results)) for c in ("head", "wrist")])
    vmax = float(np.percentile(allv, 99))
    # crop: the letterbox padding (top rows for 240 x 320) is not part of the camera image; its attention share is
    # still reported in the titles and summary.json
    _, pt, pl, _, _ = pad_geometry(*hw)
    crop = (0, 0) if show_padding else (pt, pl)
    # the colour scale ignores padding tokens when they are not shown
    if not show_padding:
        keep = (regions != "pad").ravel()
        allv = np.concatenate([arr[f"{i}/map_{c}"].ravel()[keep] for i in range(len(results))
                               for c in ("head", "wrist")])
        vmax = float(np.percentile(allv, 99))

    # per frame: head, wrist, and (if run) the same with the head background painted
    for i, r in enumerate(results):
        abl = ablation_panels and f"{i}/map_abl_head" in arr.files
        ncol = 4 if abl else 2
        fig, axs = plt.subplots(1, ncol, figsize=(3.2 * ncol, 3.0 if crop[0] else 3.6))
        o = r["original"]
        overlay(axs[0], arr[f"{i}/disp_head"], arr[f"{i}/map_head"], vmax, regions,
                f"head  (bg {o['region_share']['head']['bg']:.2f}, pad {o['region_share']['head']['pad']:.2f})", crop=crop)
        overlay(axs[1], arr[f"{i}/disp_wrist"], arr[f"{i}/map_wrist"], vmax, regions, "wrist", crop=crop)
        if abl:
            e = r["ablation_effect"]
            overlay(axs[2], arr[f"{i}/disp_abl_head"], arr[f"{i}/map_abl_head"], vmax, regions,
                    f"head, bg painted: dxyz {e['mean_dxyz_m'] * 100:.1f} cm\n"
                    f"(noise {r['noise_baseline']['mean_dxyz_m'] * 100:.1f} cm)", crop=crop)
            overlay(axs[3], arr[f"{i}/disp_wrist"], arr[f"{i}/map_abl_wrist"], vmax, regions, 
                    "wrist (input unchanged)", crop=crop)
        pf = o["prefix_fraction"]
        fig.suptitle(f"{r['label']}   prefix share: head {pf['head']:.2f}  wrist {pf['wrist']:.2f}  "
                     f"lang {pf['language']:.2f}  state {pf['state']:.2f}", fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.9))                 # room for the suptitle above two-line panel titles
        fig.savefig(os.path.join(out, f"attention_{r['label']}.png"), dpi=110)
        plt.close(fig)

    # all frames, one figure, shared scale
    fig, axs = plt.subplots(len(results), 2, figsize=(6.4, 3.2 * len(results)), squeeze=False)
    for i, r in enumerate(results):
        overlay(axs[i, 0], arr[f"{i}/disp_head"], arr[f"{i}/map_head"], vmax, regions, f"{r['label']} head", crop=crop)
        overlay(axs[i, 1], arr[f"{i}/disp_wrist"], arr[f"{i}/map_wrist"], vmax, regions, "wrist", crop=crop)
    fig.suptitle(f"action->image attention, shared scale (vmax {vmax:.2e} per token)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "summary_maps.png"), dpi=90)
    plt.close(fig)

    # modality fractions + head background share, one bar group per frame
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    x = np.arange(len(results))
    bottom = np.zeros(len(results))
    for k in SEGMENTS:
        v = np.array([r["original"]["prefix_fraction"][k] for r in results])
        axs[0].bar(x, v, bottom=bottom, label=k)
        bottom += v
    axs[0].set_ylabel("share of attention on the prefix")
    axs[0].legend(fontsize=7)
    for j, reg in enumerate(("pad", "bg", "scene")):
        axs[1].bar(x + (j - 1) * 0.27, [r["original"]["region_share"]["head"][reg] for r in results], 0.27, label=reg)
    axs[1].set_ylabel("share of head-image attention")
    axs[1].legend(fontsize=7)
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels([r["label"] for r in results], rotation=60, ha="right", fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "modality_fractions.png"), dpi=110)
    plt.close(fig)

    # per-layer fractions (calls are step-major: step 0 layers 0..n-1, step 1 ...), sim vs real mean
    n_layers = summ["n_layers_per_step"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for kind, ls in (("sim", "-"), ("real", "--")):
        rr = [r for r in results if r["kind"] == kind]
        if not rr:
            continue
        for k in SEGMENTS:
            v = np.array([[c[k] for c in r["original"]["per_call_prefix_fraction"]] for r in rr])  # (n, calls)
            ax.plot(v.reshape(len(rr), -1, n_layers).mean(axis=(0, 1)), ls, label=f"{kind} {k}")
    ax.set_xlabel("expert attention layer")
    ax.set_ylabel("share of prefix attention")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "layer_fractions.png"), dpi=110)
    plt.close(fig)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()

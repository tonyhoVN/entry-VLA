"""Offline tests of scripts/visualization/smolvla_attention_maps.py helpers (synthetic data, no model)."""

import importlib.util
import os

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location(
    "smolvla_attention_maps", os.path.join(REPO, "scripts", "visualization", "smolvla_attention_maps.py"))
sam = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sam)


def test_pad_geometry_matches_lerobot_left_top_padding():
    # 240 x 320 -> scale 1.6 -> 384 x 512, 128 rows of padding on top, none on the left
    s, pt, pl, rh, rw = sam.pad_geometry(240, 320)
    assert (s, pt, pl, rh, rw) == (1.6, 128, 0, 384, 512)


def test_cell_regions_rows():
    reg = sam.cell_regions(8, 240, 320, 0.5)
    assert (reg[:2] == "pad").all()          # 128 px of padding = 2 rows of 64 px cells
    assert (reg[2:5] == "bg").all()          # image rows 0..120 of 240 = 3 token rows
    assert (reg[5:] == "scene").all()


def test_paint_background():
    img = np.zeros((10, 4, 3), np.uint8)
    out = sam.paint_background(img, 0.5, [1, 2, 3])
    assert (out[:5] == [1, 2, 3]).all() and (out[5:] == 0).all() and (img == 0).all()


def test_split_prefix_and_summarise():
    seg = [("head", 4), ("wrist", 4), ("language", 3), ("state", 1)]
    prefix_len = 12
    rng = np.random.default_rng(0)
    calls = []
    for _ in range(6):
        v = rng.random(prefix_len + 2)
        calls.append(v / v.sum())
    reg = {c: sam.cell_regions(2, 2, 2, 0.5, canvas=2) for c in ("head", "wrist")}
    res = sam.summarise(calls, prefix_len, seg, 2, reg)
    assert abs(sum(res["prefix_fraction"].values()) - 1) < 1e-9
    assert abs(sum(res["raw_fraction"].values()) + res["suffix_mass"] - 1) < 1e-9
    assert abs(sum(res["region_share"]["head"].values()) - 1) < 1e-9
    with pytest.raises(ValueError):
        sam.split_prefix(np.ones(5), [("a", 2)])


def test_attention_probs_matches_naive_gqa():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    B, L, S, Hq, Hkv, D = 1, 3, 5, 4, 2, 8
    q = torch.randn(B, L, Hq, D, generator=g)
    k = torch.randn(B, S, Hkv, D, generator=g)
    mask = torch.ones(B, L, S, dtype=torch.bool)
    mask[:, :, -1] = False
    p = sam.attention_probs(q, k, mask, Hq, Hkv)
    # naive: query head h uses kv head h // (Hq // Hkv) (lerobot expand + reshape order)
    for h in range(Hq):
        kh = k[0, :, h // (Hq // Hkv)]
        logit = q[0, :, h] @ kh.T / D ** 0.5
        logit[:, -1] = -float("inf")
        assert torch.allclose(p[0, h], torch.softmax(logit, -1), atol=1e-6)

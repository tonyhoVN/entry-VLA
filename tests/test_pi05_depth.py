import importlib.util
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "pi05"))
import pi05_rlbench  # noqa: E402


def test_wrist_depth_clip_and_scale():
    d = np.array([[0.0, 0.05, 0.275], [0.5, 0.9, 3.0]], np.float32)
    u = pi05_rlbench.wrist_depth_unit(d)
    np.testing.assert_allclose(u, [[0, 0, 0.5], [1, 1, 1]], atol=1e-6)
    im = pi05_rlbench.wrist_depth_u8(d)
    assert im.shape == (2, 3, 3) and im.dtype == np.uint8
    assert (im[..., 0] == im[..., 2]).all()
    np.testing.assert_array_equal(im[..., 0], [[0, 0, 128], [255, 255, 255]])


@pytest.mark.skipif(importlib.util.find_spec("openpi") is None, reason="openpi not installed")
def test_depth_prefix_mask():
    import jax.numpy as jnp
    from pi0_depth import SEG_DEPTH, SEG_OTHER, SEG_WRIST, depth_prefix_mask

    seg = jnp.array([SEG_OTHER, SEG_WRIST, SEG_DEPTH, SEG_OTHER])     # front, wrist, depth, language
    m = np.asarray(depth_prefix_mask(jnp.ones((1, 4, 4), bool), seg))[0]
    np.testing.assert_array_equal(m, [[1, 1, 0, 1],    # other views / language: everything but depth
                                      [1, 1, 0, 1],    # wrist RGB: everything but depth
                                      [0, 1, 1, 0],    # depth: wrist RGB + depth only
                                      [1, 1, 0, 1]])
    pad = jnp.ones((1, 4, 4), bool).at[:, :, 1].set(False)              # padding stays masked
    assert not np.asarray(depth_prefix_mask(pad, seg))[0, :, 1].any()


@pytest.mark.skipif(importlib.util.find_spec("openpi") is None, reason="openpi not installed")
def test_wrist_point_map_geometry():
    import jax.numpy as jnp
    from pi0_depth import WRIST_C_PX, WRIST_F_PX, wrist_point_map

    u = np.full((1, 224, 224), 0.5, np.float32)                    # Z = 0.275 m everywhere
    u[0, 0, 0] = 0.0                                               # clipped at near -> invalid
    pm = np.asarray(wrist_point_map(jnp.asarray(np.repeat((u * 2 - 1)[..., None], 3, -1))))
    assert pm.shape == (1, 224, 224, 4)
    np.testing.assert_allclose(pm[0, 5, 5, 2], 0.0, atol=1e-6)     # (Z - mid) / half at Z = mid
    x256 = (111 + 0.5) * 256 / 224 - 0.5                           # column 111 in the 256 px intrinsics frame
    np.testing.assert_allclose(pm[0, 50, 111, 0], (x256 - WRIST_C_PX) / WRIST_F_PX * 0.275 / 0.5, rtol=1e-5)
    assert pm[0, 0, 0, 3] == -1 and pm[0, 5, 5, 3] == 1


def _pose10(rng):
    q = rng.normal(size=4)
    R = pi05_rlbench.quat_xyzw_to_R(q)
    return np.concatenate([rng.normal(size=3), pi05_rlbench.rot6d_xvla(R), [float(rng.random() > 0.5)]])


def test_entry_frame_round_trip():
    rng = np.random.default_rng(0)
    entry = _pose10(rng)
    poses = np.stack([_pose10(rng) for _ in range(5)])
    rel = pi05_rlbench.to_entry_frame(entry, poses)
    np.testing.assert_allclose(pi05_rlbench.from_entry_frame(entry, rel), poses, atol=1e-5)
    e_rel = pi05_rlbench.to_entry_frame(entry, entry)                 # the entry itself -> identity pose
    np.testing.assert_allclose(e_rel[:3], 0, atol=1e-6)
    np.testing.assert_allclose(pi05_rlbench.rot6d_xvla_to_R(e_rel[3:9]), np.eye(3), atol=1e-6)
    # relative pose is invariant to a rigid motion of entry + trajectory together
    Rg = pi05_rlbench.quat_xyzw_to_R(rng.normal(size=4)); tg = rng.normal(size=3)
    move = lambda P: np.concatenate([P[..., :3] @ Rg.T + tg,
                                     np.stack([pi05_rlbench.rot6d_xvla(Rg @ pi05_rlbench.rot6d_xvla_to_R(x[3:9]))
                                               for x in np.atleast_2d(P)]).reshape(P[..., 3:9].shape), P[..., 9:]], -1)
    np.testing.assert_allclose(pi05_rlbench.to_entry_frame(move(entry), move(poses)), rel, atol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec("openpi") is None, reason="openpi not installed")
def test_pointcloud_mask_and_encoder():
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    from pi0_depth import SEG_OTHER, SEG_PC, SEG_WRIST, PointCloudEncoder, pc_prefix_mask

    seg = jnp.array([SEG_OTHER, SEG_WRIST, SEG_PC, SEG_PC])
    m = np.asarray(pc_prefix_mask(jnp.ones((1, 4, 4), bool), seg))[0]
    np.testing.assert_array_equal(m, [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]])
    enc = PointCloudEncoder(32, nnx.Rngs(0))
    u = np.ones((2, 224, 224), np.float32)                             # all beyond PC_FAR -> no points
    u[1, :28, :28] = 0.5                                               # sample 1: points in cell 0 only
    tok = np.asarray(enc(jnp.asarray(np.repeat((u * 2 - 1)[..., None], 3, -1))))
    assert tok.shape == (2, 64, 32) and np.isfinite(tok).all()
    np.testing.assert_allclose(tok[0, 1:], tok[1, 1:], atol=1e-6)      # empty cells identical
    assert np.abs(tok[0, 0] - tok[1, 0]).max() > 1e-4                  # occupied cell differs


@pytest.mark.skipif(importlib.util.find_spec("openpi") is None, reason="openpi not installed")
def test_defm_input_and_vit_shapes():
    import flax.nnx as nnx
    import jax.numpy as jnp
    from defm_jax import DEFM_MEAN, DEFM_STD, DefmViT, DefmWeight, defm_input
    from pi0_depth import DefmFusion

    u = np.zeros((1, 224, 224), np.float32)                           # Z = near (0.05 m) ...
    u[0, :, 112:] = 1.0                                                # ... and far (0.5 m) halves
    x = np.asarray(defm_input(jnp.asarray(np.repeat((u * 2 - 1)[..., None], 3, -1)), 0.05, 0.5))
    c = x * np.asarray(DEFM_STD) + np.asarray(DEFM_MEAN)               # undo the normalisation
    np.testing.assert_allclose(c[0, 0, 0], [np.log1p(0.05) / np.log1p(100), np.log1p(0.05) / np.log1p(9), 0], atol=1e-6)
    np.testing.assert_allclose(c[0, 0, -1], [np.log1p(0.5) / np.log1p(100), np.log1p(0.5) / np.log1p(9), 1], atol=1e-6)
    vit = DefmViT(nnx.Rngs(0), "defm_vit_s14")
    tok = np.asarray(vit(jnp.asarray(x)))
    assert tok.shape == (1, 256, 384) and np.isfinite(tok).all()
    assert not nnx.state(vit, nnx.Param)                               # frozen: nothing openpi would train
    assert len(nnx.state(vit, DefmWeight).flat_state()) == 6 + 12 * 14
    fus = DefmFusion(384, 64, nnx.Rngs(1))
    assert np.abs(np.asarray(fus(jnp.asarray(tok)))).max() == 0       # gate init 0 -> RGB policy unchanged


def test_state_history_stack_and_deltas():
    h = np.arange(5 * 10, dtype=np.float32).reshape(5, 10)          # entry pose first, current last
    s = pi05_rlbench.stack_state_history(h, 4)
    assert s.shape == (4, 10) and np.array_equal(s[:, 0], [10, 20, 30, 40])
    s = pi05_rlbench.stack_state_history(h, 4, stride=2)            # clamped to the entry pose
    assert np.array_equal(s[:, 0], [0, 0, 20, 40])
    assert np.array_equal(pi05_rlbench.stack_state_history(h[:1], 3)[:, 0], [0, 0, 0])
    d = pi05_rlbench.history_deltas(10, fps=30)
    assert len(d) == 10 and d[-1] == 0 and np.isclose(d[0], -9 / 30)


def test_state_history_prompt_fits():
    pytest.importorskip("openpi")
    from openpi.models import tokenizer
    cfg = pi05_rlbench.make_train_config(lora=True, depth_adapter=True, defm=True, state_history=10)
    n = cfg.model.max_token_len
    tok = tokenizer.PaligemmaTokenizer(max_len=4 * n)
    worst = np.where(np.arange(100) % 2, 0.999, 0.0)                # 3-digit bins everywhere
    _, mask = tok.tokenize("put the plate between the red pillars of the dish rack", worst)
    assert mask.sum() < n

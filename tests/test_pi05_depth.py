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

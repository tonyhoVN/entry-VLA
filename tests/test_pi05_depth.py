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

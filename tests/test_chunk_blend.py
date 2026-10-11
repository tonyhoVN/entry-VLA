import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "xvla"))
from chunk_blend import ChunkBlender, _exp, slerp  # noqa: E402


def line(x0, K, step=0.01, grip=0.0):
    return [{"pos": np.array([x0 + i * step, 0.0, 0.0]), "R": np.eye(3), "grip": grip} for i in range(K)]


def test_first_chunk_truncated_to_n():
    b = ChunkBlender(10)
    b.add(line(0, 30), 0)
    assert b.remaining() == 10 and b.query_every == 5


def test_async_blend_is_continuous():
    b = ChunkBlender(10)
    b.add(line(0.0, 30), 0)
    out = [b.pop() for _ in range(5)]                 # t = 5: query issued (obs at t1 = 5)
    out += [b.pop() for _ in range(2)]                # robot keeps moving while the model runs
    info = b.add(line(0.2, 30), 5, b.t)               # reply offset by 0.15 m, arrives at t = 7
    assert info["dropped_stale"] == 2 and info["overlap"] == 3 and info["plan_end"] == 14
    while (wp := b.pop()) is not None:
        out.append(wp)
    x = np.array([w["pos"][0] for w in out])
    assert len(out) == 15
    assert np.max(np.abs(np.diff(x))) < 0.07          # spread over the overlap (unblended jump: 0.16 m)
    assert x[-1] == pytest.approx(0.2 + 9 * 0.01)     # ends on the new chunk


def test_slerp_endpoints():
    Ra, Rb = np.eye(3), _exp(np.array([0, 0, 1.0]))
    assert np.allclose(slerp(Ra, Rb, 0), Ra) and np.allclose(slerp(Ra, Rb, 1), Rb)
    assert np.allclose(slerp(Ra, Rb, 0.5), _exp(np.array([0, 0, 0.5])))


def test_odd_n_rejected():
    with pytest.raises(ValueError):
        ChunkBlender(7)

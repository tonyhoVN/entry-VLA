import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "visualization"))
from pi05_image_text_attention import cross_attention_blocks, instruction_indices  # noqa: E402


def test_cross_attention_keeps_query_direction_and_probability_mass():
    # Deliberately asymmetric probabilities catch transposed query/key semantics.
    p = np.array([[.1, .2, .3, .4], [.4, .3, .2, .1],
                  [.2, .1, .4, .3], [.3, .1, .2, .4]], np.float32)
    forward, reverse = cross_attention_blocks(p[None, None, None], 2, [2])
    np.testing.assert_allclose(forward[:, 0], [.3, .2])
    np.testing.assert_allclose(reverse[:, 0], [.2, .1])
    assert forward.sum() != 1  # Selection must not renormalize away attention to other keys.


def test_heads_average_without_averaging_patch_or_instruction_axes():
    p = np.arange(2 * 4 * 4).reshape(1, 2, 4, 4)
    forward, reverse = cross_attention_blocks(p, 2, [2, 3])
    mean = p.mean(1)[0]
    np.testing.assert_allclose(forward, mean[:2, 2:])
    np.testing.assert_allclose(reverse, mean[2:, :2].T)
    with pytest.raises(ValueError):
        cross_attention_blocks(p, 2, [1])


class FakeTokenizer:
    chunks = {0: "", 1: "Task:", 2: " open", 3: " micro", 4: "wave", 5: ", State:", 6: " 17", 7: "; Action:"}

    def decode(self, ids):
        return "".join(self.chunks[i] for i in ids)

    def id_to_piece(self, token):
        return self.chunks[token].replace(" ", "▁")


def test_instruction_selection_excludes_controls_state_and_padding():
    indices, pieces, prompt = instruction_indices(
        np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 0]), [True] * 8 + [False] * 2,
        FakeTokenizer(), "open_microwave")
    assert indices == [2, 3, 4]
    assert pieces == ["▁open", "▁micro", "wave"]
    assert "State: 17" in prompt
    with pytest.raises(ValueError, match="not found intact"):
        instruction_indices(np.arange(8), [True] * 8, FakeTokenizer(), "close drawer")

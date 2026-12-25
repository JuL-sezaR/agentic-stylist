from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tools import edit as edit_mod
from tools.edit import EditRefused, local_edit, magicbrush_edit
from tools.ground import ground

PHOTO = np.random.default_rng(0).integers(0, 256, (40, 60, 3), np.uint8)


def inverted(image, instruction, seed):
    return 255 - image


def square_mask():
    mask = np.zeros(PHOTO.shape[:2], bool)
    mask[10:30, 20:40] = True
    return mask


def test_the_edit_stays_inside_the_mask_byte_for_byte():
    mask = square_mask()

    result = local_edit(PHOTO, "invert", mask, editor=inverted)

    assert np.array_equal(result[~mask], PHOTO[~mask])
    assert np.array_equal(result[18:22, 28:32], 255 - PHOTO[18:22, 28:32])
    assert result is not PHOTO and result.dtype == np.uint8


def test_an_editor_that_changes_size_is_resized_back():
    def bigger(image, instruction, seed):
        return np.zeros((image.shape[0] + 8, image.shape[1] + 8, 3), np.uint8)

    assert local_edit(PHOTO, "x", square_mask(), editor=bigger).shape == PHOTO.shape


def test_an_empty_or_misshaped_mask_and_an_empty_instruction_are_refused():
    for mask in (np.zeros(PHOTO.shape[:2], bool), np.ones((5, 5), bool)):
        with pytest.raises(ValueError):
            local_edit(PHOTO, "x", mask, editor=inverted)
    with pytest.raises(ValueError):
        local_edit(PHOTO, "  ", square_mask(), editor=inverted)


def test_ground_thresholds_the_scores_and_returns_nothing_for_a_weak_match():
    def scores(peak):
        def score(image, phrase):
            values = np.full((20, 20), 0.01, np.float32)
            values[5:10, 5:10] = peak
            return values

        return score

    found = ground(PHOTO, "a thing", scorer=scores(0.8))

    assert found.shape == PHOTO.shape[:2] and found.dtype == bool
    assert 0 < found.mean() < 0.3 and not found[-1, -1]
    assert not ground(PHOTO, "a thing", scorer=scores(0.05)).any()
    with pytest.raises(ValueError):
        ground(PHOTO, "", scorer=scores(0.8))


def test_magicbrush_edit_raises_edit_refused_when_safety_checker_flags(monkeypatch):
    def fake_pipe(*args, **kwargs):
        return SimpleNamespace(
            images=[Image.fromarray(PHOTO)],
            nsfw_content_detected=[True],
        )

    monkeypatch.setattr(edit_mod, "_pipeline", lambda: fake_pipe)

    with pytest.raises(EditRefused, match="safety checker"):
        magicbrush_edit(PHOTO, "make it blue", seed=0)

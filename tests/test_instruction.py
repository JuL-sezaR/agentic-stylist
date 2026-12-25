import numpy as np
import pytest

from eval.instruction import leakage, text_score

PHOTO = np.full((20, 30, 3), 100, np.uint8)
MASK = np.zeros((20, 30), bool)
MASK[5:15, 10:20] = True


def changed(where):
    image = PHOTO.copy()
    image[where] = 200
    return image


def test_leakage_counts_only_what_changed_outside_the_mask():
    assert leakage(PHOTO, changed(MASK), MASK) == 0
    assert leakage(PHOTO, changed(~MASK), MASK) > 30
    assert leakage(PHOTO, changed(~MASK), np.ones_like(MASK)) == 0


def test_text_score_looks_only_at_the_masked_crop():
    seen = []

    def embed_images(images):
        seen.append(images[0])
        return np.array([[1.0, 0.0]])

    score = text_score(
        changed(~MASK), MASK, "a thing", embed_images=embed_images,
        embed_texts=lambda texts: np.array([[0.6, 0.8]]),
    )

    assert score == pytest.approx(0.6)
    assert seen[0].shape == (10, 10, 3) and (seen[0] == 100).all()


def test_an_empty_mask_has_no_score():
    with pytest.raises(ValueError):
        text_score(PHOTO, np.zeros_like(MASK), "x", embed_images=None, embed_texts=None)

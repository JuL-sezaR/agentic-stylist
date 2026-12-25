import numpy as np
import pytest

from eval.instruction import l1, l2, leakage, similarity, text_score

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


def test_l1_and_l2_are_mean_errors_on_pixels_scaled_to_one():
    black = np.zeros((4, 4, 3), np.uint8)
    half = black.copy()
    half[:2] = 255

    assert l1(black, black) == l2(black, black) == 0
    assert l1(black, half) == l2(black, half) == 0.5


def test_l1_needs_two_images_of_one_size():
    with pytest.raises(ValueError, match="one size"):
        l1(PHOTO, PHOTO[:10])


def test_image_similarity_is_the_cosine_of_the_two_embeddings():
    score = similarity(PHOTO, changed(MASK), lambda images: np.array([[1.0, 0.0], [0.6, 0.8]]))

    assert score == pytest.approx(0.6)

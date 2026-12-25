import cv2
import numpy as np
import pytest

from eval.align import CHECK_EDGE, AlignmentError, align, residual_shift


def scene(seed: int = 0, size: tuple[int, int] = (700, 900)) -> np.ndarray:
    """A textured synthetic photo: random discs on grey."""
    rng = np.random.default_rng(seed)
    image = np.full((*size, 3), 128, np.uint8)
    for _ in range(600):
        centre = (int(rng.integers(size[1])), int(rng.integers(size[0])))
        colour = [int(c) for c in rng.integers(0, 256, 3)]
        cv2.circle(image, centre, int(rng.integers(4, 30)), colour, -1)
    return image


def retouch(image: np.ndarray) -> np.ndarray:
    """A strong tonal change, as an expert would make."""
    return (255 * (image / 255.0) ** 0.6).astype(np.uint8)


def test_align_returns_the_exact_crop_the_expert_shows():
    render = scene()
    expert = retouch(render[13 : 13 + 640, 27 : 27 + 820])

    aligned = align(render, expert)

    assert np.array_equal(aligned, render[13 : 13 + 640, 27 : 27 + 820])


def test_align_matches_a_hazy_low_contrast_render():
    clear = scene()
    hazy = (90 + clear * 0.06).astype(np.uint8)

    aligned = align(hazy, clear[13 : 13 + 640, 27 : 27 + 820])

    assert np.array_equal(aligned, hazy[13 : 13 + 640, 27 : 27 + 820])


def test_align_turns_the_render_the_way_the_expert_did():
    render = scene()
    expert = retouch(np.rot90(render[20:660, 30:850]))

    aligned = align(render, expert)

    assert aligned.shape == expert.shape
    difference = np.abs(aligned.astype(int) - np.rot90(render[20:660, 30:850]).astype(int))
    assert difference.mean() < 3


def test_align_keeps_the_render_resolution_when_the_expert_was_upscaled():
    render = scene()
    part = render[50:650, 60:860]
    expert = retouch(cv2.resize(part, None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC))

    aligned = align(render, expert)

    assert np.allclose(aligned.shape[:2], part.shape[:2], atol=2)
    resized = cv2.resize(aligned, part.shape[1::-1])
    assert np.abs(resized.astype(int) - part.astype(int)).mean() < 6


@pytest.mark.parametrize(
    "expert",
    [scene(seed=1, size=(600, 800)), np.full((600, 800, 3), 90, np.uint8)],
    ids=["another photo", "no texture"],
)
def test_align_refuses_a_pair_it_cannot_match(expert):
    with pytest.raises(AlignmentError):
        align(scene(), expert)


def test_align_refuses_an_expert_frame_larger_than_the_render():
    whole = scene()

    with pytest.raises(AlignmentError):
        align(whole[100:600, 100:800], retouch(whole))


@pytest.mark.parametrize(("left_over", "accepted"), [(0.9, True), (1.1, False)])
def test_align_keeps_a_pair_only_if_at_most_one_pixel_is_left(monkeypatch, left_over, accepted):
    monkeypatch.setattr("eval.align.residual_shift", lambda first, second: left_over)
    render = scene()
    expert = retouch(render[13 : 13 + 640, 27 : 27 + 820])

    assert CHECK_EDGE == 1024  # "one pixel" means one pixel at this size
    if accepted:
        assert align(render, expert).shape == expert.shape
    else:
        with pytest.raises(AlignmentError, match="px off"):
            align(render, expert)


def test_residual_shift_measures_a_known_offset():
    image = scene()

    assert residual_shift(image, image) < 0.05
    assert residual_shift(image[:, 6:], retouch(image[:, :-6])) == pytest.approx(6, abs=0.3)

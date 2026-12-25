import numpy as np
import pytest

from tools import segment as segmentation
from tools.color import hist_match
from tools.profile import build_style_profile, to_lab
from tools.region import region_match, with_regions
from tools.segment import CLASSES

SKY, FOLIAGE, OTHER = (CLASSES.index(name) for name in ("sky", "foliage", "other"))
pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")


def noisy(colour, seed=0):
    noise = np.random.default_rng(seed).integers(-12, 13, (64, 64, 3))
    return np.clip(np.array(colour) + noise, 0, 255).astype(np.uint8)


def halves(top, bottom):
    return np.concatenate([noisy(top, 1)[:32], noisy(bottom, 2)[:32]])


def split(top, bottom):
    """A fake segmenter: the upper half is one class, the lower half another."""

    def labels(image):
        height, width = image.shape[:2]
        rows = np.arange(height)[:, None] < height // 2
        return np.where(rows, top, bottom).repeat(width, axis=1).astype(np.uint8)

    return labels


def profile_of(refs, segmenter):
    profile = build_style_profile(refs, embed=lambda images: np.ones((len(images), 3)))
    return with_regions(profile, refs, segmenter=segmenter)


def lightness(image, rows):
    return float(to_lab(image)[rows, :, 0].mean())


def test_each_region_is_matched_to_the_same_region_of_the_references():
    photo = halves((100, 100, 100), (100, 100, 100))
    reference = halves((200, 200, 200), (40, 40, 40))
    profile = profile_of([reference], split(SKY, OTHER))

    result = region_match(photo, profile, segmenter=split(SKY, OTHER))

    assert lightness(result, slice(0, 24)) > 70 and lightness(result, slice(40, None)) < 25
    assert result.dtype == np.uint8 and photo.mean() < 110


def test_a_class_the_references_lack_falls_back_to_the_global_match():
    photo = halves((100, 100, 100), (60, 110, 60))
    reference = halves((200, 200, 200), (40, 40, 40))  # no foliage in it
    profile = profile_of([reference], split(SKY, OTHER))

    result = region_match(photo, profile, segmenter=split(SKY, FOLIAGE))
    everywhere = hist_match(photo, profile)

    assert np.abs(result[40:].astype(int) - everywhere[40:]).mean() < 3
    assert np.abs(result[:24].astype(int) - everywhere[:24]).mean() > 3


def test_alpha_zero_and_missing_reference_regions():
    photo = halves((100, 100, 100), (60, 110, 60))
    profile = profile_of([photo], split(SKY, OTHER))

    assert np.array_equal(region_match(photo, profile, 0, segmenter=split(SKY, OTHER)), photo)
    plain = build_style_profile([photo], embed=lambda images: np.ones((len(images), 3)))
    with pytest.raises(ValueError, match="with_regions"):
        region_match(photo, plain, segmenter=split(SKY, OTHER))
    assert segmentation.CLASSES == CLASSES

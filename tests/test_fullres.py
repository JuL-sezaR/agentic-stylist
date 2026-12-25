import numpy as np
from skimage.data import astronaut

from tools.color import param_edit
from tools.fullres import (
    apply_lut,
    downscale,
    fit_lut,
    high_frequency_kept,
    transfer,
    transfer_local,
)

FULL = astronaut()
SMALL = downscale(FULL, 128)


def test_downscale_keeps_small_images_and_caps_the_long_side():
    assert max(SMALL.shape) == 128 and SMALL.shape[2] == 3
    assert np.array_equal(downscale(SMALL, 128), SMALL)


def test_a_global_edit_fitted_on_the_small_image_is_repeated_on_the_full_one():
    def edit(image):
        return param_edit(image, exposure=0.5, saturation=0.3, temperature=0.3)

    result = transfer(FULL, SMALL, edit(SMALL))

    assert result.shape == FULL.shape and result.dtype == np.uint8
    assert np.abs(result.astype(int) - edit(FULL)).mean() < 3


def test_no_edit_stays_no_edit():
    lut = fit_lut(SMALL, SMALL)

    assert np.abs(apply_lut(FULL, lut).astype(int) - FULL).max() == 0


def test_a_local_edit_upsamples_only_the_changed_region():
    edited = SMALL.copy()
    edited[20:60, 30:70] = 255 - edited[20:60, 30:70]

    result = transfer_local(FULL, SMALL, edited)

    changed = (result != FULL).any(axis=2)
    assert changed[100:220, 140:260].all() and not changed[:60].any() and not changed[:, 300:].any()


def test_high_frequency_kept_is_one_for_the_same_picture_and_low_for_a_blurred_one():
    nothing = np.zeros(FULL.shape[:2], bool)
    blurred = downscale(FULL, 64).repeat(8, axis=0).repeat(8, axis=1)

    assert high_frequency_kept(FULL, FULL, nothing)["correlation"] > 0.999
    assert high_frequency_kept(FULL, blurred, nothing)["correlation"] < 0.8

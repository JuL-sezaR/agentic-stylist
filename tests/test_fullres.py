import cv2
import numpy as np
import pytest
from skimage.data import astronaut

from tools.color import param_edit
from tools.fullres import (
    apply_bilateral_grid,
    apply_lut,
    downscale,
    fit_bilateral_grid,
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


def test_bilateral_grid_reproduces_spatially_varying_edits_that_a_3d_lut_cannot():
    # Identical colour/texture in top and bottom halves, edited in opposite directions.
    rng = np.random.default_rng(0)
    half = np.clip(120 + rng.normal(0, 12, (256, 512, 3)), 40, 200).astype(np.uint8)
    full = np.vstack([half, half])
    small = downscale(full, 128)

    def region_shift(image: np.ndarray) -> np.ndarray:
        out = image.astype(np.int16)
        mid = image.shape[0] // 2
        out[:mid, :, 0] += 35  # warm top half
        out[:mid, :, 2] -= 30
        out[mid:, :, 0] -= 30  # cool bottom half
        out[mid:, :, 2] += 35
        return np.clip(out, 0, 255).astype(np.uint8)

    expected = region_shift(full)
    small_edited = region_shift(small)

    bgu = transfer(full, small, small_edited, method="bilateral")
    lut = transfer(full, small, small_edited, method="lut")

    # Exclude the narrow transition seam around the midline where spatial cells blend.
    interior = np.ones(full.shape[:2], bool)
    interior[224:288, :] = False
    bgu_err = np.abs(bgu[interior].astype(int) - expected[interior]).mean()
    lut_err = np.abs(lut[interior].astype(int) - expected[interior]).mean()

    assert bgu_err < 3.0
    assert lut_err > 15.0


def test_bilateral_grid_repeats_global_edit_and_keeps_high_frequency_detail():
    def edit(image):
        return param_edit(image, exposure=0.5, saturation=0.3, temperature=0.3)

    result = transfer(FULL, SMALL, edit(SMALL), method="bilateral")
    nothing = np.zeros(FULL.shape[:2], bool)

    assert result.shape == FULL.shape and result.dtype == np.uint8
    assert np.abs(result.astype(int) - edit(FULL)).mean() < 3.0
    assert high_frequency_kept(FULL, result, nothing)["correlation"] > 0.99


def test_bilateral_grid_no_edit_and_flat_image():
    grid = fit_bilateral_grid(SMALL, SMALL)
    assert np.abs(apply_bilateral_grid(FULL, grid).astype(int) - FULL).max() == 0

    flat = np.full((64, 64, 3), 120, np.uint8)
    shifted = np.full((64, 64, 3), 140, np.uint8)
    flat_grid = fit_bilateral_grid(flat, shifted)
    out = apply_bilateral_grid(flat, flat_grid)
    assert np.abs(out.astype(int) - 140).max() <= 1


def test_transfer_local_explicit_mask_and_smooth_boundary():
    ys_s = (np.arange(128) + 0.5) / 128
    xs_s = (np.arange(128) + 0.5) / 128
    small_mask = (xs_s[None, :] - 0.5) ** 2 + (ys_s[:, None] - 0.5) ** 2 <= 0.3**2
    ys_f = (np.arange(512) + 0.5) / 512
    xs_f = (np.arange(512) + 0.5) / 512
    true_full_mask = (xs_f[None, :] - 0.5) ** 2 + (ys_f[:, None] - 0.5) ** 2 <= 0.3**2

    edited_small = SMALL.copy()
    edited_small[small_mask] = 255 - edited_small[small_mask]

    result = transfer_local(FULL, SMALL, edited_small, mask=small_mask)
    linear_mask = cv2.resize(
        small_mask.astype(np.float32), (512, 512), interpolation=cv2.INTER_LINEAR
    ) >= 0.5
    nearest_mask = cv2.resize(
        small_mask.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST
    ).astype(bool)

    # Every pixel outside the upsampled mask stays byte-identical.
    assert np.array_equal(result[~linear_mask], FULL[~linear_mask])
    # Smooth linear mask tracks the true curved boundary strictly better than nearest-neighbour.
    assert np.logical_xor(linear_mask, true_full_mask).sum() < np.logical_xor(
        nearest_mask, true_full_mask
    ).sum()


def test_high_frequency_kept_handles_flat_and_all_edited_edge_cases():
    flat = np.full((64, 64, 3), 128, np.uint8)
    nothing = np.zeros((64, 64), bool)
    all_edited = np.ones((64, 64), bool)

    same_flat = high_frequency_kept(flat, flat, nothing)
    assert same_flat == {"correlation": 1.0, "energy_ratio": 1.0}

    wiped = high_frequency_kept(FULL[:64, :64], flat, nothing)
    assert wiped == {"correlation": 0.0, "energy_ratio": 0.0}

    with pytest.raises(ValueError, match="at least two unedited pixels"):
        high_frequency_kept(flat, flat, all_edited)

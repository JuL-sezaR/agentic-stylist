import numpy as np
import pytest
from skimage.data import astronaut, camera, coffee

from tools.color import hist_match, moment_match, ot_transfer, param_edit, tone_match
from tools.profile import build_style_profile, to_lab

KNOBS = ("exposure", "contrast", "temperature", "tint", "saturation", "shadows", "highlights")
pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")  # NaN to uint8 warns


def fake_embed(images):
    return np.ones((len(images), 3))


def profile_of(*images):
    return build_style_profile(list(images), embed=fake_embed)


@pytest.fixture(scope="module")
def look():
    return profile_of(coffee()[::4, ::4])


@pytest.fixture(scope="module")
def photo():
    return astronaut()[::4, ::4]


def flat(level):
    return np.full((16, 16, 3), level, np.uint8)


def mean_lab(image):
    return to_lab(image).reshape(-1, 3).mean(axis=0)


def tools(look):
    return [
        lambda image, alpha: hist_match(image, look, alpha),
        lambda image, alpha: moment_match(image, look, alpha),
        lambda image, alpha: ot_transfer(image, look, alpha),
        lambda image, alpha: param_edit(image, alpha, exposure=2, contrast=1, shadows=-1),
    ]


def test_alpha_zero_returns_an_unchanged_copy(photo, look):
    for tool in tools(look):
        result = tool(photo, 0)

        assert np.array_equal(result, photo) and result is not photo


@pytest.mark.parametrize("level", [0, 255])
def test_all_black_and_all_white_stay_valid_images(level, look):
    for tool in tools(look):
        result = tool(flat(level), 1)

        assert result.dtype == np.uint8 and result.shape == (16, 16, 3)


def test_input_is_not_changed(photo, look):
    before = photo.copy()

    for tool in tools(look):
        tool(photo, 1)

    assert np.array_equal(photo, before)


@pytest.mark.parametrize("match", [hist_match, moment_match, ot_transfer])
def test_matching_a_photo_to_itself_changes_almost_nothing(match, photo):
    result = match(photo, profile_of(photo), 1)

    assert np.abs(result.astype(int) - photo).mean() < 1.5


@pytest.mark.parametrize("match", [hist_match, moment_match, ot_transfer])
def test_matching_moves_the_colour_means_to_the_references(match, photo, look):
    result = match(photo, look, 1)

    assert np.abs(mean_lab(result) - look.mean).max() < 4
    half = match(photo, look, 0.5)
    assert np.abs(mean_lab(half) - look.mean).sum() > np.abs(mean_lab(result) - look.mean).sum()
    assert np.abs(mean_lab(half) - look.mean).sum() < np.abs(mean_lab(photo) - look.mean).sum()


def test_exposure_temperature_and_saturation_do_what_they_say():
    grey = flat(100)

    assert param_edit(grey, exposure=1).mean() > 130
    assert param_edit(grey, exposure=-1).mean() < 75
    warm = param_edit(grey, temperature=1)
    assert warm[0, 0, 0] > 100 > warm[0, 0, 2]
    magenta = param_edit(grey, tint=1)
    assert magenta[0, 0, 1] < 100
    colourless = param_edit(astronaut()[::8, ::8], saturation=-1)
    assert np.ptp(colourless.astype(int), axis=2).max() <= 1


def test_shadows_lift_the_dark_end_and_highlights_the_bright_end():
    ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (1, 1, 3))

    lifted = param_edit(ramp, shadows=1).astype(int)[0, :, 0] - ramp[0, :, 0]
    brighter = param_edit(ramp, highlights=1).astype(int)[0, :, 0] - ramp[0, :, 0]

    assert lifted[64] > brighter[64] and brighter[192] > lifted[192]
    assert lifted[0] == lifted[255] == 0


@pytest.mark.parametrize("sign", [-1, 1])
def test_extreme_tone_settings_never_reverse_the_tone_order(sign):
    ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (1, 1, 3))

    result = param_edit(ramp, contrast=sign, shadows=sign, highlights=sign)

    assert (np.diff(result[0, :, 0].astype(int)) >= 0).all()


@pytest.mark.parametrize("knob", KNOBS)
def test_a_knob_outside_its_range_is_refused(knob):
    with pytest.raises(ValueError):
        param_edit(flat(100), **{knob: 2.5})


@pytest.mark.parametrize("alpha", [-0.1, 1.1, float("nan")])
def test_alpha_outside_0_to_1_is_refused(alpha, look):
    for tool in tools(look):
        with pytest.raises(ValueError):
            tool(flat(100), alpha)


def test_ot_transfer_is_seeded(photo, look):
    assert np.array_equal(ot_transfer(photo, look), ot_transfer(photo, look))
    assert not np.array_equal(ot_transfer(photo, look), ot_transfer(photo, look, seed=1))


@pytest.mark.parametrize("match", [hist_match, moment_match, ot_transfer])
def test_flat_photos_all_move_to_the_same_reference_colour(match, look):
    results = [match(flat(level), look, 1).astype(int) for level in (0, 128, 180)]

    for result in results:
        assert (result == result[0, 0]).all()
        assert np.abs(result - results[0]).max() <= 1


@pytest.mark.parametrize("match", [hist_match, moment_match])
def test_a_grey_photo_gets_one_tint_not_coloured_noise(match, look):
    grey = np.repeat(camera()[::4, ::4, None], 3, axis=2)

    colour = to_lab(match(grey, look, 1))[..., 1:]
    inside_gamut = (to_lab(grey)[..., 0] > 20) & (to_lab(grey)[..., 0] < 70)

    assert colour[inside_gamut].std(axis=0).max() < 2


def lightness_percentiles(image):
    return np.percentile(to_lab(image)[..., 0], [5, 50, 95])


def test_tone_match_moves_lightness_and_leaves_colour(photo, look):
    result = tone_match(photo, look, 1)

    wanted = lightness_percentiles(coffee()[::4, ::4])
    before = np.abs(lightness_percentiles(photo) - wanted).sum()
    assert np.abs(lightness_percentiles(result) - wanted).sum() < 0.5 * before
    colour = np.abs(mean_lab(result)[1:] - mean_lab(photo)[1:])
    assert colour.max() < 3  # a and b are kept; only the gamut clip moves them


def test_tone_match_strength_and_edges(photo, look):
    half, full = (to_lab(tone_match(photo, look, a))[..., 0] for a in (0.5, 1))
    start = to_lab(photo)[..., 0]

    assert np.abs(half - start).mean() < np.abs(full - start).mean()
    assert np.array_equal(tone_match(photo, look, 0), photo)
    for level in (0, 128, 255):
        assert tone_match(flat(level), look, 1).dtype == np.uint8

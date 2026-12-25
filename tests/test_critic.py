import json

import numpy as np
import pytest
from skimage.data import astronaut, coffee

from eval import critic
from tools.color import hist_match, param_edit
from tools.profile import build_style_profile

PHOTO = astronaut()[::2, ::2]


def no_lpips(original, result):
    return 0.0  # the other limits must hold on their own


def judge(result, *refs, original=PHOTO):
    return critic.report(original, result, critic.reference_look(list(refs)), perceptual=no_lpips)


def test_no_edit_is_eligible_and_costs_nothing():
    report = judge(PHOTO, PHOTO)

    assert report["eligible"] and report["matched"]
    assert report["style_distance"] == 0 and report["edit_size"] == 0 and report["score"] == 0
    assert report["new_clipped_pct"] == 0 and report["tone_order"] == 1
    json.dumps(report)  # it goes into the trace as it is


def test_inside_the_reference_spread_counts_as_matched_and_going_closer_pays_nothing():
    refs = [param_edit(PHOTO, exposure=stops) for stops in (-0.6, -0.3, 0.3, 0.6, 0.9)]
    look = critic.reference_look(refs)

    near = critic.style_distance(critic.look_stats(PHOTO), look)
    exact = critic.style_distance(look.target, look)
    far = critic.style_distance(critic.look_stats(param_edit(PHOTO, exposure=-2)), look)

    assert near == exact == 0 < far


def test_a_bigger_edit_scores_lower_at_the_same_style_distance():
    look_from = [param_edit(PHOTO, exposure=stops) for stops in (-1.0, -0.5, 0.0, 0.5, 1.0)]

    small = judge(param_edit(PHOTO, exposure=0.1), *look_from)
    large = judge(param_edit(PHOTO, exposure=0.3), *look_from)

    assert small["style_distance"] == large["style_distance"] == 0
    assert small["score"] > large["score"]


def test_a_full_match_to_a_very_contrasty_reference_is_rejected():
    contrasty = np.zeros((64, 64, 3), np.uint8)
    contrasty[:, 32:] = 255
    look = build_style_profile([contrasty], embed=lambda images: np.ones((len(images), 3)))

    report = judge(hist_match(PHOTO, look, 1.0), contrasty)

    assert report["style_distance"] < judge(PHOTO, contrasty)["style_distance"]
    assert not report["passes"]["new_clipped_pct"] and not report["eligible"]


def test_a_painted_over_region_is_rejected_even_with_a_perfect_style_score():
    painted = PHOTO.copy()
    painted[: len(PHOTO) * 2 // 5] = (90, 140, 200)

    report = judge(painted, painted)

    assert report["style_distance"] == 0
    assert not report["passes"]["edge_ssim_input"] and not report["passes"]["tone_order"]
    assert not report["eligible"]


@pytest.mark.parametrize("level", [0, 255])
def test_flat_images_give_numbers_not_nan(level):
    flat = np.full(PHOTO.shape, level, np.uint8)

    report = judge(flat, flat, original=flat)

    assert report["eligible"] and np.isfinite(report["score"])
    assert judge(flat, flat)["tone_order"] == 0  # a photo flattened to one colour loses all order


def test_references_are_required():
    with pytest.raises(ValueError):
        critic.reference_look([])


def undersaturated():
    """A photo that lacks only colour, its references (the same scene, full colour) and their look."""
    reference = coffee()[::4, ::4]
    photo = param_edit(reference, saturation=-0.4)
    return photo, critic.reference_look([reference] * 3)


def scored(photo, result, look, start):
    return critic.report(photo, result, look, perceptual=lambda a, b: 0.0, start=start)["score"]


def test_a_small_saturation_increase_beats_the_start_of_an_undersaturated_photo():
    photo, look = undersaturated()
    for saturation in (0.1, 0.3):
        better = param_edit(photo, saturation=saturation)

        assert scored(photo, better, look, start=photo) > scored(photo, photo, look, start=photo)


def test_the_cost_is_measured_from_the_start_and_what_no_statistic_sees_still_costs():
    photo, look = undersaturated()
    reference = coffee()[::4, ::4]
    mirrored = reference[:, ::-1]  # same statistics, different pixels
    matched = critic.reference_look([reference] * 3)

    assert scored(reference, reference, matched, start=reference) == 0
    assert scored(reference, mirrored, matched, start=reference) < 0
    start = param_edit(photo, saturation=0.2)
    report = critic.report(photo, start, look, perceptual=lambda a, b: 0.0, start=start)
    assert report["score"] == -report["style_distance"] and report["edit_size"] > 0

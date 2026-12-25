import numpy as np
from skimage.data import astronaut

from agent import grid
from tools.profile import build_style_profile
from tools.registry import apply_call

PHOTO = astronaut()[::4, ::4]


def look_of(image):
    return build_style_profile([image], embed=lambda images: np.ones((len(images), 3)))


def test_the_grid_starts_with_no_edit_and_covers_every_tool():
    assert grid.GRID[0] is None
    assert {call["tool"] for call in grid.GRID[1:]} == {
        "hist_match",
        "moment_match",
        "ot_transfer",
        "param_edit",
    }
    for call in grid.GRID[1:]:
        apply_call(PHOTO, call, look_of(PHOTO))  # every call is valid


def test_a_photo_that_already_matches_is_returned_unchanged():
    result, trace = grid.best_of_grid(PHOTO, [PHOTO], look_of(PHOTO), perceptual=lambda a, b: 0.0)

    assert np.array_equal(result, PHOTO) and trace["call"] is None and trace["model_calls"] == 0


def test_the_best_eligible_call_is_returned():
    wanted = apply_call(PHOTO, grid.GRID[-1], look_of(PHOTO))
    brighter = apply_call(PHOTO, {**grid.GRID[-1], "highlights": 0, "exposure": 0.5}, look_of(PHOTO))

    result, trace = grid.best_of_grid(
        PHOTO, [brighter], look_of(brighter), perceptual=lambda a, b: 0.0
    )

    assert trace["call"] and trace["report"]["eligible"] and trace["report"]["score"] < 0
    assert not np.array_equal(result, PHOTO) and not np.array_equal(result, wanted)

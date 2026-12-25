import numpy as np
import pytest
from skimage.data import astronaut, coffee

from eval import diagnostics
from tools.profile import build_style_profile


def embed(images):  # mean colour, a stand-in for CLIP
    return np.array([image.reshape(-1, 3).mean(axis=0) for image in images])


@pytest.fixture(scope="module")
def photo():
    return astronaut()[::4, ::4]


@pytest.fixture(scope="module")
def own(photo):
    return build_style_profile([photo], embed=embed)


def flat(level):
    return np.full((64, 64, 3), level, np.uint8)


def test_style_distance_is_small_to_itself_and_large_to_another_look(photo, own):
    other = build_style_profile([coffee()[::4, ::4]], embed=embed)

    near, far = diagnostics.style_swd(photo, own), diagnostics.style_swd(photo, other)

    assert near < 1 < 5 < far
    assert diagnostics.style_swd(photo, other) == far  # fixed seed


def test_style_distance_between_two_flat_lightness_levels():
    black = build_style_profile([flat(0)], embed=lambda images: np.ones((1, 3)))

    # a difference of 100 in L projected on random unit directions averages 100 * 1/2
    assert diagnostics.style_swd(flat(255), black) == pytest.approx(50, abs=8)


def test_clip_cosine_to_the_reference_centroid(photo, own):
    assert diagnostics.clip_cosine(photo, own, embed=embed) == pytest.approx(1)
    assert diagnostics.clip_cosine(coffee(), own, embed=embed) < 0.999


def test_edge_ssim_keeps_tone_changes_and_punishes_lost_detail(photo):
    brighter = np.clip(photo.astype(int) + 10, 0, 255).astype(np.uint8)
    painted = photo.copy()
    painted[:64] = 128

    assert diagnostics.edge_ssim(photo, photo) == pytest.approx(1)
    assert diagnostics.edge_ssim(photo, brighter) > 0.9
    assert diagnostics.edge_ssim(photo, painted) < 0.6


def test_only_new_clipping_is_counted():
    before, after = flat(100), flat(100)
    before[:16] = 255  # already clipped in the input: a quarter
    after[:16] = 255
    after[16:32, :, 0] = 0  # another quarter, one channel is enough

    assert diagnostics.new_clipped_pct(before, after) == pytest.approx(25)
    assert diagnostics.new_clipped_pct(after, before) == 0


def test_diagnose_reports_every_number(photo, own, monkeypatch):
    monkeypatch.setattr(diagnostics.metrics, "lpips", lambda a, b: 0.25)

    report = diagnostics.diagnose(photo, photo, own, embed=embed)

    assert report == {
        "swd": pytest.approx(0, abs=1),
        "clip_cosine": pytest.approx(1),
        "lpips_input": 0.25,
        "edge_ssim_input": pytest.approx(1),
        "new_clipped_pct": 0,
    }

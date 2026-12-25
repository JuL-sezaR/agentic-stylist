import numpy as np
import pytest

from tools.profile import build_style_profile, colour_stats, load_profile, save_profile


def fake_embed(images):
    return np.stack([[image.mean(), 255.0, 0.0] for image in images])


def flat(level):
    return np.full((16, 16, 3), level, np.uint8)


def test_profile_pools_the_references_with_equal_weight():
    big = np.zeros((64, 64, 3), np.uint8)  # 16 times the pixels of the white one, same weight

    profile = build_style_profile([big, flat(255)], embed=fake_embed)

    assert profile.hist.sum(axis=1) == pytest.approx([1, 1, 1])
    assert profile.mean == pytest.approx([50, 0, 0], abs=0.1)
    assert profile.std == pytest.approx([50, 0, 0], abs=0.1)
    assert len(profile.sample) == 2 * 4096
    assert np.linalg.norm(profile.embedding) == pytest.approx(1)


def test_profile_survives_save_and_load(tmp_path):
    profile = build_style_profile([flat(40), flat(200)], embed=fake_embed, seed=3)

    save_profile(profile, tmp_path / "p.npz")
    loaded = load_profile(tmp_path / "p.npz")

    assert loaded.seed == 3
    for name in ("hist", "mean", "std", "sample", "embedding"):
        assert np.array_equal(getattr(loaded, name), getattr(profile, name))


def test_the_same_seed_gives_the_same_sample():
    image = np.random.default_rng(0).integers(0, 256, (80, 80, 3), np.uint8)

    first, second = (build_style_profile([image], embed=fake_embed) for _ in range(2))

    assert np.array_equal(first.sample, second.sample)


@pytest.mark.parametrize("refs", [[], [np.zeros((4, 4), np.uint8)], [np.zeros((4, 4, 3))]])
def test_bad_references_are_refused(refs):
    with pytest.raises(ValueError):
        build_style_profile(refs, embed=fake_embed)


def test_colour_stats_of_white():
    stats = colour_stats(flat(255))

    assert stats["lightness_mean"] == pytest.approx(100, abs=0.1)
    assert stats["chroma_mean"] == pytest.approx(0, abs=0.1)

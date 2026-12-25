from pathlib import Path

import numpy as np
import pytest
import torch
from skimage.data import astronaut  # ships inside scikit-image, no download
from torchvision.models import AlexNet_Weights

from eval import metrics

ALEXNET = Path(torch.hub.get_dir()) / "checkpoints" / Path(AlexNet_Weights.IMAGENET1K_V1.url).name
FULL_REFERENCE = (metrics.psnr, metrics.ssim, metrics.delta_e00)


def photo() -> np.ndarray:
    """Smooth colour ramps with a little noise, 64x64."""
    rng = np.random.default_rng(0)
    ramp = np.linspace(40, 200, 64)
    channels = [np.add.outer(ramp, ramp) / 2, np.tile(ramp, (64, 1)), np.tile(ramp[::-1], (64, 1))]
    return (
        (np.stack(channels, axis=2) + rng.normal(0, 3, (64, 64, 3))).clip(0, 255).astype(np.uint8)
    )


def brighter(image: np.ndarray, levels: int) -> np.ndarray:
    return np.clip(image.astype(int) + levels, 0, 255).astype(np.uint8)


def flat(level: int) -> np.ndarray:
    return np.full((32, 32, 3), level, np.uint8)


@pytest.fixture
def lpips_on_cpu(monkeypatch):
    if not ALEXNET.is_file():  # unit tests do not download; any first real use does
        pytest.skip(f"AlexNet weights not cached: {ALEXNET}")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    metrics._lpips_model.cache_clear()
    yield metrics.lpips
    metrics._lpips_model.cache_clear()


def test_ssim_and_delta_e00_values_on_a_colour_photo():
    image = astronaut()

    assert metrics.ssim(image, brighter(image, 20)) == pytest.approx(0.8341, abs=1e-4)
    assert metrics.delta_e00(image, brighter(image, 20)) == pytest.approx(5.483, abs=1e-3)


def test_lpips_value_on_a_colour_photo(lpips_on_cpu):
    image = astronaut()

    assert lpips_on_cpu(image, brighter(image, 20)) == pytest.approx(0.01177, abs=5e-5)


def test_identical_images():
    image = photo()

    assert metrics.psnr(image, image) == float("inf")
    assert metrics.ssim(image, image) == pytest.approx(1)
    assert metrics.delta_e00(image, image) == 0


def test_psnr_known_value():
    # every value off by 10: 10 * log10(255^2 / 10^2)
    assert metrics.psnr(flat(100), flat(110)) == pytest.approx(28.1308, abs=1e-4)


def test_delta_e00_known_value():
    # black to white is 100 lightness units, and at mean L* = 50 the CIEDE2000 weight S_L is 1
    assert metrics.delta_e00(flat(0), flat(255)) == pytest.approx(100, abs=0.01)


def test_a_larger_change_scores_worse():
    image = photo()
    small, large = brighter(image, 5), brighter(image, 40)

    assert metrics.psnr(image, small) > metrics.psnr(image, large)
    assert metrics.ssim(image, small) > metrics.ssim(image, large)
    assert metrics.delta_e00(image, small) < metrics.delta_e00(image, large)


def test_lpips(lpips_on_cpu):
    image = photo()

    assert lpips_on_cpu(image, image) == pytest.approx(0, abs=1e-6)
    assert 0 < lpips_on_cpu(image, brighter(image, 5)) < lpips_on_cpu(image, brighter(image, 80))


@pytest.mark.parametrize(
    "other",
    [photo()[:32], photo().astype(np.float32), photo()[..., 0]],
    ids=["shape", "dtype", "grey"],
)
@pytest.mark.parametrize("metric", [*FULL_REFERENCE, metrics.lpips], ids=lambda f: f.__name__)
def test_mismatched_inputs_raise(metric, other):
    with pytest.raises(ValueError):
        metric(photo(), other)

"""The global colour tools. Each takes a uint8 sRGB image and a strength alpha in [0, 1], and
returns a new image; alpha 0 returns the input unchanged."""

import cv2
import numpy as np

from tools.profile import BINS, LAB_RANGES, StyleProfile, check_image, to_lab
from tools.schemas import HistMatch, MomentMatch, ParamEdit

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _from_lab(lab: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2RGB)
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def hist_match(image: np.ndarray, profile: StyleProfile, alpha: float = 1.0) -> np.ndarray:
    """Match each Lab channel's histogram to the pooled references'."""
    HistMatch(tool="hist_match", alpha=alpha)
    check_image(image)
    if alpha == 0:
        return image.copy()
    source = to_lab(image)
    matched = np.empty_like(source)
    for channel, (low, high) in enumerate(LAB_RANGES):
        _, index, counts = np.unique(source[..., channel], return_inverse=True, return_counts=True)
        quantiles = (np.cumsum(counts) - counts / 2) / counts.sum()  # mid-rank of equal values
        cdf = np.concatenate([[0], np.cumsum(profile.hist[channel])])
        values = np.interp(quantiles, cdf, np.linspace(low, high, BINS + 1))
        matched[..., channel] = values[index].reshape(source.shape[:2])
    return _from_lab(source + alpha * (matched - source))


def moment_match(image: np.ndarray, profile: StyleProfile, alpha: float = 1.0) -> np.ndarray:
    """Give each Lab channel the references' mean and standard deviation (Reinhard et al. 2001)."""
    MomentMatch(tool="moment_match", alpha=alpha)
    check_image(image)
    if alpha == 0:
        return image.copy()
    source = to_lab(image)
    mean, std = source.mean(axis=(0, 1)), source.std(axis=(0, 1))
    scale = profile.std / np.maximum(std, 1e-6)  # a flat channel only moves to the new mean
    matched = (source - mean) * scale + profile.mean
    return _from_lab(source + alpha * (matched - source))


def _linear(encoded: np.ndarray) -> np.ndarray:
    return np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)


def _encoded(linear: np.ndarray) -> np.ndarray:
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def param_edit(
    image: np.ndarray,
    alpha: float = 1.0,
    *,
    exposure: float = 0,
    contrast: float = 0,
    temperature: float = 0,
    tint: float = 0,
    saturation: float = 0,
    shadows: float = 0,
    highlights: float = 0,
) -> np.ndarray:
    """Exposure and white balance in linear light, then contrast, tone curve and saturation.

    Ranges and meanings are in tools.schemas.ParamEdit.
    """
    ParamEdit(
        tool="param_edit",
        alpha=alpha,
        exposure=exposure,
        contrast=contrast,
        temperature=temperature,
        tint=tint,
        saturation=saturation,
        shadows=shadows,
        highlights=highlights,
    )
    check_image(image)
    if alpha == 0:
        return image.copy()
    gains = np.array([1 + 0.2 * temperature, 1 - 0.2 * tint, 1 - 0.2 * temperature], np.float32)
    x = _linear(image.astype(np.float32) / 255) * gains * np.float32(2**exposure)
    x = _encoded(np.clip(x, 0, 1))
    x = np.clip((x - 0.5) * (1 + contrast / 2) + 0.5, 0, 1)
    x = x + shadows * x * (1 - x) ** 2 + highlights * x**2 * (1 - x)  # monotonic for all settings
    grey = (x @ LUMA)[..., None]
    x = np.clip(grey + (x - grey) * (1 + saturation), 0, 1)
    return np.rint(image + alpha * (255 * x - image)).astype(np.uint8)

"""The global colour tools. Each takes a uint8 sRGB image and a strength alpha in [0, 1], and
returns a new image; alpha 0 returns the input unchanged."""

import cv2
import numpy as np

from tools.profile import BINS, LAB_RANGES, StyleProfile, check_image, to_lab
from tools.schemas import HistMatch, MomentMatch, OtTransfer, ParamEdit, ToneMatch

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
OT_ROUNDS = 10
QUANTILES = np.linspace(0, 1, 256)
FLAT = 0.1  # a channel with less spread than this is one value plus rounding noise
TONE_POINTS = (0.05, 0.25, 0.5, 0.75, 0.95)  # lightness percentiles that tone_match moves


def _from_lab(lab: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2RGB)
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def rank_map(channel: np.ndarray, hist: np.ndarray, limits: tuple) -> tuple:
    """(distinct values, their index in `channel`, where each goes so the histogram becomes `hist`)."""
    values, index, counts = np.unique(channel, return_inverse=True, return_counts=True)
    quantiles = (np.cumsum(counts) - counts / 2) / counts.sum()  # mid-rank of equal values
    cdf = np.concatenate([[0], np.cumsum(hist)])
    mapped = np.interp(quantiles, cdf, np.linspace(*limits, BINS + 1))
    if channel.std() < FLAT:  # ranking its noise would paint blotches
        mapped = np.full_like(mapped, hist @ np.linspace(*limits, 2 * BINS + 1)[1::2])
    return values, index, mapped


def hist_match(image: np.ndarray, profile: StyleProfile, alpha: float = 1.0) -> np.ndarray:
    """Match each Lab channel's histogram to the pooled references'."""
    HistMatch(tool="hist_match", alpha=alpha)
    check_image(image)
    if alpha == 0:
        return image.copy()
    source = to_lab(image)
    matched = np.empty_like(source)
    flat = source.std(axis=(0, 1)) < FLAT
    for channel, limits in enumerate(LAB_RANGES):
        if flat[channel]:  # the exact reference mean, not the mean of its binned histogram
            matched[..., channel] = profile.mean[channel]
            continue
        _, index, mapped = rank_map(source[..., channel], profile.hist[channel], limits)
        matched[..., channel] = mapped[index].reshape(source.shape[:2])
    return _from_lab(source + alpha * (matched - source))


def moment_match(image: np.ndarray, profile: StyleProfile, alpha: float = 1.0) -> np.ndarray:
    """Give each Lab channel the references' mean and standard deviation (Reinhard et al. 2001)."""
    MomentMatch(tool="moment_match", alpha=alpha)
    check_image(image)
    if alpha == 0:
        return image.copy()
    source = to_lab(image)
    mean, std = source.mean(axis=(0, 1)), source.std(axis=(0, 1))
    scale = np.where(std < FLAT, 0, profile.std / np.maximum(std, FLAT))  # flat: the new mean only
    matched = (source - mean) * scale + profile.mean
    return _from_lab(source + alpha * (matched - source))


def ot_transfer(
    image: np.ndarray, profile: StyleProfile, alpha: float = 1.0, *, seed: int = 0
) -> np.ndarray:
    """Move the photo's pixel distribution onto the references' by matching 1-D distributions
    along random directions, three orthogonal ones per round (Pitie et al. 2007)."""
    OtTransfer(tool="ot_transfer", alpha=alpha)
    check_image(image)
    if alpha == 0:
        return image.copy()
    source = to_lab(image)
    flat = source.std(axis=(0, 1)) < FLAT
    moved = np.where(flat, source.mean(axis=(0, 1)), source).astype(np.float32).reshape(-1, 3)
    if flat.all():  # one colour has no distribution to transport
        moved[:] = profile.mean
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(moved), len(profile.sample))
    for _ in range(0 if flat.all() else OT_ROUNDS):
        axes = np.linalg.qr(rng.normal(size=(3, 3)))[0].astype(np.float32)
        along, target = moved @ axes, profile.sample @ axes
        for d in range(3):
            have = np.quantile(along[picks, d], QUANTILES)
            values, inverse = np.unique(have, return_inverse=True)  # a flat photo repeats values
            ranks = np.bincount(inverse, QUANTILES) / np.bincount(inverse)
            wanted = np.quantile(target[:, d], QUANTILES)
            along[:, d] = np.interp(np.interp(along[:, d], values, ranks), QUANTILES, wanted)
        moved = along @ axes.T
    return _from_lab(source + alpha * (moved.reshape(source.shape) - source))


def tone_match(image: np.ndarray, profile: StyleProfile, alpha: float = 1.0) -> np.ndarray:
    """Move the photo's lightness percentiles to the pooled references'; a and b are kept."""
    ToneMatch(tool="tone_match", alpha=alpha)
    check_image(image)
    if alpha == 0:
        return image.copy()
    source = to_lab(image)
    lightness = source[..., 0]
    low, high = LAB_RANGES[0]
    cdf = np.concatenate([[0], np.cumsum(profile.hist[0])])
    wanted = np.interp(TONE_POINTS, cdf, np.linspace(low, high, BINS + 1))
    have = np.quantile(lightness, TONE_POINTS)
    # a monotone curve through (have, wanted), black and white fixed; equal points are merged
    knots, inverse = np.unique(np.concatenate([[low], have, [high]]), return_inverse=True)
    values = np.bincount(inverse, np.concatenate([[low], wanted, [high]])) / np.bincount(inverse)
    matched = source.copy()
    matched[..., 0] = lightness + alpha * (np.interp(lightness, knots, values) - lightness)
    return _from_lab(matched)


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

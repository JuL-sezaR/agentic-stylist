"""region_match: each semantic class of the photo takes the histograms of the same class in the
references; a class that is missing or tiny on either side takes the global match instead."""

import dataclasses
from collections.abc import Callable, Sequence

import cv2
import numpy as np

from tools import segment as segmentation
from tools.color import _from_lab, rank_map
from tools.profile import BINS, LAB_RANGES, StyleProfile, check_image, to_lab
from tools.schemas import RegionMatch

MIN_SHARE = 0.02  # a smaller class has no histogram worth matching
FEATHER = 0.01  # radius of the edge filter, as a fraction of the long side
EDGE = 1e-3  # lightness variance (of 0 to 1) above which the mask follows the image's edge


def with_regions(
    profile: StyleProfile, refs: Sequence[np.ndarray], *, segmenter: Callable | None = None
) -> StyleProfile:
    """A copy of `profile` carrying one pooled Lab histogram per class; zeros for a tiny class."""
    segmenter = segmenter or segmentation.segment
    labs = [to_lab(ref).reshape(-1, 3) for ref in refs]
    labels = [segmenter(ref).ravel() for ref in refs]
    hists = np.zeros((len(segmentation.CLASSES), 3, BINS))
    for number in range(len(segmentation.CLASSES)):
        # every reference has the same weight: share of its pixels in this class
        shares = [float((label == number).mean()) for label in labels]
        if np.mean(shares) < MIN_SHARE:
            continue
        for channel, limits in enumerate(LAB_RANGES):
            pooled = sum(
                np.histogram(lab[label == number, channel], BINS, limits)[0] / len(lab)
                for lab, label in zip(labs, labels, strict=True)
            )
            hists[number, channel] = pooled / pooled.sum()
    return dataclasses.replace(profile, regions=hists)


def _matched_to(source: np.ndarray, pixels: np.ndarray, hist: np.ndarray) -> np.ndarray:
    """All of `source` through the curves that move `pixels` (N x 3 of it) onto `hist`."""
    out = np.empty_like(source)
    for channel, limits in enumerate(LAB_RANGES):
        values, _, mapped = rank_map(pixels[:, channel], hist[channel], limits)
        out[..., channel] = np.interp(source[..., channel], values, mapped)
    return out


def feathered(mask: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """The mask with soft borders that stay on the guide's edges (He et al. 2010, guided filter)."""
    side = 2 * max(1, round(FEATHER * max(guide.shape))) + 1

    def mean(values):
        return cv2.boxFilter(values, -1, (side, side))

    soft = mask.astype(np.float32)
    guide_mean, soft_mean = mean(guide), mean(soft)
    slope = (mean(guide * soft) - guide_mean * soft_mean) / (
        mean(guide * guide) - guide_mean**2 + EDGE
    )
    offset = soft_mean - slope * guide_mean
    return np.clip(mean(slope) * guide + mean(offset), 0, 1)


def region_match(
    image: np.ndarray,
    profile: StyleProfile,
    alpha: float = 1.0,
    *,
    segmenter: Callable | None = None,
) -> np.ndarray:
    """Match each class to the same class in the references, blended with feathered masks."""
    RegionMatch(tool="region_match", alpha=alpha)
    check_image(image)
    if alpha == 0:
        return image.copy()
    if profile.regions is None:
        raise ValueError("region_match needs a profile made by tools.region.with_regions")
    labels = (segmenter or segmentation.segment)(image)
    source = to_lab(image)
    everywhere = _matched_to(source, source.reshape(-1, 3), profile.hist)
    guide = source[..., 0] / 100
    total, weights = np.zeros_like(source), np.zeros(source.shape[:2], np.float32)
    for number in np.unique(labels):
        mask = labels == number
        hist = profile.regions[number]
        usable = mask.mean() >= MIN_SHARE and hist.sum() > 0
        matched = _matched_to(source, source[mask], hist) if usable else everywhere
        weight = feathered(mask, guide)
        total += weight[..., None] * matched
        weights += weight
    # a pixel the filter left with no class keeps the global match
    covered = weights[..., None] > 1e-3
    blended = np.where(covered, total / np.maximum(weights, 1e-3)[..., None], everywhere)
    return _from_lab(source + alpha * (blended - source))

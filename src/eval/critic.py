"""The numeric critic: may a result be returned, and how good is it?

The references are other scenes, so only statistics that depend little on content are compared,
anything inside the references' own leave-one-out spread counts as matched, and every change costs.
Without a `start` the cost is per Lab unit of change from the input (week 3; it never repays a colour
correction). With one, it is what the edit moved the same statistics by, measured from the start: a
correction that moves one statistic repays its cost, but an edit that moves several pays for all of
them and can lose although the style gap fell. Hard limits decide eligibility
(docs/thresholds.md); the score only ranks results that passed them.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from eval import metrics
from eval.diagnostics import edge_ssim, new_clipped_pct
from tools.profile import check_image, to_lab

# name -> (difference in Lab units that counts as 1, weight)
STYLE = {
    "dark": (10.0, 1.0),  # 5th percentile of lightness
    "median": (12.0, 1.0),
    "bright": (10.0, 1.0),  # 95th percentile
    "contrast": (6.0, 1.0),  # standard deviation of lightness
    "chroma": (8.0, 1.0),
    "warmth": (8.0, 0.5),  # mean b: mostly what is in the picture, so a light weight
}
AT_MOST = {"lpips_input": 0.234, "new_clipped_pct": 24.8}
AT_LEAST = {"edge_ssim_input": 0.773, "tone_order": 0.98}
TOLERANCE_SCALE = 1.0  # of the references' own spread
EDIT_WEIGHT = 0.5
EDIT_SCALE = 10.0  # mean Lab change that counts as 1
RESIDUE_WEIGHT = 0.02  # with a start: change that no statistic sees still costs a little
MATCHED = 0.05  # style distance at which nothing is left to gain
SAMPLE = 4096


@dataclass(frozen=True)
class Look:
    target: dict[str, float]  # median over the references
    tolerance: dict[str, float]  # how far one reference typically is from the others


def look_stats(image: np.ndarray) -> dict[str, float]:
    lab = to_lab(image).reshape(-1, 3)
    lightness = lab[:, 0]
    dark, median, bright = np.percentile(lightness, [5, 50, 95])
    values = {
        "dark": dark,
        "median": median,
        "bright": bright,
        "contrast": lightness.std(),
        "chroma": np.hypot(lab[:, 1], lab[:, 2]).mean(),
        "warmth": lab[:, 2].mean(),
    }
    return {name: float(value) for name, value in values.items()}


def reference_look(refs: Sequence[np.ndarray]) -> Look:
    if not refs:
        raise ValueError("the critic needs at least one reference image")
    table = np.array([[look_stats(ref)[name] for name in STYLE] for ref in refs])
    spread = np.zeros(len(STYLE))
    if len(refs) > 1:
        left_out = [
            np.abs(row - np.median(np.delete(table, number, axis=0), axis=0))
            for number, row in enumerate(table)
        ]
        spread = np.median(left_out, axis=0)
    target = np.median(table, axis=0)
    return Look(
        dict(zip(STYLE, target.tolist(), strict=True)),
        dict(zip(STYLE, spread.tolist(), strict=True)),
    )


def style_distance(stats: dict, look: Look, tolerance_scale: float = TOLERANCE_SCALE) -> float:
    """Weighted mean distance outside the reference spread; 0 means matched."""
    total = 0.0
    for name, (scale, weight) in STYLE.items():
        gap = abs(stats[name] - look.target[name]) - tolerance_scale * look.tolerance[name]
        total += weight * max(gap, 0.0) / scale
    return total / sum(weight for _, weight in STYLE.values())


def tone_order(original: np.ndarray, result: np.ndarray) -> float:
    """Spearman rank correlation of lightness; global tone edits keep it close to 1."""
    before, after = (to_lab(image)[..., 0].ravel() for image in (original, result))
    picks = np.random.default_rng(0).integers(0, before.size, SAMPLE)
    before, after = before[picks], after[picks]
    if np.ptp(before) == 0:  # a flat photo has no order to lose
        return 1.0
    if np.ptp(after) == 0:
        return 0.0
    return float(spearmanr(before, after).statistic)


def edit_size(original: np.ndarray, result: np.ndarray) -> float:
    """Mean per-pixel Lab distance from the input."""
    return float(np.linalg.norm(to_lab(result) - to_lab(original), axis=2).mean())


def measure(
    original: np.ndarray, result: np.ndarray, *, perceptual: Callable = metrics.lpips
) -> dict[str, float]:
    """What the result did to the photo; needs no references."""
    check_image(original)
    check_image(result)
    if original.shape != result.shape:
        raise ValueError(f"image shapes differ: {original.shape} and {result.shape}")
    return {
        "lpips_input": float(perceptual(original, result)),
        "edge_ssim_input": edge_ssim(original, result),
        "tone_order": tone_order(original, result),
        "new_clipped_pct": new_clipped_pct(original, result),
        "edit_size": edit_size(original, result),
    }


def limits_passed(numbers: dict) -> dict[str, bool]:
    passes = {name: bool(numbers[name] <= limit) for name, limit in AT_MOST.items()}
    return passes | {name: bool(numbers[name] >= limit) for name, limit in AT_LEAST.items()}


def combined(distance: float, size: float, edit_weight: float = EDIT_WEIGHT) -> float:
    """The one score: used for best-so-far, stopping and the returned result. Higher is better."""
    return -distance - edit_weight * size / EDIT_SCALE


def movement(stats: dict, start: dict) -> float:
    """How far an edit moved the statistics, in the units of style_distance."""
    total = sum(w * abs(stats[name] - start[name]) / scale for name, (scale, w) in STYLE.items())
    return total / sum(weight for _, weight in STYLE.values())


def report(
    original: np.ndarray,
    result: np.ndarray,
    look: Look,
    *,
    perceptual: Callable = metrics.lpips,
    start: np.ndarray | None = None,
) -> dict:
    """JSON-ready report on one (original, result, references) triple. Hard limits compare the
    result with the original; with a `start` the edit cost is measured from there."""
    numbers = measure(original, result, perceptual=perceptual)
    stats = look_stats(result)
    distance = style_distance(stats, look)
    passes = limits_passed(numbers)
    if start is None:
        score = combined(distance, numbers["edit_size"])
    else:
        unseen = RESIDUE_WEIGHT * edit_size(start, result) / EDIT_SCALE
        score = -distance - EDIT_WEIGHT * movement(stats, look_stats(start)) - unseen
    return {
        "style_score": 1 / (1 + distance),
        "style_distance": distance,
        "matched": distance <= MATCHED,
        "content_score": float(np.clip(1 - numbers["lpips_input"], 0, 1)),
        **numbers,
        "stats": stats,
        "passes": passes,
        "eligible": all(passes.values()),
        "score": score,
    }

"""The statistics every results table carries: a 95% bootstrap interval of each mean, and against
the baseline the paired difference, its interval, a paired Wilcoxon test and the per-image win rate.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RESAMPLES = 10_000
METRICS = ("psnr", "ssim", "delta_e00", "lpips")
LOWER_IS_BETTER = (
    *("delta_e00", "lpips", "l1", "l2", "leakage"),
    *("style_distance", "seconds", "model_calls"),
)


def bootstrap(values: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high): the 95% percentile interval of the mean over resampled images."""
    values = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, values.size, (RESAMPLES, values.size))
    low, high = np.quantile(values[picks].mean(axis=1), [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def paired(system: pd.Series, baseline: pd.Series, metric: str) -> dict[str, float]:
    """One metric, image by image. `win_rate` is the share of images strictly better than the
    baseline; `difference` is system minus baseline, whatever the metric's direction."""
    if sorted(system.index) != sorted(baseline.index):
        raise ValueError("a paired comparison needs the same images for both systems")
    difference = system - baseline.loc[system.index]
    mean, low, high = bootstrap(difference)
    better = difference < 0 if metric in LOWER_IS_BETTER else difference > 0
    # the test has nothing to rank when every pair ties
    p = float(wilcoxon(difference).pvalue) if (difference != 0).any() else 1.0
    return {
        "difference": mean,
        "diff_low": low,
        "diff_high": high,
        "wilcoxon_p": p,
        "win_rate": float(better.mean()),
    }


def compare(
    tables: Mapping[str, pd.DataFrame], *, baseline: str, metrics: Sequence[str] = METRICS
) -> pd.DataFrame:
    """One row per (system, metric) from per-image tables indexed by id. The baseline's own rows
    have no test."""
    rows = []
    for name, table in tables.items():
        for metric in metrics:
            mean, low, high = bootstrap(table[metric])
            row = {"system": name, "metric": metric, "images": len(table), "mean": mean}
            row |= {"ci_low": low, "ci_high": high}
            if name != baseline:
                row |= paired(table[metric], tables[baseline][metric], metric)
            rows.append(row)
    return pd.DataFrame(rows)

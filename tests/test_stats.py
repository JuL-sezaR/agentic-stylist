import numpy as np
import pandas as pd
import pytest

from eval import stats

IDS = [f"i{n}" for n in range(10)]


def series(values):
    return pd.Series(values, index=IDS, dtype=float)


def test_the_bootstrap_interval_covers_the_mean_and_repeats_with_its_seed():
    values = np.arange(20.0)

    mean, low, high = stats.bootstrap(values)

    assert mean == 9.5 and low < mean < high
    assert stats.bootstrap(values) == (mean, low, high)


def test_a_system_better_on_every_image_wins_them_all():
    row = stats.paired(series(np.arange(10) + 1.0), series(np.arange(10) * 2 + 3.0), "delta_e00")

    assert row["difference"] < 0 and row["diff_high"] < 0
    assert row["win_rate"] == 1 and row["wilcoxon_p"] < 0.01


def test_higher_is_better_for_psnr_and_ssim():
    row = stats.paired(series([30] * 10), series([20] * 10), "psnr")

    assert row["difference"] == 10 and row["win_rate"] == 1


def test_two_equal_systems_tie_everywhere():
    row = stats.paired(series([5] * 10), series([5] * 10), "delta_e00")

    assert row["difference"] == 0 and row["win_rate"] == 0 and row["wilcoxon_p"] == 1


def test_images_must_be_the_same():
    with pytest.raises(ValueError, match="same images"):
        stats.paired(series([1] * 10), series([1] * 10).iloc[:5], "psnr")


def test_compare_gives_every_system_and_metric_an_interval_and_the_baseline_no_test():
    table = pd.DataFrame({m: series(np.arange(10) + 1.0) for m in ("psnr", "delta_e00")})

    rows = stats.compare({"b2": table, "x": table + 1}, baseline="b2", metrics=("psnr", "delta_e00"))

    rows = rows.set_index(["system", "metric"])
    assert rows.loc[("x", "psnr"), "win_rate"] == 1 and rows.loc[("x", "delta_e00"), "win_rate"] == 0
    assert rows.loc[("b2", "psnr"), "mean"] == 5.5 and np.isnan(rows.loc[("b2", "psnr"), "wilcoxon_p"])
    assert {"ci_low", "ci_high", "difference", "diff_low", "diff_high"} <= set(rows.columns)

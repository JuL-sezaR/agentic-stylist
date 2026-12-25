"""Critic against ground truth on dev, and the two numbers tuned on its first 25 ids.

    uv run python scripts/run_critic_check.py    # first: results/critic/candidates.csv
    uv run python scripts/calibrate_critic.py

For every image the grid candidates are ranked by a score and compared with their dE00 and PSNR
against expert C. EDIT_WEIGHT and TOLERANCE_SCALE are chosen on the first 25 dev ids by the mean
dE00 of the candidate the critic would return; the other 25 are held out.
Writes results/critic/calibration.csv, correlation.csv and results/critic_vs_truth.png.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from eval import critic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "critic"
TUNING = 25  # first dev ids; the rest are held out
EDIT_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
TOLERANCE_SCALES = (0.5, 1.0, 1.5, 2.0)


def distances(table: pd.DataFrame, tolerance_scale: float) -> pd.Series:
    def one(row):
        stats = {name: row[f"stat_{name}"] for name in critic.STYLE}
        look = critic.Look(
            {name: row[f"target_{name}"] for name in critic.STYLE},
            {name: row[f"tolerance_{name}"] for name in critic.STYLE},
        )
        return critic.style_distance(stats, look, tolerance_scale)

    return table.apply(one, axis=1)


def picked(table: pd.DataFrame, score: pd.Series) -> pd.DataFrame:
    """Per image the best eligible candidate; ties go to the first one, which is no edit."""
    eligible = table.assign(score=score)[table.eligible]
    return table.loc[eligible.groupby("id", sort=False).score.idxmax()].set_index("id")


def correlation(table: pd.DataFrame, score: pd.Series, truth: str) -> pd.Series:
    """Per image Spearman correlation between the score and the truth, higher meaning better."""
    sign = -1 if truth == "delta_e00" else 1
    both = table.assign(score=score, truth=sign * table[truth])
    return both.groupby("id", sort=False)[["score", "truth"]].apply(
        lambda image: image.score.corr(image.truth, method="spearman")
    )


def main() -> None:
    splits = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    table = pd.read_csv(OUT / "candidates.csv")
    halves = {"tuning": splits["dev"][:TUNING], "held_out": splits["dev"][TUNING:]}
    halves["all"] = splits["dev"]
    table["eligible"] = [all(critic.limits_passed(row).values()) for _, row in table.iterrows()]
    assert table[table.candidate == 0].eligible.all(), "no edit must always be eligible"

    trials, scores = [], {}
    for tolerance_scale in TOLERANCE_SCALES:
        distance = distances(table, tolerance_scale)
        for weight in EDIT_WEIGHTS:
            score = critic.combined(distance, table.edit_size, weight)
            scores[tolerance_scale, weight] = score
            chosen = picked(table, score)
            trials.append(
                {"tolerance_scale": tolerance_scale, "edit_weight": weight}
                | {f"delta_e00_{half}": chosen.delta_e00[ids].mean() for half, ids in halves.items()}
            )
    trials = pd.DataFrame(trials)
    trials.to_csv(OUT / "calibration.csv", index=False, float_format="%.4f")
    best = trials.loc[trials.delta_e00_tuning.idxmin()]
    after = scores[best.tolerance_scale, best.edit_weight]
    print(trials.round(3).to_string(index=False))
    print(f"\nbest on the tuning half: tolerance {best.tolerance_scale}, edit {best.edit_weight}")

    compared = {
        "week 2: sliced distance to pooled references": -table.swd,
        "style term only": -distances(table, best.tolerance_scale),
        "edit size only": -table.edit_size,
        "week 3 score": after,
    }
    rows = []
    for name, score in compared.items():
        chosen = picked(table, score)
        for truth in ("delta_e00", "psnr"):
            per_image = correlation(table, score, truth)
            for half, ids in halves.items():
                values = per_image[ids].dropna()
                rows.append(
                    {"score": name, "truth": truth, "half": half, "spearman": values.mean()}
                    | {"negative_images": int((values < 0).sum()), "images": len(values)}
                    | {"picked_delta_e00": chosen.delta_e00[ids].mean()}
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "correlation.csv", index=False, float_format="%.4f")
    print(result.round(3).to_string(index=False))

    print("\nreference points, mean dE00 (tuning, held out, all)")
    best_in_grid = table.loc[table.groupby("id", sort=False).delta_e00.idxmin()].set_index("id")
    points = {"no edit": table[table.candidate == 0].set_index("id"), "grid oracle": best_in_grid}
    for alpha in (0.25, 0.5, 0.75, 1.0):
        call = json.dumps({"tool": "hist_match", "alpha": alpha})
        points[f"hist_match {alpha}"] = table[table.call == call].set_index("id")
    for name, chosen in points.items():
        print(name, [round(chosen.delta_e00[ids].mean(), 2) for ids in halves.values()])

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    base = table[table.candidate == 0].set_index("id")
    held_out = table[table.id.isin(halves["held_out"])]
    for axis, name in zip(axes, ("week 2: sliced distance to pooled references", "week 3 score")):
        score = compared[name]
        no_edit_score = score[table.candidate == 0].set_axis(base.index)
        x = score[held_out.index] - no_edit_score[held_out.id].to_numpy()
        y = held_out.delta_e00 - base.delta_e00[held_out.id].to_numpy()
        axis.scatter(x, y, s=8, alpha=0.3)
        axis.axhline(0, color="grey", linewidth=0.8)
        axis.axvline(0, color="grey", linewidth=0.8)
        mean = correlation(table, score, "delta_e00")[halves["held_out"]].mean()
        axis.set_title(f"{name}\nmean Spearman {mean:+.2f}", fontsize=9)
        axis.set_xlabel("score minus score of no edit (higher is better)", fontsize=8)
    axes[0].set_ylabel("dE00 minus dE00 of no edit (lower is better)", fontsize=8)
    figure.suptitle("Critic against expert C, 25 held-out dev images, 24 edits each", fontsize=10)
    figure.tight_layout()
    figure.savefig(ROOT / "results" / "critic_vs_truth.png", dpi=130)


if __name__ == "__main__":
    main()

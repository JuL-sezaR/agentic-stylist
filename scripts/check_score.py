"""The current critic score against expert C on the dev set.

    uv run python scripts/check_score.py    # after run_critic_check.py, which writes candidates.csv

The current score measures the edit cost from the agent's start (correlation.csv still holds the
week 3 score). Writes results/critic/correlation_current.csv (rank correlation with dE00 over the
grid edits of each dev photo) and score_view.csv (what the score says about three known results).
"""

import json
from pathlib import Path

import pandas as pd

from agent.grid import GRID
from agent.router import STYLE_START
from eval import critic, metrics
from eval.runner import load_image
from tools.color import hist_match
from tools.profile import build_style_profile
from tools.registry import apply_call

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "fivek" / "srgb"
OUT = ROOT / "results" / "critic"
K = 5


def parts(result, look, start) -> tuple[float, float]:
    """(colour part, edit cost) of the score critic.report gives when there is a start."""
    stats = critic.look_stats(result)
    cost = critic.EDIT_WEIGHT * critic.movement(stats, critic.look_stats(start))
    cost += critic.RESIDUE_WEIGHT * critic.edit_size(start, result) / critic.EDIT_SCALE
    return -critic.style_distance(stats, look), -cost


def main() -> None:
    splits = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    grid = pd.read_csv(OUT / "candidates.csv")
    eligible = {
        (row.id, row.candidate): all(critic.limits_passed(row._asdict()).values())
        for row in grid.itertuples()
    }
    rows, views = [], []
    for image_id in splits["dev"]:
        refs = [load_image(IMAGES / "expert_c", i) for i in splits["references"][image_id][:K]]
        profile, look = build_style_profile(refs), critic.reference_look(refs)
        image = load_image(IMAGES / "input", image_id)
        expert = load_image(IMAGES / "expert_c", image_id)
        start = apply_call(image, STYLE_START, profile)
        for candidate, call in enumerate(GRID):
            result = image if call is None else apply_call(image, call, profile)
            colour, cost = parts(result, look, start)
            rows.append(
                {"id": image_id, "colour part only": colour, "edit penalty only": cost,
                 "both together": colour + cost, "eligible": eligible[image_id, candidate],
                 "delta_e00": metrics.delta_e00(expert, result)}
            )
        known = {"no edit": image, "expert": expert, "histogram match": hist_match(image, profile)}
        for name, result in known.items():
            colour, cost = parts(result, look, start)
            views.append(
                {"id": image_id, "result": name, "colour_distance": -colour, "score": colour + cost,
                 "delta_e00": metrics.delta_e00(expert, result)}
            )
        print(image_id, flush=True)

    table = pd.DataFrame(rows)
    summary = []
    for name in ("colour part only", "edit penalty only", "both together"):
        # higher is better on both sides, so dE00 is negated
        per_image = table.groupby("id")[[name, "delta_e00"]].apply(
            lambda image: image[name].corr(-image.delta_e00, method="spearman")
        )
        summary.append({"score": name, "spearman": per_image.mean(), "images": per_image.count()})
    summary = pd.DataFrame(summary)
    # the colour part did not change since week 3, so it must reproduce that number
    old = pd.read_csv(OUT / "correlation.csv").query(
        "score == 'style term only' and truth == 'delta_e00' and half == 'all'"
    )
    assert abs(summary.spearman[0] - old.spearman.iloc[0]) < 0.01, "does not reproduce week 3"
    summary.to_csv(OUT / "correlation_current.csv", index=False, float_format="%.4f")
    views = pd.DataFrame(views)
    views.to_csv(OUT / "score_view.csv", index=False, float_format="%.4f")
    print(summary.round(3).to_string(index=False))
    print(views.groupby("result")[["colour_distance", "score", "delta_e00"]].median().round(3))
    wins = views.pivot(index="id", columns="result", values="score")
    print("score: histogram match above expert on", int((wins["histogram match"] > wins.expert).sum()),
          "| expert above no edit on", int((wins.expert > wins["no edit"]).sum()), "of", len(wins))


if __name__ == "__main__":
    main()

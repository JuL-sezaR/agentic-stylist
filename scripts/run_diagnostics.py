"""Critic diagnostics on the FiveK dev set for B0, B1 and the expert target.

    uv run python scripts/run_experiment.py --config configs/b1.yaml    # first: B1's images
    uv run python scripts/run_diagnostics.py

Writes results/diagnostics/diagnostics.csv (one row per image and system) and
reference_spread.csv (each reference retouch against the profile of the other four: how far
apart two photos of the same look already are). Numbers only, no pixels.
"""

import json
from pathlib import Path

import pandas as pd

from eval.diagnostics import clip_cosine, diagnose, style_swd
from eval.runner import load_image
from tools.profile import build_style_profile

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "fivek" / "srgb"
OUT = ROOT / "results" / "diagnostics"
K = 5


def main() -> None:
    splits = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    rows, spread = [], []
    for image_id in splits["dev"]:
        ref_ids = splits["references"][image_id][:K]
        refs = [load_image(IMAGES / "expert_c", ref_id) for ref_id in ref_ids]
        profile = build_style_profile(refs)
        original = load_image(IMAGES / "input", image_id)
        results = {
            "b0": original,
            "b1": load_image(ROOT / "results" / "b1" / "outputs", image_id),
            "expert": load_image(IMAGES / "expert_c", image_id),
        }
        for system, result in results.items():
            numbers = diagnose(original, result, profile)
            rows.append({"id": image_id, "system": system, **numbers})
        for number, ref in enumerate(refs):
            others = build_style_profile(refs[:number] + refs[number + 1 :])
            spread.append(
                {
                    "id": image_id,
                    "reference": ref_ids[number],
                    "swd": style_swd(ref, others),
                    "clip_cosine": clip_cosine(ref, others),
                }
            )

    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "diagnostics.csv", index=False, float_format="%.4f")
    pd.DataFrame(spread).to_csv(OUT / "reference_spread.csv", index=False, float_format="%.4f")
    quantiles = table.drop(columns="id").groupby("system").quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    print(quantiles.T.round(3).to_string())
    print("reference spread:")
    print(pd.DataFrame(spread)[["swd", "clip_cosine"]].quantile([0.05, 0.5, 0.95]).round(3))


if __name__ == "__main__":
    main()

"""A/B of Ollama's presence_penalty on B2 over the first 10 dev images.

    uv run python scripts/ab_presence_penalty.py

The model file of qwen3.5:9b sets presence_penalty 1.5; arm "zero" overrides it. Both arms run
through the experiment runner with their own cache under .cache/ab/ (delete it to ask again), so
the numbers of configs/b2.yaml stay uncached. Rule, set before the first run: more valid replies
wins; on a tie, the lower mean delta-E00 against expert C.
"""

import json
from pathlib import Path

from agent import vlm
from eval import runner

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".cache" / "ab"
IMAGES = 10


def main() -> None:
    splits = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    base = {name: value for name, value in vlm.OPTIONS.items() if name != "presence_penalty"}
    arms = {"default": base, "zero": base | {"presence_penalty": 0}}
    for arm, options in arms.items():
        vlm.OPTIONS = options
        config = runner.Config(name=arm, system="b2")
        rows = runner.run_experiment(
            config,
            splits=splits,
            images=ROOT / "data" / "fivek" / "srgb",
            out=OUT / "results",
            traces=OUT / "traces",
            limit=IMAGES,
            cache_dir=OUT / "vlm",
        )
        traces = [
            json.loads((OUT / "traces" / arm / f"{i}.json").read_text("utf-8")) for i in rows.id
        ]
        plans, spread = runner.plan_spread(traces)
        print(f"\npresence_penalty {arm}: {rows.valid.sum()}/{len(rows)} valid, {plans} plans")
        print(rows[["psnr", "ssim", "delta_e00", "lpips", "seconds"]].mean().round(4).to_string())
        print(spread.round(3).to_string())


if __name__ == "__main__":
    main()

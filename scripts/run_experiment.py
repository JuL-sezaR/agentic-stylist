"""Run one system on a split and score it against expert C.

    uv run python scripts/run_experiment.py --config configs/b1.yaml
    uv run python scripts/run_experiment.py --config configs/b2.yaml --limit 10

Writes results/<name>/metrics.csv and summary.csv; images go to results/<name>/outputs/ and one
trace per image to traces/<name>/ (both git-ignored). With --limit N the folder is <name>-limit<N>. The test split is frozen until the final
runs: it needs --allow-test. VLM answers are cached, so a re-run resumes where it stopped.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from eval import metrics, runner
from tools.profile import build_style_profile

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "fivek" / "srgb"


def require_images(ids: list[str], splits: dict, k: int) -> None:
    refs = {ref for image_id in ids for ref in splits["references"][image_id][:k]}
    wanted = [IMAGES / "input" / f"{i}.png" for i in ids]
    wanted += [IMAGES / "expert_c" / f"{i}.png" for i in [*ids, *sorted(refs)]]
    missing = [path for path in wanted if not path.is_file()]
    if missing:
        raise SystemExit(
            f"{len(missing)} image(s) missing, first {missing[0]}\n"
            "Run scripts/download_data.py fivek, then scripts/prepare_fivek.py."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a baseline or the agent on a FiveK split.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--allow-test", action="store_true", help="really run the frozen test ids")
    parser.add_argument("--limit", type=int, help="only the first N ids")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--k", type=int, help="override the config's k (renames to <name>-k<K>)")
    parser.add_argument("--split", choices=("dev", "test"), help="override the config's split")
    parser.add_argument("--first", type=int, help="only the first N ids, keeping the folder name")
    args = parser.parse_args()

    config = runner.override(
        runner.load_config(args.config), k=args.k, split=args.split, first=args.first
    )
    splits = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    ids = runner.split_ids(splits, config.split, args.allow_test)[: config.first][: args.limit]
    require_images(ids, splits, config.k)
    blank = np.zeros((64, 64, 3), np.uint8)
    metrics.lpips(blank, blank)  # load LPIPS and CLIP before the clock starts
    if config.system != "b0":
        build_style_profile([blank])

    rows = runner.run_experiment(
        config,
        splits=splits,
        images=IMAGES,
        out=args.out,
        traces=ROOT / "traces",
        allow_test=args.allow_test,
        limit=args.limit,
    )

    name = runner.run_name(config, args.limit)
    print(f"\n{name}: {config.split} split, {len(rows)} images, K={config.k}")
    print(runner.summarize(rows).round(4).to_string())
    print(f"model requests made in this run: {rows.new_calls.sum()}")
    if config.system == "b2":
        traces = [
            json.loads((ROOT / "traces" / name / f"{i}.json").read_text("utf-8"))
            for i in rows.id
        ]
        plans, spread = runner.plan_spread(traces)
        print(f"valid tool calls: {rows.valid.sum()}/{len(rows)}, different plans: {plans}")
        print(spread.round(3).to_string())


if __name__ == "__main__":
    main()

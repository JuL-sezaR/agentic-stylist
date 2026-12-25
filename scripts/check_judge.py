"""The judge's gate: valid JSON on at least 9 of 10 dev images, and verdicts that differ.

    uv run python scripts/run_experiment.py --config configs/b2.yaml    # first: B2's images
    uv run python scripts/check_judge.py                                # or --results b1

It judges the named system's output on the first 10 dev ids and prints every verdict.
"""

import argparse
import json
from pathlib import Path

from agent.judge import judge
from eval.runner import load_image

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "fivek" / "srgb"
COUNT = 10


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the VLM judge on 10 dev images.")
    parser.add_argument("--results", default="b2", help="whose outputs to judge")
    outputs = ROOT / "results" / parser.parse_args().results / "outputs"
    splits = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    verdicts = []
    for image_id in splits["dev"][:COUNT]:
        refs = [load_image(IMAGES / "expert_c", i) for i in splits["references"][image_id][:5]]
        original = load_image(IMAGES / "input", image_id)
        verdicts.append(judge(original, load_image(outputs, image_id), refs))
        print(image_id, json.dumps(verdicts[-1]))
    valid = [v for v in verdicts if v["valid"]]
    print(f"valid JSON: {len(valid)}/{len(verdicts)} (gate: 9)")
    for name in ("style_match", "naturalness"):
        print(f"{name}: {sorted(v[name] for v in valid)}")
    print(f"issues named: {sorted(issue for v in valid for issue in v['issues'])}")


if __name__ == "__main__":
    main()

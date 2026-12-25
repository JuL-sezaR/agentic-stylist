"""Every grid candidate of every dev image: the critic's raw numbers next to the truth.

    uv run python scripts/run_critic_check.py          # writes results/critic/candidates.csv
    uv run python scripts/calibrate_critic.py          # reads it

The expert retouch is used for dE00 and PSNR only. Numbers only, no pixels.
"""

import json
from pathlib import Path

import pandas as pd

from agent.grid import GRID
from eval import critic, metrics
from eval.diagnostics import style_swd
from eval.runner import load_image
from tools.profile import build_style_profile
from tools.registry import apply_call

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "fivek" / "srgb"
OUT = ROOT / "results" / "critic"
K = 5


def main() -> None:
    splits = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, image_id in enumerate(splits["dev"], 1):
        refs = [load_image(IMAGES / "expert_c", i) for i in splits["references"][image_id][:K]]
        profile, look = build_style_profile(refs), critic.reference_look(refs)
        image = load_image(IMAGES / "input", image_id)
        expert = load_image(IMAGES / "expert_c", image_id)
        for candidate, call in enumerate(GRID):
            result = image if call is None else apply_call(image, call, profile)
            stats = critic.look_stats(result)
            rows.append(
                {"id": image_id, "candidate": candidate, "call": json.dumps(call)}
                | critic.measure(image, result)
                | {f"stat_{name}": value for name, value in stats.items()}
                | {f"target_{name}": value for name, value in look.target.items()}
                | {f"tolerance_{name}": value for name, value in look.tolerance.items()}
                | {
                    "swd": style_swd(result, profile),
                    "delta_e00": metrics.delta_e00(expert, result),
                    "psnr": metrics.psnr(expert, result),
                }
            )
        pd.DataFrame(rows).to_csv(OUT / "candidates.csv", index=False, float_format="%.5g")
        print(f"{number}/{len(splits['dev'])} {image_id}", flush=True)


if __name__ == "__main__":
    main()

"""What one photo costs per system: seconds, VLM requests, tokens and GPU memory, on dev ids.

    uv run python scripts/measure_cost.py      # writes results/cost.csv

Every system gets an empty VLM cache, so all requests are really made. torch_peak_gb is this
process (CLIP, and LPIPS for the agent); ollama_vram_gb is what Ollama reports for the model.
"""

import json
import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd
import torch

from agent import vlm
from eval import runner
from tools.profile import build_style_profile

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "fivek" / "srgb"
CONFIGS = ("b0", "b1", "b2", "agent_start_steer")
IMAGES_MEASURED = 5
GB = 1024**3


def ollama_vram_gb() -> float:
    with urllib.request.urlopen(vlm._chat_url().replace("/api/chat", "/api/ps"), timeout=30) as reply:
        return sum(model["size_vram"] for model in json.load(reply)["models"]) / GB


def run(config: runner.Config, image_id: str, splits: dict, cache: Path) -> None:
    refs = [
        runner.load_image(IMAGES / "expert_c", ref) for ref in splits["references"][image_id][: config.k]
    ]
    image = runner.load_image(IMAGES / "input", image_id)
    options = {"start": config.start, "steered": config.steer} if config.start else {}
    profile = None if config.system == "b0" else build_style_profile(refs)
    runner.system_for(config.system, cache, **options)(image, refs, profile)


def main() -> None:
    splits = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    ids = splits["dev"][:IMAGES_MEASURED]
    rows = []
    with tempfile.TemporaryDirectory() as warm:  # load every model before the clock starts
        run(runner.load_config(ROOT / "configs" / "agent_start_steer.yaml"), ids[0], splits, Path(warm))
    for name in CONFIGS:
        config = runner.load_config(ROOT / "configs" / f"{name}.yaml")
        torch.cuda.reset_peak_memory_stats()
        with tempfile.TemporaryDirectory() as cache:
            calls, tokens = vlm.real_calls, dict(vlm.tokens)
            started = time.perf_counter()
            for image_id in ids:
                run(config, image_id, splits, Path(cache))
            seconds = time.perf_counter() - started
        uses_model = vlm.real_calls > calls
        rows.append(
            {
                "system": name,
                "images": len(ids),
                "seconds": seconds / len(ids),
                "vlm_calls": (vlm.real_calls - calls) / len(ids),
                "prompt_tokens": (vlm.tokens["prompt"] - tokens["prompt"]) / len(ids),
                "output_tokens": (vlm.tokens["output"] - tokens["output"]) / len(ids),
                "torch_peak_gb": 0.0 if name == "b0" else torch.cuda.max_memory_allocated() / GB,
                "ollama_vram_gb": ollama_vram_gb() if uses_model else 0.0,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / "cost.csv", index=False, float_format="%.3f")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

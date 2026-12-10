"""Compare VLM candidates on 10 prompts: valid JSON, speed, VRAM.

    uv run python scripts/bench_vlm.py qwen3.5:9b qwen3-vl:8b
"""

import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Literal

import skimage
from PIL import Image
from pydantic import BaseModel, Field

from agent.vlm import ask


class Description(BaseModel):
    subject: str
    dominant_colors: list[str]
    indoor: bool


class Grade(BaseModel):
    exposure: float = Field(ge=-1, le=1)
    contrast: float = Field(ge=-1, le=1)
    saturation: float = Field(ge=-1, le=1)
    warmth: float = Field(ge=-1, le=1)
    reason: str


class Judgement(BaseModel):
    style_match: int = Field(ge=1, le=5)
    naturalness: int = Field(ge=1, le=5)
    issues: list[Literal["too_warm", "too_cool", "crushed_blacks", "blown_highlights", "oversaturated"]]
    suggested_fix: str


DESCRIBE = "Describe this photo."
GRADE = "The first image is the photo, the rest show the target look. Choose edit settings."
JUDGE = "Image 1 is the original, image 2 the edit, the rest the target look. Judge the edit."

# (images, prompt, schema)
CASES = [
    (["astronaut"], DESCRIBE, Description),
    (["coffee"], DESCRIBE, Description),
    (["chelsea"], DESCRIBE, Description),
    (["rocket"], DESCRIBE, Description),
    (["astronaut", "coffee"], GRADE, Grade),
    (["chelsea", "rocket", "coffee"], GRADE, Grade),
    (["rocket", "chelsea"], GRADE, Grade),
    (["coffee", "chelsea", "rocket"], JUDGE, Judgement),
    (["astronaut", "rocket", "coffee"], JUDGE, Judgement),
    (["chelsea", "coffee", "astronaut"], JUDGE, Judgement),
]


def vram_gb(model: str) -> float:
    with urllib.request.urlopen("http://localhost:11434/api/ps", timeout=30) as response:
        loaded = json.load(response)["models"]
    return next((m["size_vram"] / 1e9 for m in loaded if m["name"] == model), 0.0)


def main(models: list[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:  # fresh cache, so timings are real
        folder = Path(tmp)
        for name in {name for images, _, _ in CASES for name in images}:
            Image.fromarray(getattr(skimage.data, name)()).save(folder / f"{name}.png")

        for model in models:
            seconds, failures = [], []
            for number, (images, prompt, schema) in enumerate(CASES, 1):
                start = time.perf_counter()
                try:
                    answer = ask([folder / f"{n}.png" for n in images], prompt, schema,
                                 model=model, cache_dir=folder / "cache")
                    print(f"  {number:2} {json.dumps(answer)[:150]}", flush=True)
                except Exception as error:  # a benchmark records every failure and goes on
                    failures.append(number)
                    print(f"  {number:2} FAILED {type(error).__name__}: {error}"[:300], flush=True)
                seconds.append(time.perf_counter() - start)
            warm = sum(seconds[1:]) / len(seconds[1:])  # the first call includes model load
            print(f"{model}: valid {len(CASES) - len(failures)}/{len(CASES)}, "
                  f"first call {seconds[0]:.1f}s, then {warm:.1f}s average, "
                  f"VRAM {vram_gb(model):.1f} GB\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen3.5:9b"])

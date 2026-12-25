"""Full-resolution transfer on FiveK DEV photos: does the big output match the accepted small
result, and is the fine detail still the original's?

    uv run python scripts/check_fullres.py --run agent_start_steer --limit 12   # results/fullres/

`global` fits a 3D LUT from the loop's input to its result (results/<run>/outputs). `local` runs
local_edit on the sky (or the building) of the small photo and pastes that region only.
`naive upscale` is the control: the small result enlarged. Numbers only, no pixels.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from eval import metrics
from eval.runner import load_image
from tools.edit import EditRefused, local_edit
from tools.fullres import high_frequency_kept, transfer, transfer_local
from tools.ground import ground

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "fivek" / "srgb"
OUT = ROOT / "results" / "fullres"
TARGETS = (("the sky", "make the sky a deep sunset orange"), ("the building", "paint the building red"))


def full_photo(image_id: str, shape: tuple) -> np.ndarray:
    with Image.open(IMAGES / "full" / f"{image_id}.jpg") as image:
        full = np.array(image.convert("RGB"))
    if abs(full.shape[0] / full.shape[1] - shape[0] / shape[1]) > 0.02:
        raise ValueError(f"{image_id}: full photo and loop input differ in aspect ratio")
    return full


def row(image_id: str, kind: str, full, result, small_result, edited) -> dict:
    """`edited` marks the full-size pixels that were meant to change (none for a global edit)."""
    down = cv2.resize(result, small_result.shape[1::-1], interpolation=cv2.INTER_AREA)
    detail = high_frequency_kept(full, result, edited)
    return {
        "id": image_id,
        "kind": kind,
        "megapixels": full.shape[0] * full.shape[1] / 1e6,
        "delta_e00_to_accepted": metrics.delta_e00(small_result, down),
        "detail_correlation": detail["correlation"],
        "detail_energy_ratio": detail["energy_ratio"],
    }


def naive(small_result: np.ndarray, full: np.ndarray) -> np.ndarray:
    return cv2.resize(small_result, full.shape[1::-1], interpolation=cv2.INTER_CUBIC)


def local_case(image_id: str, full: np.ndarray, small: np.ndarray) -> list[dict]:
    for phrase, instruction in TARGETS:
        mask = ground(small, phrase)
        if not 0.05 < mask.mean() < 0.7:
            continue
        try:
            edited = local_edit(small, instruction, mask)
        except EditRefused:
            return []
        result = transfer_local(full, small, edited)
        touched = (result != full).any(axis=2)
        return [
            row(image_id, "local, mask only", full, result, edited, touched),
            row(image_id, "local, naive upscale", full, naive(edited, full), edited, touched),
        ]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="agent_start")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    outputs = sorted((ROOT / "results" / args.run / "outputs").glob("*.png"))[: args.limit]
    if not outputs:
        raise SystemExit(f"no outputs under results/{args.run}; run that config first")
    rows = []
    for path in outputs:
        small = load_image(IMAGES / "input", path.stem)
        small_result = load_image(path.parent, path.stem)
        full = full_photo(path.stem, small.shape)
        nothing = np.zeros(full.shape[:2], bool)
        result = transfer(full, small, small_result)
        rows.append(row(path.stem, "global, 3D LUT", full, result, small_result, nothing))
        upscaled = naive(small_result, full)
        rows.append(row(path.stem, "global, naive upscale", full, upscaled, small_result, nothing))
        # the floor of the first check: the two renderings of the unedited photo already differ
        rows.append(row(path.stem, "no edit (floor)", full, full, small, nothing))
        rows += local_case(path.stem, full, small)
        print(path.stem, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "check.csv", index=False, float_format="%.4f")
    summary = table.drop(columns="id").groupby("kind", sort=False).mean()
    summary["images"] = table.groupby("kind", sort=False).size()
    summary.to_csv(OUT / "summary.csv", float_format="%.4f")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()

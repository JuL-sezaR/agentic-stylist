"""MagicBrush turns from the downloaded parquet files: source, mask, instruction and target."""

import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "magicbrush" / "data"


def _picture(value) -> Image.Image:
    return Image.open(io.BytesIO(value["bytes"] if isinstance(value, dict) else value))


def mask_from_rgba(mask_img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """MagicBrush marks the region to edit as the transparent part; `size` is (width, height)."""
    alpha = mask_img.convert("RGBA").getchannel("A").resize(size, Image.Resampling.NEAREST)
    return np.array(alpha) == 0


def turns(split: str = "dev", *, allow_test: bool = False) -> list[dict]:
    """The turns of splits/magicbrush.json, in that order. The test split is frozen: it is read only
    with `allow_test`."""
    if split == "test" and not allow_test:
        raise ValueError("the test split is frozen: running it needs --allow-test")
    wanted = json.loads((ROOT / "splits" / "magicbrush.json").read_text("utf-8"))[split]
    order = {(str(turn["img_id"]), turn["turn_index"]): number for number, turn in enumerate(wanted)}
    found = {}
    for path in sorted(DATA.glob(f"{split}-*.parquet")):
        for row in pq.read_table(path).to_pylist():
            key = (str(row["img_id"]), row["turn_index"])
            if key in order:
                source = _picture(row["source_img"]).convert("RGB")
                target = _picture(row["target_img"]).convert("RGB")
                found[order[key]] = {
                    "id": key[0],
                    "turn": key[1],
                    "instruction": row["instruction"],
                    "source": np.array(source),
                    "target": np.array(target.resize(source.size, Image.Resampling.LANCZOS)),
                    "mask": mask_from_rgba(_picture(row["mask_img"]), source.size),
                }
    if len(found) != len(order):
        raise FileNotFoundError(f"found {len(found)} of {len(order)} {split} turns under {DATA}")
    return [found[number] for number in range(len(order))]


def dev_turns() -> list[dict]:
    return turns("dev")

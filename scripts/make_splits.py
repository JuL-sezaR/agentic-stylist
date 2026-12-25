"""Write splits/fivek.json, magicbrush.json and unsplash.json. Same seed, same files.

    uv run python scripts/make_splits.py

MagicBrush and Unsplash need their downloaded data; FiveK only needs splits/fivek_ids.txt.
"""

import csv
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from eval.splits import split_fivek, split_magicbrush, split_unsplash

ROOT = Path(__file__).resolve().parents[1]
DATA, SPLITS = ROOT / "data", ROOT / "splits"
SEED = 42
LOOK = "sunset"  # keyword shared by the Unsplash reference photos
INSTRUCTIONS = {
    "sky": "make the sky a deeper blue",
    "water": "make the water a richer turquoise",
    "flower": "make the flowers more vivid",
    "tree": "give the trees warm autumn colours",
    "building": "give the building a warm golden-hour glow",
    "car": "make the car bright red",
}


def magicbrush_keys(part: str) -> list[tuple[str, int]]:
    files = sorted((DATA / "magicbrush" / "data").glob(f"{part}-*.parquet"))
    if not files:
        raise SystemExit(f"No MagicBrush {part} parquet files: run download_data.py magicbrush")
    keys = []
    for file in files:  # only the key columns: test images and instructions are never read
        table = pq.read_table(file, columns=["img_id", "turn_index"])
        keys += zip(table["img_id"].to_pylist(), table["turn_index"].to_pylist(), strict=True)
    return keys


def unsplash_table(name: str, columns: list[str]) -> pd.DataFrame:
    path = DATA / "unsplash" / f"{name}.tsv000"
    return pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, usecols=columns)


def save(name: str, split: dict) -> None:
    path = SPLITS / name
    path.write_text(json.dumps(split, indent=1) + "\n", "utf-8", newline="\n")
    print(f"wrote {path.relative_to(ROOT)}")


def main() -> None:
    ids = (SPLITS / "fivek_ids.txt").read_text("utf-8").splitlines()
    save("fivek.json", split_fivek(ids, seed=SEED, n_dev=50, n_test=200, n_refs=10))
    keys = magicbrush_keys("dev"), magicbrush_keys("test")
    save("magicbrush.json", split_magicbrush(*keys, seed=SEED, n_dev=50, n_test=150))
    photos = unsplash_table("photos", ["photo_id", "ai_description"])
    keywords = unsplash_table("keywords", ["photo_id", "keyword", "ai_service_1_confidence"])
    split = split_unsplash(
        photos, keywords, INSTRUCTIONS, look=LOOK, seed=SEED, per_subject=5, n_refs=10
    )
    save("unsplash.json", split)


if __name__ == "__main__":
    main()

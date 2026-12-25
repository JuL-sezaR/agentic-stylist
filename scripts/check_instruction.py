"""Do the instruction numbers tell a masked edit from a bad one? MagicBrush DEV, its own masks.

    uv run python scripts/check_instruction.py   # writes results/instruction/{diagnostics,summary}.csv

Each turn is edited with local_edit inside MagicBrush's mask, by the same editor without a mask,
and by a deliberately bad edit (one stop brighter everywhere). Numbers only, no pixels.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from eval.instruction import leakage, text_score
from eval.magicbrush import dev_turns
from tools.color import param_edit
from tools.edit import EditRefused, composite, magicbrush_edit

OUT = Path(__file__).resolve().parents[1] / "results" / "instruction"
SEED = 0


def edits(turn: dict) -> dict:
    """name -> (result, mask). One editor run serves both editor rows."""
    source, mask = turn["source"], turn["mask"]
    raw = magicbrush_edit(source, turn["instruction"], SEED)
    if raw.shape != source.shape:  # the editor rounds sizes down to a multiple of 8
        raw = np.array(Image.fromarray(raw).resize(source.shape[1::-1]))
    return {
        "no edit": source,
        "local_edit, masked": composite(source, raw, mask),
        "editor, no mask": raw,
        "bad: +1 stop everywhere": param_edit(source, exposure=1.0),
        "MagicBrush target": turn["target"],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, refused = [], []
    for number, turn in enumerate(dev_turns(), 1):
        try:
            results = edits(turn)
        except EditRefused:  # reported, not hidden: these turns have no rows
            refused.append(f"{turn['id']}/{turn['turn']}")
            continue
        for name, result in results.items():
            rows.append(
                {
                    "id": turn["id"],
                    "turn": turn["turn"],
                    "edit": name,
                    "seed": SEED,
                    "leakage": leakage(turn["source"], result, turn["mask"]),
                    "clip_inside": text_score(result, turn["mask"], turn["instruction"]),
                }
            )
        if number % 10 == 0:
            print(f"{number} turns", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "diagnostics.csv", index=False, float_format="%.4f")
    summarize(table).to_csv(OUT / "summary.csv", float_format="%.4f")
    print(summarize(table).round(4).to_string())
    print(f"refused by the safety checker: {len(refused)} {refused}")


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Means per kind of edit, and on how many turns CLIP rose above the untouched photo."""
    before = table[table.edit == "no edit"][["id", "turn", "clip_inside"]]
    both = table.merge(before, on=["id", "turn"], suffixes=("", "_before"))
    both["rose"] = both.clip_inside > both.clip_inside_before
    return both.groupby("edit", sort=False).agg(
        leakage=("leakage", "mean"),
        leakage_max=("leakage", "max"),
        clip_inside=("clip_inside", "mean"),
        clip_rose=("rose", "sum"),
        turns=("rose", "size"),
    )


if __name__ == "__main__":
    main()

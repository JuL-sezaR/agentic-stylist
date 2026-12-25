"""Ground and edit a few MagicBrush DEV turns; writes a picture to look at (not for committing).

    uv run python scripts/try_local_edit.py    # .cache/local_edit/dev_examples.png

Columns: source, grounded mask, local_edit, MagicBrush's own mask, its target.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from eval.magicbrush import dev_turns
from tools.edit import local_edit
from tools.ground import ground

OUT = Path(__file__).resolve().parents[1] / ".cache" / "local_edit"
EXAMPLES = {  # dev image id -> the phrase handed to ground
    "17320": "the green ball",
    "90192": "the plate",
    "259097": "the man's shirt",
    "111376": "the cow",
}
SIDE = 320


def shade(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    red = np.where(mask[..., None], (image * 0.4 + np.array([255, 0, 0]) * 0.6), image)
    return red.astype(np.uint8)


def main() -> None:
    turns = {turn["id"]: turn for turn in dev_turns() if turn["id"] in EXAMPLES}
    OUT.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (5 * SIDE, len(EXAMPLES) * (SIDE + 18)), "white")
    for row, (image_id, phrase) in enumerate(EXAMPLES.items()):
        turn = turns[image_id]
        source, instruction = turn["source"], turn["instruction"]
        mask = ground(source, phrase)
        result = local_edit(source, instruction, mask) if mask.any() else source
        Image.fromarray(result).save(OUT / f"{image_id}.png")
        outside = int((result != source)[~mask].sum())
        print(f"{image_id}: {instruction!r} | {phrase!r} covers {mask.mean():.1%}, "
              f"{outside} values changed outside")
        cells = [source, shade(source, mask), result, shade(source, turn["mask"]), turn["target"]]
        top = row * (SIDE + 18)
        ImageDraw.Draw(sheet).text((4, top + 3), f"{image_id}: {instruction}", fill="black")
        for column, cell in enumerate(cells):
            sheet.paste(Image.fromarray(cell).resize((SIDE, SIDE)), (column * SIDE, top + 18))
    sheet.save(OUT / "dev_examples.png")
    print(OUT / "dev_examples.png")


if __name__ == "__main__":
    main()

"""Before / after figure for each colour tool, from skimage's sample images only.

    uv run python scripts/make_tool_figs.py
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.data import astronaut, chelsea, coffee

from tools.color import hist_match, moment_match, ot_transfer, param_edit
from tools.profile import build_style_profile

FIGS = Path(__file__).resolve().parents[1] / "docs" / "figs"
HEIGHT = 320
SLIDERS = {"exposure": 0.3, "contrast": 0.3, "temperature": 0.6, "saturation": 0.3, "shadows": 0.4}


def panel(image: np.ndarray, label: str) -> Image.Image:
    picture = Image.fromarray(image)
    picture = picture.resize((round(picture.width * HEIGHT / picture.height), HEIGHT))
    canvas = Image.new("RGB", (picture.width, HEIGHT + 20), "white")
    canvas.paste(picture, (0, 20))
    ImageDraw.Draw(canvas).text((4, 4), label, fill="black")
    return canvas


def save_row(path: Path, panels: list[Image.Image]) -> None:
    widths = [p.width for p in panels]
    row = Image.new("RGB", (sum(widths) + 8 * (len(panels) - 1), HEIGHT + 20), "white")
    for number, picture in enumerate(panels):
        row.paste(picture, (sum(widths[:number]) + 8 * number, 0))
    row.save(path)
    print(f"wrote {path}")


def main() -> None:
    photo, reference = astronaut(), coffee()
    look = build_style_profile([reference], embed=lambda images: np.ones((len(images), 1)))
    FIGS.mkdir(parents=True, exist_ok=True)
    for tool in (hist_match, moment_match, ot_transfer):
        panels = [
            panel(photo, "before"),
            panel(tool(photo, look), f"{tool.__name__}, alpha 1"),
            panel(reference, "reference"),
        ]
        save_row(FIGS / f"{tool.__name__}.png", panels)
    sliders = ", ".join(f"{name} {value:+}" for name, value in SLIDERS.items())
    after = param_edit(chelsea(), **SLIDERS)
    save_row(FIGS / "param_edit.png", [panel(chelsea(), "before"), panel(after, sliders)])


if __name__ == "__main__":
    main()

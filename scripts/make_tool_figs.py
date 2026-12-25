"""Before / after figure for each colour tool, from skimage's sample images only (region_match
loads the segmentation model).

    uv run python scripts/make_tool_figs.py
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.data import astronaut, chelsea, coffee, rocket

from tools.color import hist_match, moment_match, ot_transfer, param_edit
from tools.profile import build_style_profile
from tools.region import region_match, with_regions
from tools.segment import CLASSES, segment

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


COLOURS = np.array(  # one per class, in CLASSES order
    [(90, 160, 255), (255, 180, 150), (60, 160, 60), (0, 90, 200), (170, 120, 80), (128, 128, 128)],
    np.uint8,
)


def region_figure() -> None:
    """The reference is the same scene with its sky and the rest graded differently, so one global
    match has to average the two and region_match does not."""
    photo = rocket()
    labels = segment(photo)
    sky = (labels == CLASSES.index("sky"))[..., None]
    pink = param_edit(photo, temperature=1.0, tint=1.0, exposure=1.2, saturation=0.4)
    reference = np.where(sky, pink, param_edit(photo, exposure=-0.3, temperature=-0.4))
    look = build_style_profile([reference], embed=lambda images: np.ones((len(images), 1)))
    panels = [
        panel(photo, "before"),
        panel(COLOURS[labels], "classes: sky blue, buildings brown"),
        panel(reference, "reference (graded per region)"),
        panel(hist_match(photo, look), "hist_match, one global match"),
        panel(region_match(photo, with_regions(look, [reference])), "region_match"),
    ]
    save_row(FIGS / "region_match.png", panels)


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
    region_figure()


if __name__ == "__main__":
    main()

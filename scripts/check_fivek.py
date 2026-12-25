"""Check the converted FiveK images on dev and reference-pool ids (never the test ids).

    uv run python scripts/check_fivek.py

1. Colour: our 16-bit expert conversion against LittleCMS (PIL.ImageCms) on an 8-bit copy.
2. Alignment: translation left between each written input and expert_c image (phase correlation).
"""

import io
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageCms

from eval import fivek
from eval.align import residual_shift

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "fivek"
OUT = SOURCE / "srgb"
COLOUR_PAIRS = 10


def littlecms_difference(image_id: str) -> np.ndarray:
    """|ours - LittleCMS| per pixel and channel, in 8-bit levels, on every 4th pixel."""
    with tifffile.TiffFile(SOURCE / "expert_c" / f"{image_id}.tif") as tiff:
        pixels = tiff.pages[0].asarray()[::4, ::4]
        icc = tiff.pages[0].tags.valueof(fivek.ICC_PROFILE_TAG)
    copy = Image.fromarray(np.rint(pixels / 257).astype(np.uint8))
    profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    theirs = ImageCms.profileToProfile(
        copy, profile, ImageCms.createProfile("sRGB"), outputMode="RGB"
    )
    ours = fivek.to_srgb(pixels, *fivek.read_profile(icc))
    return np.abs(ours.astype(int) - np.asarray(theirs, dtype=int))


def shift(image_id: str) -> float:
    paths = fivek.output_paths(image_id, OUT)
    images = [np.asarray(Image.open(paths[name])) for name in ("input", "expert_c")]
    return residual_shift(*images)


def main() -> None:
    split = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    ids = [i for i in split["dev"] + split["reference_pool"] if fivek.is_done(i, OUT)]
    if not ids:
        raise SystemExit("nothing converted yet: run scripts/prepare_fivek.py")

    differences = [littlecms_difference(i) for i in ids[:COLOUR_PAIRS]]
    means = [d.mean() for d in differences]
    p99 = [np.quantile(d, 0.99) for d in differences]
    print(
        f"colour, {len(means)} pairs: mean difference {np.mean(means):.2f} levels "
        f"(worst image {max(means):.2f}); 99th percentile {np.mean(p99):.1f}"
    )

    shifts = {i: shift(i) for i in ids}
    values = np.array(list(shifts.values()))
    worst = max(shifts, key=shifts.get)
    print(
        f"alignment, {len(values)} pairs at 512 px: shift median {np.median(values):.2f} px, "
        f"95th percentile {np.quantile(values, 0.95):.2f}, max {values.max():.2f} ({worst})"
    )


if __name__ == "__main__":
    main()

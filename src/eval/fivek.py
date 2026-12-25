"""MIT-Adobe FiveK: turn a DNG and its expert C TIFF into aligned sRGB images."""

import json
import struct
from collections.abc import Iterable, Mapping
from pathlib import Path

import cv2
import numpy as np
import rawpy
import tifffile
from PIL import Image

from eval.align import align, fit_size, resize

SMALL_EDGE = 512  # long edge of the experiment images
JPEG_QUALITY = 95  # full-size input
# LibRaw settings for the original photo. gamma=(2.4, 12.92) is the sRGB curve (the default is
# BT.709). Everything not listed keeps the rawpy default, so automatic brightness is on.
RENDER = {
    "use_camera_wb": True,
    "output_color": rawpy.ColorSpace.sRGB,
    "output_bps": 8,
    "gamma": (2.4, 12.92),
}
ICC_PROFILE_TAG = 34675
# brucelindbloom.com: Bradford adaptation, and XYZ (D65) to linear sRGB
BRADFORD_D50_TO_D65 = np.array(
    [
        [0.9555766, -0.0230393, 0.0631636],
        [-0.0282895, 1.0099416, 0.0210077],
        [0.0122982, -0.0204830, 1.3299098],
    ]
)
SRGB_FROM_XYZ_D65 = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ]
)


def require_whole(path: Path) -> None:
    """Raise if the file is shorter than the image data its TIFF tags point to.

    LibRaw decodes a half-downloaded DNG without complaint and fills the rest with black.
    """
    with tifffile.TiffFile(path) as tiff:
        pages, ends = list(tiff.pages), [0]
        while pages:
            page = pages.pop()
            pages += page.pages or []  # a DNG keeps the raw data in a SubIFD
            ends += map(sum, zip(page.dataoffsets, page.databytecounts))
    if not 0 < max(ends) <= path.stat().st_size:
        raise ValueError(f"{path.name} is incomplete: download it again")


def render_dng(path: Path) -> np.ndarray:
    with rawpy.imread(str(path)) as raw:
        return raw.postprocess(**RENDER)


def read_profile(icc: bytes) -> tuple[np.ndarray, float]:
    """(RGB to XYZ D50 matrix, gamma) of a matrix-and-gamma ICC profile, as ProPhoto RGB is."""
    (count,) = struct.unpack_from(">I", icc, 128)
    tags = {}
    for entry in range(count):
        name, offset, size = struct.unpack_from(">4sII", icc, 132 + 12 * entry)
        tags[name] = icc[offset : offset + size]

    channels = (b"r", b"g", b"b")
    if not all(c + kind in tags for c in channels for kind in (b"XYZ", b"TRC")):
        raise ValueError("not a matrix ICC profile")
    curves = {tags[c + b"TRC"] for c in channels}
    curve = curves.pop()
    if curves or curve[:4] != b"curv" or struct.unpack_from(">I", curve, 8) != (1,):
        raise ValueError("the profile's tone curve is not a single gamma")
    columns = [np.array(struct.unpack_from(">3i", tags[c + b"XYZ"], 8)) / 65536 for c in channels]
    return np.column_stack(columns), struct.unpack_from(">H", curve, 12)[0] / 256


def to_srgb(pixels: np.ndarray, matrix: np.ndarray, gamma: float) -> np.ndarray:
    """uint16 HxWx3 in a matrix/gamma space with a D50 white, to uint8 sRGB (D65 white).

    Colours outside sRGB are clipped (relative colorimetric).
    """
    curve = ((np.arange(65536) / 65535) ** gamma).astype(np.float32)
    combined = (SRGB_FROM_XYZ_D65 @ BRADFORD_D50_TO_D65 @ matrix).astype(np.float32)
    linear = np.clip(cv2.transform(curve[pixels], combined), 0, 1)
    encoded = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.rint(255 * encoded).astype(np.uint8)


def read_expert(path: Path) -> np.ndarray:
    """An expert TIFF16 as uint8 sRGB, converted with its own embedded profile."""
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        pixels = page.asarray()
        profile = page.tags.valueof(ICC_PROFILE_TAG)  # read while the file is open
    if pixels.dtype != np.uint16 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"expected 16-bit RGB, got {pixels.dtype} {pixels.shape}")
    if profile is None:
        raise ValueError("the TIFF has no ICC profile")
    return to_srgb(pixels, *read_profile(profile))


def output_paths(image_id: str, out: Path) -> dict[str, Path]:
    return {
        "input": out / "input" / f"{image_id}.png",
        "expert_c": out / "expert_c" / f"{image_id}.png",
        "full": out / "full" / f"{image_id}.jpg",
    }


def is_done(image_id: str, out: Path) -> bool:
    return all(path.is_file() for path in output_paths(image_id, out).values())


def _save(image: np.ndarray, path: Path, **options: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.part{path.suffix}")  # no half-written outputs
    Image.fromarray(image).save(partial, **options)
    partial.replace(path)


def convert_pair(image_id: str, source: Path, out: Path) -> None:
    """Write input and expert_c (512 px) and the full-size input. Raises if it cannot."""
    dng, tiff = source / "dng" / f"{image_id}.dng", source / "expert_c" / f"{image_id}.tif"
    require_whole(dng)
    require_whole(tiff)
    render, expert = render_dng(dng), read_expert(tiff)
    aligned = align(render, expert)
    size = fit_size(expert.shape, SMALL_EDGE)
    paths = output_paths(image_id, out)
    _save(aligned, paths["full"], quality=JPEG_QUALITY, subsampling=0)
    _save(resize(expert, size), paths["expert_c"])
    _save(resize(aligned, size), paths["input"])


def update_skipped(path: Path, tried: Iterable[str], failures: Mapping[str, str]) -> dict[str, str]:
    """Merge one run into the skip list {id: reason}; ids tried now replace their old entry."""
    old = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    again = set(tried)
    merged = {i: reason for i, reason in old.items() if i not in again} | dict(failures)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, indent=1, sort_keys=True), "utf-8")
    return merged

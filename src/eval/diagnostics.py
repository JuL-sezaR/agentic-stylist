"""The numbers the critic will be built on: style distance, content change, new clipping."""

import numpy as np
from skimage.filters import sobel
from skimage.metrics import structural_similarity

from eval import metrics
from tools.clip import clip_embed
from tools.profile import StyleProfile, to_lab

PROJECTIONS = 64
SEED = 0


def style_swd(image: np.ndarray, profile: StyleProfile) -> float:
    """Sliced Wasserstein-1 distance in Lab between the image's pixels and the references'.

    Lower is closer to the look. Units are Lab units; the directions are fixed by SEED.
    """
    rng = np.random.default_rng(SEED)
    directions = rng.normal(size=(PROJECTIONS, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    pixels = to_lab(image).reshape(-1, 3)
    pixels = pixels[rng.integers(0, len(pixels), len(profile.sample))]  # as many as the profile has
    sides = [np.sort(points @ directions.T, axis=0) for points in (pixels, profile.sample)]
    return float(np.abs(sides[0] - sides[1]).mean())


def clip_cosine(image: np.ndarray, profile: StyleProfile, *, embed=clip_embed) -> float:
    """Cosine of the image's CLIP embedding to the reference centroid; higher is closer."""
    vector = np.asarray(embed([image])[0], dtype=np.float64)
    return float(vector @ profile.embedding / np.linalg.norm(vector))


def edge_ssim(original: np.ndarray, result: np.ndarray) -> float:
    """SSIM of the Sobel edge maps of lightness; 1 means the structure is untouched."""
    edges = [sobel(to_lab(image)[..., 0] / 100) for image in (original, result)]
    return float(structural_similarity(*edges, data_range=1.0))


def new_clipped_pct(original: np.ndarray, result: np.ndarray) -> float:
    """Percentage of pixels with a channel at 0 or 255 in the result but not in the original."""
    before, after = (((i == 0) | (i == 255)).any(axis=2) for i in (original, result))
    return float(100 * (after & ~before).mean())


def diagnose(
    original: np.ndarray, result: np.ndarray, profile: StyleProfile, *, embed=clip_embed
) -> dict[str, float]:
    return {
        "swd": style_swd(result, profile),
        "clip_cosine": clip_cosine(result, profile, embed=embed),
        "lpips_input": metrics.lpips(original, result),
        "edge_ssim_input": edge_ssim(original, result),
        "new_clipped_pct": new_clipped_pct(original, result),
    }

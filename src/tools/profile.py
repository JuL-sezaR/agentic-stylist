"""The look of some reference images in numbers: build_style_profile(refs), save and load."""

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from tools.clip import clip_embed

BINS = 256
LAB_RANGES = ((0.0, 100.0), (-128.0, 128.0), (-128.0, 128.0))
SAMPLES_PER_REF = 4096


@dataclass(frozen=True)
class StyleProfile:
    hist: np.ndarray  # 3 x BINS over LAB_RANGES, each row sums to 1
    mean: np.ndarray  # Lab mean
    std: np.ndarray  # Lab standard deviation
    sample: np.ndarray  # N x 3 Lab pixels, for the sliced Wasserstein distance
    embedding: np.ndarray  # mean CLIP image embedding, unit length
    seed: int  # of the pixel sample
    regions: np.ndarray | None = None  # per class Lab histograms, see tools.region.with_regions


def check_image(image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected a uint8 HxWx3 image, got {image.dtype} {image.shape}")


def to_lab(image: np.ndarray) -> np.ndarray:
    """uint8 sRGB to float32 CIE Lab (L 0 to 100)."""
    check_image(image)
    return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)


def colour_stats(image: np.ndarray) -> dict[str, float]:
    """The numbers the planner reads about one image."""
    return lab_stats(to_lab(image).reshape(-1, 3))


def lab_stats(lab: np.ndarray) -> dict[str, float]:
    """The same numbers for N x 3 Lab pixels, such as a profile's sample."""
    lightness, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    return {
        "lightness_mean": float(lightness.mean()),
        "lightness_std": float(lightness.std()),
        "dark_5th_percentile": float(np.percentile(lightness, 5)),
        "bright_95th_percentile": float(np.percentile(lightness, 95)),
        "a_mean": float(a.mean()),
        "b_mean": float(b.mean()),
        "chroma_mean": float(np.hypot(a, b).mean()),
    }


def build_style_profile(
    refs: Sequence[np.ndarray],
    *,
    embed: Callable[[Sequence[np.ndarray]], np.ndarray] = clip_embed,
    seed: int = 0,
) -> StyleProfile:
    """Pool `refs` (uint8 sRGB); every reference has the same weight, whatever its size."""
    if not refs:
        raise ValueError("a style profile needs at least one reference image")
    labs = [to_lab(ref).reshape(-1, 3) for ref in refs]
    hists = [
        [np.histogram(lab[:, c], BINS, LAB_RANGES[c])[0] / len(lab) for c in range(3)]
        for lab in labs
    ]
    means = np.array([lab.mean(axis=0, dtype=np.float64) for lab in labs])
    variances = np.array([lab.var(axis=0, dtype=np.float64) for lab in labs])
    mean = means.mean(axis=0)
    rng = np.random.default_rng(seed)
    embeddings = np.asarray(embed(refs), dtype=np.float64)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    embedding = embeddings.mean(axis=0)
    return StyleProfile(
        hist=np.mean(hists, axis=0),
        mean=mean,
        std=np.sqrt(np.maximum((variances + means**2).mean(axis=0) - mean**2, 0)),
        sample=np.concatenate([lab[rng.integers(0, len(lab), SAMPLES_PER_REF)] for lab in labs]),
        embedding=embedding / np.linalg.norm(embedding),
        seed=seed,
    )


def save_profile(profile: StyleProfile, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:  # a file object keeps numpy from appending .npz
        arrays = {name: value for name, value in asdict(profile).items() if value is not None}
        np.savez_compressed(file, **arrays)


def load_profile(path: Path) -> StyleProfile:
    with np.load(path) as data:
        arrays = {name: data[name] for name in data.files}
    return StyleProfile(**arrays | {"seed": int(arrays["seed"])})

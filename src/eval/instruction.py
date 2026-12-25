"""Numbers for an instruction edit: does the masked part fit the words, and did the rest stay?"""

from collections.abc import Callable

import numpy as np

from tools.clip import clip_embed, clip_text_embed
from tools.profile import check_image, to_lab

BLANK = 127  # what the crop's pixels outside the mask are filled with


def leakage(original: np.ndarray, result: np.ndarray, mask: np.ndarray) -> float:
    """Mean Lab change over the pixels outside `mask`; 0 means nothing leaked."""
    if original.shape != result.shape or mask.shape != original.shape[:2]:
        raise ValueError("leakage needs two images and a mask of one size")
    if mask.all():
        return 0.0
    change = np.linalg.norm(to_lab(result) - to_lab(original), axis=2)
    return float(change[~mask].mean())


def _pixel_errors(target: np.ndarray, result: np.ndarray) -> np.ndarray:
    if target.shape != result.shape:
        raise ValueError("a pixel error needs two images of one size")
    return (target.astype(np.float64) - result) / 255


def l1(target: np.ndarray, result: np.ndarray) -> float:
    """Mean absolute error of the pixels, scaled to 0 to 1; lower is better."""
    return float(np.abs(_pixel_errors(target, result)).mean())


def l2(target: np.ndarray, result: np.ndarray) -> float:
    """Mean squared error of the pixels, scaled to 0 to 1; lower is better."""
    return float((_pixel_errors(target, result) ** 2).mean())


def similarity(target: np.ndarray, result: np.ndarray, embed: Callable) -> float:
    """Cosine of the two images' embeddings; `embed` gives unit vectors (CLIP-I, DINO)."""
    first, second = embed([target, result])
    return float(first @ second)


def text_score(
    image: np.ndarray,
    mask: np.ndarray,
    text: str,
    *,
    embed_images: Callable = clip_embed,
    embed_texts: Callable = clip_text_embed,
) -> float:
    """CLIP cosine between `text` and the mask's bounding box, blank outside the mask."""
    check_image(image)
    if not mask.any():
        raise ValueError("text_score needs a non-empty mask")
    rows, columns = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    box = (slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1))
    crop = np.where(mask[box][..., None], image[box], BLANK).astype(np.uint8)
    return float(embed_images([crop])[0] @ embed_texts([text])[0])

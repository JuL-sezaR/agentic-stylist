"""ground(image, phrase): the pixels a phrase names, with CIDAS/clipseg-rd64-refined."""

import functools
from collections.abc import Callable

import cv2
import numpy as np

from tools.profile import check_image

MODEL_ID = "CIDAS/clipseg-rd64-refined"
REVISION = "999e0328d9e10b484360c477313983f9afdd7050"
MIN_SCORE = 0.2  # a weaker best pixel means the phrase is not in the picture
CUT = 0.5  # of the best pixel's score
GROW = 0.015  # the mask is dilated by this fraction of the long side, so an edit has room


@functools.cache
def _model() -> tuple:  # (processor, model, device name)
    import torch
    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPSegProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = CLIPSegForImageSegmentation.from_pretrained(MODEL_ID, revision=REVISION)
    return processor, model.to(device).eval(), device


def clipseg_scores(image: np.ndarray, phrase: str) -> np.ndarray:
    """A low-resolution map of how well each place matches the phrase, 0 to 1."""
    import torch

    processor, model, device = _model()
    inputs = processor(text=[phrase], images=[image], return_tensors="pt", padding=True)
    with torch.inference_mode():
        logits = model(**inputs.to(device)).logits
    return torch.sigmoid(logits).squeeze().cpu().numpy()


def ground(
    image: np.ndarray, phrase: str, *, grow: float = GROW, scorer: Callable = clipseg_scores
) -> np.ndarray:
    """HxW bool mask of `phrase`, dilated by `grow` of the long side; all False if not found."""
    check_image(image)
    if not phrase.strip():
        raise ValueError("ground needs a phrase")
    height, width = image.shape[:2]
    scores = cv2.resize(np.float32(scorer(image, phrase)), (width, height))
    if scores.max() < MIN_SCORE:
        return np.zeros((height, width), bool)
    side = 2 * round(grow * max(height, width)) + 1
    grown = cv2.dilate((scores > CUT * scores.max()).astype(np.uint8), np.ones((side, side)))
    return grown.astype(bool)

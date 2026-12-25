"""CLIP image embeddings (openai/clip-vit-base-patch32, MIT), loaded on first use."""

import functools
from collections.abc import Sequence

import numpy as np

MODEL_ID = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


@functools.cache
def _model() -> tuple:  # (processor, model, device name)
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPImageProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, revision=REVISION)
    return processor, model.to(device).eval(), device


def clip_embed(images: Sequence[np.ndarray]) -> np.ndarray:
    """One unit-length 512-d embedding per uint8 sRGB image."""
    import torch

    processor, model, device = _model()
    batch = processor(images=list(images), return_tensors="pt").to(device)
    with torch.inference_mode():
        embeddings = model(**batch).image_embeds
    return torch.nn.functional.normalize(embeddings, dim=1).cpu().numpy()

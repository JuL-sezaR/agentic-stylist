"""CLIP image embeddings (openai/clip-vit-base-patch32, MIT), and DINO's for the edit metrics
(facebook/dino-vits16, Apache 2.0), loaded on first use."""

import functools
from collections.abc import Sequence

import numpy as np

MODEL_ID = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
DINO_ID = "facebook/dino-vits16"
DINO_REVISION = "abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd"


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


@functools.cache
def _text_model() -> tuple:  # (tokenizer, model, device name)
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = CLIPTextModelWithProjection.from_pretrained(MODEL_ID, revision=REVISION)
    return tokenizer, model.to(device).eval(), device


def clip_text_embed(texts: Sequence[str]) -> np.ndarray:
    """One unit-length 512-d embedding per text, in the same space as the images'."""
    import torch

    tokenizer, model, device = _text_model()
    batch = tokenizer(list(texts), padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        embeddings = model(**batch).text_embeds
    return torch.nn.functional.normalize(embeddings, dim=1).cpu().numpy()


@functools.cache
def _dino_model() -> tuple:  # (processor, model, device name)
    import torch
    from transformers import AutoImageProcessor, ViTModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(DINO_ID, revision=DINO_REVISION)
    model = ViTModel.from_pretrained(DINO_ID, revision=DINO_REVISION, add_pooling_layer=False)
    return processor, model.to(device).eval(), device


def dino_embed(images: Sequence[np.ndarray]) -> np.ndarray:
    """One unit-length 384-d embedding (the class token) per uint8 sRGB image."""
    import torch

    processor, model, device = _dino_model()
    batch = processor(images=list(images), return_tensors="pt").to(device)
    with torch.inference_mode():
        embeddings = model(**batch).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(embeddings, dim=1).cpu().numpy()

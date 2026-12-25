"""Semantic classes per pixel: sky, skin, foliage, water, buildings, other.

nvidia/segformer-b2-finetuned-ade-512-512 (research licence), loaded on first use; its label names
are grouped into ours. "skin" is its person class where the colour is also skin coloured.
"""

import functools
import hashlib
import tempfile
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tools.profile import check_image

MODEL_ID = "nvidia/segformer-b2-finetuned-ade-512-512"
REVISION = "de01bae28967510f9ddd496c60a969357195400c"
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "segments"
CLASSES = ("sky", "skin", "foliage", "water", "buildings", "other")
GROUPS = {  # our class -> ADE20K label names
    "sky": {"sky"},
    "skin": {"person"},
    "foliage": {"tree", "grass", "plant", "flower", "palm", "field"},
    "water": {"water", "sea", "river", "lake", "waterfall", "swimming pool", "fountain"},
    "buildings": {"building", "house", "skyscraper", "tower", "hovel"},
}
SKIN_CR, SKIN_CB = (133, 173), (77, 127)  # skin in YCrCb (Chai and Ngan 1999)


def class_of(label: str) -> int:
    name = label.split(";")[0].strip()
    for group, names in GROUPS.items():
        if name in names:
            return CLASSES.index(group)
    return CLASSES.index("other")


def skin_coloured(image: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycrcb[..., 1], ycrcb[..., 2]
    return (cr >= SKIN_CR[0]) & (cr <= SKIN_CR[1]) & (cb >= SKIN_CB[0]) & (cb <= SKIN_CB[1])


@functools.cache
def _model() -> tuple:  # (processor, model, device name)
    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID, revision=REVISION)
    return processor, model.to(device).eval(), device


def ade_labels(image: np.ndarray) -> tuple[np.ndarray, dict[int, str]]:
    """(HxW ADE20K label ids, id -> name)."""
    import torch

    processor, model, device = _model()
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    ids = processor.post_process_semantic_segmentation(outputs, target_sizes=[image.shape[:2]])[0]
    return ids.cpu().numpy(), model.config.id2label


def segment(
    image: np.ndarray, *, labeller: Callable = ade_labels, cache_dir: Path | None = CACHE_DIR
) -> np.ndarray:
    """HxW uint8 of indices into CLASSES; cached on disk by the pixels."""
    check_image(image)
    cached = None
    if cache_dir is not None:
        key = hashlib.sha256(f"{MODEL_ID}{REVISION}{image.shape}".encode() + image.tobytes())
        cached = cache_dir / f"{key.hexdigest()}.png"
        if cached.exists():
            with Image.open(cached) as stored:
                return np.array(stored)
    ids, names = labeller(image)
    lookup = np.zeros(max(names) + 1, np.uint8)
    for number, name in names.items():
        lookup[number] = class_of(name)
    classes = lookup[ids]
    skin = CLASSES.index("skin")
    classes[(classes == skin) & ~skin_coloured(image)] = CLASSES.index("other")
    if cached is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=cache_dir, prefix=f".{cached.stem}.", suffix=".tmp", delete=False
            ) as handle:
                tmp_path = Path(handle.name)
            Image.fromarray(classes).save(tmp_path, format="PNG")
            tmp_path.replace(cached)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
    return classes

"""local_edit: an instruction editor whose result is pasted back only inside the mask.

The editor is MagicBrush's InstructPix2Pix (vinesmsuic/magicbrush-jul7, linked from the official
MagicBrush README), with the pipeline's default safety checker.
"""

import functools
from collections.abc import Callable

import cv2
import numpy as np
from PIL import Image

from tools.profile import check_image

MODEL_ID = "vinesmsuic/magicbrush-jul7"
REVISION = "d75a9f18439f67dbdc0ab113036f491ce2256c53"
STEPS, TEXT_GUIDANCE, IMAGE_GUIDANCE = 20, 7.5, 1.5
FEATHER = 0.01  # soft rim inside the mask, as a fraction of the long side


class EditRefused(RuntimeError):
    """The safety checker blanked the editor's output."""


@functools.cache
def _pipeline():
    import torch
    from diffusers import (
        EulerAncestralDiscreteScheduler,
        StableDiffusionInstructPix2PixPipeline,
    )

    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float16
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_model_cpu_offload()  # the VLM holds 6 GB of the same GPU
    return pipe


def magicbrush_edit(image: np.ndarray, instruction: str, seed: int) -> np.ndarray:
    """The whole image edited; a result the safety checker flags is refused."""
    import torch

    output = _pipeline()(
        instruction,
        image=Image.fromarray(image),
        num_inference_steps=STEPS,
        guidance_scale=TEXT_GUIDANCE,
        image_guidance_scale=IMAGE_GUIDANCE,
        generator=torch.Generator("cpu").manual_seed(seed),
    )
    if output.nsfw_content_detected and output.nsfw_content_detected[0]:
        raise EditRefused("the safety checker refused this edit")
    return np.array(output.images[0].convert("RGB"))


def inside_weight(mask: np.ndarray) -> np.ndarray:
    """1 in the mask, fading to 0 at its rim; exactly 0 everywhere outside it."""
    width = max(1.0, FEATHER * max(mask.shape))
    padded = np.pad(mask.astype(np.uint8), 1, mode="edge")  # the image border is not a rim
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    return np.clip(distance / width, 0, 1)


def composite(image: np.ndarray, edited: np.ndarray, mask: np.ndarray) -> np.ndarray:
    weight = inside_weight(mask)[..., None]
    mixed = np.rint(image + weight * (edited.astype(np.float32) - image)).astype(np.uint8)
    return np.where(mask[..., None], mixed, image)


def local_edit(
    image: np.ndarray,
    instruction: str,
    mask: np.ndarray,
    *,
    seed: int = 0,
    editor: Callable = magicbrush_edit,
) -> np.ndarray:
    """Edit by instruction inside `mask` (HxW bool); every pixel outside stays byte-identical."""
    check_image(image)
    if not instruction.strip():
        raise ValueError("local_edit needs an instruction")
    if mask.dtype != bool or mask.shape != image.shape[:2] or not mask.any():
        raise ValueError("local_edit needs a non-empty bool mask of the image's size")
    edited = editor(image, instruction, seed)
    if edited.shape != image.shape:
        edited = cv2.resize(edited, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC)
    return composite(image, edited, mask)

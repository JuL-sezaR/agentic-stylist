"""B2, the single-pass baseline: one VLM call picks the tools and settings, applied once."""

import hashlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from agent import vlm
from tools.color import hist_match, moment_match, param_edit
from tools.profile import StyleProfile, colour_stats, lab_stats
from tools.schemas import HistMatch, MomentMatch, ParamEdit

PROMPT = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "b2.txt"
LONG_EDGE = 448  # what the model sees, so that all images fit its context
REFS_SHOWN = 3  # the numbers describe all references; the model sees the first few


class Plan(BaseModel):
    observed_difference: str
    calls: list[HistMatch | MomentMatch | ParamEdit] = Field(min_length=1, max_length=3)


def apply_calls(image: np.ndarray, calls: Sequence[Mapping], profile: StyleProfile) -> np.ndarray:
    for call in calls:
        settings = {name: value for name, value in call.items() if name != "tool"}
        if call["tool"] == "param_edit":
            image = param_edit(image, **settings)
        else:
            match = {"hist_match": hist_match, "moment_match": moment_match}[call["tool"]]
            image = match(image, profile, **settings)
    return image


def _small_copy(image: np.ndarray, folder: Path) -> Path:
    """`image` as a PNG of at most LONG_EDGE, named by its pixels."""
    name = hashlib.sha256(f"{image.shape}{LONG_EDGE}".encode() + image.tobytes()).hexdigest()
    path = folder / f"{name}.png"
    if not path.exists():
        picture = Image.fromarray(image)
        picture.thumbnail((LONG_EDGE, LONG_EDGE))
        folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        picture.save(partial, format="PNG")
        partial.replace(path)  # no half-written image is ever reused
    return path


def _numbers(stats: Mapping[str, float], sign: str = "") -> str:
    return ", ".join(f"{name.replace('_', ' ')} {value:{sign}.1f}" for name, value in stats.items())


def build_prompt(image: np.ndarray, profile: StyleProfile, shown: int) -> str:
    photo, references = colour_stats(image), lab_stats(profile.sample)
    difference = {name: references[name] - photo[name] for name in photo}
    return PROMPT.read_text("utf-8").format(
        last=shown + 1,
        photo=_numbers(photo),
        references=_numbers(references),
        difference=_numbers(difference, "+"),
    )


def run_b2(
    image: np.ndarray,
    refs: Sequence[np.ndarray],
    profile: StyleProfile,
    *,
    cache_dir: Path = vlm.CACHE_DIR,
) -> tuple[np.ndarray, dict]:
    """(edited image, trace). An invalid reply leaves the image unchanged and says so."""
    shown = list(refs[:REFS_SHOWN])
    paths = [_small_copy(picture, cache_dir / "images") for picture in [image, *shown]]
    try:
        prompt = build_prompt(image, profile, len(shown))
        plan = vlm.ask(paths, prompt, Plan, cache_dir=cache_dir, keep_invalid=True)
    except (ValidationError, RuntimeError) as error:  # RuntimeError: cut off at the context limit
        return image.copy(), {"valid": False, "error": f"{type(error).__name__}: {error}"}
    return apply_calls(image, plan["calls"], profile), {"valid": True, **plan}

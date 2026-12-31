"""B2, the single-pass baseline: one VLM call picks the tools and settings, applied once."""

import hashlib
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from agent import vlm
from tools.profile import StyleProfile, colour_stats, lab_stats
from tools.registry import apply_call
from tools.schemas import HistMatch, MomentMatch, ParamEdit

PROMPT = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "b2.txt"
LONG_EDGE = 448  # what the model sees, so that all images fit its context
REFS_SHOWN = 3  # the numbers describe all references; the model sees the first few


class Plan(BaseModel):
    observed_difference: str
    calls: list[HistMatch | MomentMatch | ParamEdit] = Field(min_length=1, max_length=3)


def apply_calls(image: np.ndarray, calls: Sequence[Mapping], profile: StyleProfile) -> np.ndarray:
    for call in calls:
        image = apply_call(image, call, profile)
    return image


def small_copy(image: np.ndarray, folder: Path) -> Path:
    """`image` as a PNG of at most LONG_EDGE, named by its pixels."""
    name = hashlib.sha256(f"{image.shape}{LONG_EDGE}".encode() + image.tobytes()).hexdigest()
    path = folder / f"{name}.png"
    if not path.exists():
        picture = Image.fromarray(image)
        picture.thumbnail((LONG_EDGE, LONG_EDGE))
        folder.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=folder, prefix=f".{name}.", suffix=".tmp", delete=False
            ) as handle:
                tmp_path = Path(handle.name)
            picture.save(tmp_path, format="PNG")
            tmp_path.replace(path)  # no half-written image is ever reused
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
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
    if not refs:
        raise ValueError("refs must not be empty")
    shown = list(refs[:REFS_SHOWN])
    paths = [small_copy(picture, cache_dir / "images") for picture in [image, *shown]]
    try:
        prompt = build_prompt(image, profile, len(shown))
        plan = vlm.ask(paths, prompt, Plan, cache_dir=cache_dir, keep_invalid=True)
    except (ValidationError, vlm.NoAnswer) as error:  # NoAnswer: cut off, or empty
        return image.copy(), {"valid": False, "error": f"{type(error).__name__}: {error}"}
    return apply_calls(image, plan["calls"], profile), {"valid": True, **plan}

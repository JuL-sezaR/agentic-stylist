"""The VLM judge: what a person would complain about. It may lower acceptance, never raise it."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from agent import vlm
from agent.b2 import REFS_SHOWN, small_copy
from agent.issues import ISSUES

PROMPT = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "judge.txt"
# the lowest verdict that lets the loop accept, set so that expert C's own retouches pass
# (dev ids 1 to 10: style_match 2, naturalness 3 to 4; docs/decisions.md)
MIN_STYLE, MIN_NATURAL = 2, 3


class Verdict(BaseModel):  # the model writes the fields in this order: look first, then score
    comparison: str
    issues: list[Literal[tuple(ISSUES)]] = Field(max_length=5)
    suggested_fix: str
    style_match: int = Field(ge=1, le=5)
    naturalness: int = Field(ge=1, le=5)


def judge(
    original: np.ndarray,
    result: np.ndarray,
    refs: Sequence[np.ndarray],
    *,
    cache_dir: Path = vlm.CACHE_DIR,
) -> dict:
    """{"valid": True, style_match, naturalness, issues, suggested_fix}, or why it is not valid."""
    if not refs:
        raise ValueError("refs must not be empty")
    pictures = [original, result, *refs[:REFS_SHOWN]]
    paths = [small_copy(picture, cache_dir / "images") for picture in pictures]
    prompt = PROMPT.read_text("utf-8").format(last=len(pictures))
    try:
        verdict = vlm.ask(paths, prompt, Verdict, cache_dir=cache_dir, keep_invalid=True)
    except (ValidationError, vlm.NoAnswer) as error:  # NoAnswer: cut off, or empty
        return {"valid": False, "error": f"{type(error).__name__}: {error}"}
    return {"valid": True, **verdict}


def accepts(verdict: dict | None) -> bool:
    """No usable verdict is no veto: the numeric critic has already passed the result."""
    if not verdict or not verdict["valid"]:
        return True
    return verdict["style_match"] >= MIN_STYLE and verdict["naturalness"] >= MIN_NATURAL


def damaged(verdict: dict | None) -> bool:
    """The judge's lowest naturalness: such a result is never kept."""
    return bool(verdict and verdict["valid"] and verdict["naturalness"] == 1)

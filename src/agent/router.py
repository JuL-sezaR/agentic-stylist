"""The one entry point: style from references, an instruction edit, or both (style first)."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

from agent import instruct as instruction_path
from agent import vlm
from agent.b2 import small_copy
from agent.loop import run_agent
from tools.fullres import downscale, transfer, transfer_local
from tools.profile import build_style_profile, check_image

PROMPT = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "route.txt"
STYLE_START = {"tool": "moment_match", "alpha": 0.25}  # docs/decisions.md


class Route(BaseModel):
    mode: Literal["style", "instruction", "both"]
    target: str


def ask_route(
    image: np.ndarray, instruction: str, has_refs: bool, *, cache_dir: Path = vlm.CACHE_DIR
) -> dict:
    references = "They also gave reference photos." if has_refs else "They gave no reference photos."
    prompt = PROMPT.read_text("utf-8").format(instruction=instruction, references=references)
    return vlm.ask([small_copy(image, cache_dir / "images")], prompt, Route, cache_dir=cache_dir)


def run_style(image: np.ndarray, refs: Sequence[np.ndarray]) -> tuple[np.ndarray, dict]:
    """The agent on a small copy; its colour edit is then repeated on `image` itself."""
    small, refs = downscale(image), [downscale(ref) for ref in refs]
    result, trace = run_agent(small, refs, build_style_profile(refs), start=STYLE_START, steered=True)
    return transfer(image, small, result), trace


def run_edit(image: np.ndarray, instruction: str, target: str) -> tuple[np.ndarray, dict]:
    """The instruction loop on a small copy; only the edited region is upsampled into `image`."""
    small = downscale(image)
    result, trace = instruction_path.instruct(small, instruction, target)
    return transfer_local(image, small, result), trace


def run_request(
    image: np.ndarray,
    *,
    refs: Sequence[np.ndarray] = (),
    instruction: str | None = None,
    route: Callable = ask_route,
    style: Callable = run_style,
    instruct: Callable = run_edit,
) -> tuple[np.ndarray, dict]:
    """(result, trace). The model is asked for the mode only when references and an instruction
    are both given; with an instruction alone it only names the target."""
    check_image(image)
    instruction = (instruction or "").strip()
    if not refs and not instruction:
        raise ValueError("give reference photos, an instruction, or both")
    mode, target = "style", ""
    if instruction:
        answer = route(image, instruction, bool(refs))
        mode, target = answer["mode"] if refs else "instruction", answer["target"].strip()
        if mode != "style" and not target:
            raise ValueError(f"could not tell what {instruction!r} should change")
    trace = {"mode": mode, "instruction": instruction, "target": target}
    result = image
    if mode in ("style", "both"):
        result, trace["style"] = style(result, refs)
    if mode in ("instruction", "both"):
        result, trace["edit"] = instruct(result, instruction, target)
    return result, trace

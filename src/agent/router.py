"""The one entry point: style from references, an instruction edit, or both (style first)."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ValidationError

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
    return vlm.ask(
        [small_copy(image, cache_dir / "images")],
        prompt,
        Route,
        cache_dir=cache_dir,
        keep_invalid=True,
    )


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
    """(result, trace). With an instruction alone, the model only names the target and the mode is
    "instruction". When both references and an instruction are given, "instruction" is promoted to
    "both" so supplied references are never silently dropped, while "style" remains "style"."""
    check_image(image)
    instruction = (instruction or "").strip()
    if not refs and not instruction:
        raise ValueError("give reference photos, an instruction, or both")
    mode, target, route_calls, raw_mode = "style", "", 0, None
    if instruction:
        route_calls = 1
        try:
            answer = route(image, instruction, bool(refs))
        except (ValidationError, vlm.NoAnswer) as error:
            raise RuntimeError(f"routing VLM reply was invalid: {error}") from error
        raw_mode = answer["mode"]
        mode = ("both" if raw_mode == "instruction" else raw_mode) if refs else "instruction"
        target = answer["target"].strip()
        if mode != "style" and not target:
            raise ValueError(f"could not tell what {instruction!r} should change")
    trace = {"mode": mode, "instruction": instruction, "target": target}
    if raw_mode is not None:
        trace["routed"] = raw_mode
    result = image
    if mode in ("style", "both"):
        result, trace["style"] = style(result, refs)
    if mode in ("instruction", "both"):
        result, trace["edit"] = instruct(result, instruction, target)
    trace["model_calls"] = (
        route_calls
        + trace.get("style", {}).get("model_calls", 0)
        + trace.get("edit", {}).get("model_calls", 0)
    )
    return result, trace

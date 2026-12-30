"""The independent judge of experiment 3: a local VLM from another family than the critic.

The critic and planner are Qwen, so the referee must not be. It compares the two systems twice with
the pictures swapped, and only a choice that survives the swap counts; anything else is a tie. It
also marks each system alone, the untouched photo included: a referee that marks that one high on
"instruction done" is no measure (experiment 2's judge did).
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from agent import vlm
from agent.b2 import REFS_SHOWN, small_copy

MODEL = "ministral-3:8b"  # Mistral AI, 6.0 GB, docs/models.md
PROMPTS = Path(__file__).resolve().parents[2] / "configs" / "prompts"
MARKS = ("instruction_done", "style_match", "naturalness")


class Choice(BaseModel):  # the model writes the fields in this order: look first, then choose
    comparison: str
    better: Literal["A", "B"]


class Marks(BaseModel):
    comparison: str
    instruction_done: int = Field(ge=1, le=5)
    style_match: int = Field(ge=1, le=5)
    naturalness: int = Field(ge=1, le=5)


def check_family(model: str) -> None:
    if "qwen" in model.lower():
        raise ValueError(f"{model} is from the critic's own family; the referee must not be")


def _ask(
    prompt: str,
    schema: type[BaseModel],
    pictures: Sequence[np.ndarray],
    instruction: str,
    model: str,
    cache_dir: Path,
) -> dict:
    check_family(model)
    paths = [small_copy(picture, cache_dir / "images") for picture in pictures]
    last = len(pictures)
    first_result = last - 1 if schema is Choice else last
    text = (PROMPTS / prompt).read_text("utf-8").format(
        instruction=instruction, last_ref=first_result - 1, first_result=first_result, last=last
    )
    try:
        reply = vlm.ask(paths, text, schema, model=model, cache_dir=cache_dir, keep_invalid=True)
    except (ValidationError, vlm.NoAnswer) as error:
        return {"valid": False, "error": f"{type(error).__name__}: {error}"}
    return {"valid": True, **reply}


def ask_choice(
    original: np.ndarray,
    refs: Sequence[np.ndarray],
    first: np.ndarray,
    second: np.ndarray,
    instruction: str,
    *,
    model: str = MODEL,
    cache_dir: Path = vlm.CACHE_DIR,
) -> dict:
    pictures = [original, *refs[:REFS_SHOWN], first, second]
    return _ask("referee_pair.txt", Choice, pictures, instruction, model, cache_dir)


def ask_marks(
    original: np.ndarray,
    refs: Sequence[np.ndarray],
    result: np.ndarray,
    instruction: str,
    *,
    model: str = MODEL,
    cache_dir: Path = vlm.CACHE_DIR,
) -> dict:
    pictures = [original, *refs[:REFS_SHOWN], result]
    return _ask("referee_marks.txt", Marks, pictures, instruction, model, cache_dir)


def compare_pair(
    original: np.ndarray,
    refs: Sequence[np.ndarray],
    agent: np.ndarray,
    baseline: np.ndarray,
    instruction: str,
    *,
    choose: Callable = ask_choice,
) -> dict:
    """`agent_win` is 1, 0, or 0.5 for a tie. `agent_first` and `agent_second` are the choices with
    the agent's picture as A and as B."""
    if np.array_equal(agent, baseline):
        return {"agent_first": "same", "agent_second": "same", "agent_win": 0.5}

    def chosen(reply: dict, agent_letter: str) -> str:
        if not reply["valid"]:
            return "invalid"
        return "agent" if reply["better"] == agent_letter else "single_pass"

    first = chosen(choose(original, refs, agent, baseline, instruction), "A")
    second = chosen(choose(original, refs, baseline, agent, instruction), "B")
    win = 0.5
    if first == second and first != "invalid":
        win = float(first == "agent")
    return {"agent_first": first, "agent_second": second, "agent_win": win}

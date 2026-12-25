"""The instruction path: ground the target, edit inside the mask, check, retry with another knob."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from agent import vlm
from agent.b2 import small_copy
from agent.issues import INSTRUCTION_ISSUES
from eval.instruction import leakage, text_score
from tools.edit import EditRefused, local_edit
from tools.ground import GROW, ground

PROMPT = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "instruction_judge.txt"
ATTEMPTS = 3
MIN_DONE, ACCEPT_DONE = 3, 4  # a lower verdict is never returned; this one ends the loop
WIDE = 4  # times GROW: more room when nothing visible happened


class EditVerdict(BaseModel):  # the model writes the fields in this order: look first, then score
    comparison: str
    issues: list[Literal[tuple(INSTRUCTION_ISSUES)]] = Field(max_length=3)
    target: str
    instruction_done: int = Field(ge=1, le=5)


def judge_edit(
    original: np.ndarray, result: np.ndarray, instruction: str, *, cache_dir: Path = vlm.CACHE_DIR
) -> dict:
    paths = [small_copy(picture, cache_dir / "images") for picture in (original, result)]
    prompt = PROMPT.read_text("utf-8").format(instruction=instruction)
    try:
        verdict = vlm.ask(paths, prompt, EditVerdict, cache_dir=cache_dir, keep_invalid=True)
    except (ValidationError, RuntimeError) as error:  # RuntimeError: cut off at the context limit
        return {"valid": False, "error": f"{type(error).__name__}: {error}"}
    return {"valid": True, **verdict}


def edit_loop(
    image: np.ndarray,
    instruction: str,
    target: str,
    *,
    ground_fn: Callable = ground,  # (image, phrase, grow=) -> bool mask
    edit_fn: Callable = local_edit,  # (image, instruction, mask, seed=) -> image
    judge_fn: Callable | None = None,  # (original, result) -> verdict
    score_fn: Callable | None = None,  # (image, mask, text) -> float, for the trace
    attempts: int = ATTEMPTS,
) -> tuple[np.ndarray, dict]:
    """(result, trace): the best attempt the judge rates at least MIN_DONE, else the input."""
    judge_fn = judge_fn or (lambda original, result: judge_edit(original, result, instruction))
    phrase, grow = target, GROW
    best, best_round, best_rank = image.copy(), 0, None
    rounds, calls, reason = [], 0, "round_budget"
    for number in range(1, attempts + 1):
        entry = {"round": number, "target": phrase, "seed": number - 1, "grow": grow}
        rounds.append(entry)
        mask = ground_fn(image, phrase, grow=grow)
        if not mask.any():
            entry["decision"], reason = "target not found", "target_not_found"
            break
        try:
            result = edit_fn(image, instruction, mask, seed=number - 1)
        except EditRefused as error:
            entry["decision"] = str(error)
            continue
        verdict = judge_fn(image, result)
        calls += 1
        entry |= {"mask_share": float(mask.mean()), "leakage": leakage(image, result, mask)}
        entry["judge"] = verdict
        if score_fn:
            entry["clip_inside"] = [score_fn(picture, mask, instruction) for picture in (image, result)]
        done = verdict["instruction_done"] if verdict["valid"] else 0
        issues = verdict["issues"] if verdict["valid"] else []
        rank = done - len(issues)
        entry["decision"] = f"rated {done}/5, issues: {', '.join(issues) or 'none'}"
        if done >= MIN_DONE and (best_rank is None or rank > best_rank):
            best, best_round, best_rank = result, number, rank
        if done >= ACCEPT_DONE and not issues:
            reason = "accepted"
            break
        if "wrong_object" in issues and verdict.get("target", "").strip():
            phrase = verdict["target"].strip()
        grow = 0.0 if "leaked_edit" in issues else GROW * (WIDE if "not_done" in issues else 1)
    note = f"returned the result of round {best_round}"
    if best_round == 0:
        note = "no attempt carried the instruction out: returned the photo unchanged"
    return best, {
        "rounds": rounds,
        "stop_reason": reason,
        "returned_round": best_round,
        "note": note,
        "model_calls": calls,
    }


def instruct(image: np.ndarray, instruction: str, target: str) -> tuple[np.ndarray, dict]:
    """The loop with the real grounding, editor, judge and CLIP score."""
    return edit_loop(image, instruction, target, score_fn=text_score)

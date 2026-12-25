"""The instruction path: ground the target, edit inside the mask, ask the judge, retry with another
knob. The judge cannot tell a good edit from a bad one (week 4 review), so what comes back is a best
attempt for a person to check, never a verified or accepted edit."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from agent import vlm
from agent.b2 import LONG_EDGE, small_copy
from agent.issues import INSTRUCTION_ISSUES
from eval.instruction import leakage, text_score
from tools.edit import EditRefused, local_edit
from tools.ground import GROW, ground

PROMPT = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "instruction_judge.txt"
ATTEMPTS = 3
# a lower "done" is never returned; "done" and "naturalness" both this high, and nothing named wrong,
# end the loop early
MIN_DONE, STOP_AT = 3, 4
LABEL = "best attempt, please check"
WIDE = 4  # times GROW: more room when nothing visible happened


class EditVerdict(BaseModel):  # the model writes the fields in this order: look first, then score
    comparison: str
    defects: list[str] = Field(max_length=5)
    issues: list[Literal[tuple(INSTRUCTION_ISSUES)]] = Field(max_length=3)
    target: str
    instruction_done: int = Field(ge=1, le=5)
    naturalness: int = Field(ge=1, le=5)


def crop_around(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The mask's bounding box with a margin, enlarged to what the model sees. On whole photos the
    judge said a ball had turned blue when only a speck beside it had."""
    rows, columns = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    down, across = (rows[-1] - rows[0]) // 5, (columns[-1] - columns[0]) // 5
    part = image[
        max(rows[0] - down, 0) : rows[-1] + down + 1,
        max(columns[0] - across, 0) : columns[-1] + across + 1,
    ]
    scale = LONG_EDGE / max(part.shape[:2])
    size = (max(1, round(part.shape[1] * scale)), max(1, round(part.shape[0] * scale)))
    return cv2.resize(part, size, interpolation=cv2.INTER_CUBIC)


def judge_edit(
    original: np.ndarray, result: np.ndarray, instruction: str, *, cache_dir: Path = vlm.CACHE_DIR
) -> dict:
    paths = [small_copy(picture, cache_dir / "images") for picture in (original, result)]
    prompt = PROMPT.read_text("utf-8").format(instruction=instruction)
    try:
        verdict = vlm.ask(paths, prompt, EditVerdict, cache_dir=cache_dir, keep_invalid=True)
    except (ValidationError, vlm.NoAnswer) as error:  # NoAnswer: cut off, or empty
        return {"valid": False, "error": f"{type(error).__name__}: {error}"}
    return {"valid": True, **verdict}


def edit_loop(
    image: np.ndarray,
    instruction: str,
    target: str,
    *,
    ground_fn: Callable = ground,  # (image, phrase, grow=) -> bool mask
    edit_fn: Callable = local_edit,  # (image, instruction, mask, seed=) -> image
    judge_fn: Callable | None = None,  # (original crop, result crop) -> verdict
    score_fn: Callable | None = None,  # (image, mask, text) -> float, for the trace
    attempts: int = ATTEMPTS,
) -> tuple[np.ndarray, dict]:
    """(result, trace): the attempt the judge rates best among those done at least MIN_DONE and not
    badly damaged, else the input."""
    judge_fn = judge_fn or (lambda original, result: judge_edit(original, result, instruction))
    phrase, grow = target, GROW
    best, best_round, best_rank = image.copy(), 0, None
    rounds, calls, refused, reason = [], 0, 0, "round_budget"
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
            refused += 1
            entry["decision"] = str(error)
            continue
        verdict = judge_fn(crop_around(image, mask), crop_around(result, mask))
        calls += 1
        entry |= {"mask_share": float(mask.mean()), "leakage": leakage(image, result, mask)}
        entry["judge"] = verdict
        if score_fn:
            entry["clip_inside"] = [score_fn(picture, mask, instruction) for picture in (image, result)]
        done, natural = 0, 0
        issues, defects = [], []
        if verdict["valid"]:
            done, natural = verdict["instruction_done"], verdict["naturalness"]
            issues, defects = verdict["issues"], verdict["defects"]
        rank = done + natural - len(issues) - bool(defects)
        entry["decision"] = (
            f"rated done {done}/5, natural {natural}/5, issues: {', '.join(issues) or 'none'}, "
            f"defects: {', '.join(defects) or 'none'}"
        )
        if done >= MIN_DONE and natural > 1 and (best_rank is None or rank > best_rank):
            best, best_round, best_rank = result, number, rank
        if min(done, natural) >= STOP_AT and not issues and not defects:
            reason = "early_stop"
            break
        if "wrong_object" in issues and verdict.get("target", "").strip():
            phrase = verdict["target"].strip()
        grow = 0.0 if "leaked_edit" in issues else GROW * (WIDE if "not_done" in issues else 1)
    note = f"{LABEL}: returned the result of round {best_round}"
    if best_round == 0:
        if refused > 0 and refused == len(rounds):
            note = "all attempts were refused by the safety checker: returned the photo unchanged"
        elif refused > 0:
            note = (
                f"no attempt carried the instruction out ({refused} refused by safety checker): "
                "returned the photo unchanged"
            )
        else:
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

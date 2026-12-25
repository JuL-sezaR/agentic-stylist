"""One planning step: the VLM sees the photo, the references and the numbers, and picks a call."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ValidationError

from agent import vlm
from agent.b2 import REFS_SHOWN, small_copy
from agent.issues import knob_lines
from eval.critic import TOLERANCE_SCALE, Look
from tools.schemas import HistMatch, MomentMatch, NoChange, OtTransfer, ParamEdit

PROMPT = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "planner.txt"
LABELS = {
    "dark": "dark end of lightness (5th percentile)",
    "median": "median lightness",
    "bright": "bright end of lightness (95th percentile)",
    "contrast": "contrast (spread of lightness)",
    "chroma": "colour strength (mean chroma)",
    "warmth": "warmth (mean b: + yellow, - blue)",
}


class Step(BaseModel):
    observed_difference: str
    action: NoChange | ParamEdit | MomentMatch | HistMatch | OtTransfer


def measured_table(stats: dict, look: Look) -> str:
    lines = []
    for name, label in LABELS.items():
        target, spread = look.target[name], TOLERANCE_SCALE * look.tolerance[name]
        low, high, value = target - spread, target + spread, stats[name]
        verdict = "raise it" if value < low else "lower it" if value > high else "matches"
        lines.append(f"- {label}: {value:.1f}, wanted {low:.1f} to {high:.1f} -> {verdict}")
    return "\n".join(lines)


def critique_text(critique: dict | None) -> str:
    """What the critic and the judge said about the last attempt."""
    if not critique:
        return "nothing tried yet"
    report, verdict = critique["report"], critique["judge"]
    failed = [f"{name} {report[name]:.3g}" for name, ok in report["passes"].items() if not ok]
    lines = []
    if not critique["kept"]:  # else the model reads the notes as a description of IMAGE 1
        lines.append("- it was thrown away and IMAGE 1 does not include it; the notes are about it")
    if failed:
        lines.append(f"- over a hard limit: {', '.join(failed)}")
    if verdict and verdict["valid"]:
        lines.append(
            f"- a judge gave style match {verdict['style_match']}/5 and naturalness "
            f"{verdict['naturalness']}/5, issues: {', '.join(verdict['issues']) or 'none'}; "
            f"suggestion: {verdict['suggested_fix']}"
        )
    return "\n".join(lines) or "- no complaint"


def plan(
    current: np.ndarray,
    refs: Sequence[np.ndarray],
    look: Look,
    report: dict,
    critique: dict | None,
    history: Sequence[str],
    *,
    cache_dir: Path = vlm.CACHE_DIR,
) -> dict:
    """{"valid": True, observed_difference, action}, or why the reply is not valid."""
    pictures = [current, *refs[:REFS_SHOWN]]
    paths = [small_copy(picture, cache_dir / "images") for picture in pictures]
    prompt = PROMPT.read_text("utf-8").format(
        last=len(pictures),
        table=measured_table(report["stats"], look),
        critique=critique_text(critique),
        history="\n".join(f"- {line}" for line in history) or "nothing yet",
        knobs=knob_lines(),
    )
    try:
        step = vlm.ask(paths, prompt, Step, cache_dir=cache_dir, keep_invalid=True)
    except (ValidationError, RuntimeError) as error:  # RuntimeError: cut off at the context limit
        return {"valid": False, "error": f"{type(error).__name__}: {error}"}
    return {"valid": True, **step}

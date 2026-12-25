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

PROMPTS = Path(__file__).resolve().parents[2] / "configs" / "prompts"
PROMPT = PROMPTS / "planner.txt"
LABELS = {
    "dark": "dark end of lightness (5th percentile)",
    "median": "median lightness",
    "bright": "bright end of lightness (95th percentile)",
    "contrast": "contrast (spread of lightness)",
    "chroma": "colour strength (mean chroma)",
    "warmth": "warmth (mean b: + yellow, - blue)",
}


# the slider that moves each measured number; tint has none
KNOB_OF = {
    "dark": "shadows",
    "median": "exposure",
    "bright": "highlights",
    "contrast": "contrast",
    "chroma": "saturation",
    "warmth": "temperature",
}
KNOBS = (*KNOB_OF.values(), "tint")
MAX_KNOBS = 2


class Step(BaseModel):
    observed_difference: str
    action: NoChange | ParamEdit | MomentMatch | HistMatch | OtTransfer


class Description(BaseModel):
    description: str


def describe_refs(refs: Sequence[np.ndarray], *, cache_dir: Path = vlm.CACHE_DIR) -> str:
    """The look of the references in the model's own words (ablation: no reference numbers)."""
    paths = [small_copy(ref, cache_dir / "images") for ref in refs]
    prompt = (PROMPTS / "describe.txt").read_text("utf-8").format(count=len(paths))
    try:
        return vlm.ask(paths, prompt, Description, cache_dir=cache_dir, keep_invalid=True)[
            "description"
        ]
    except (ValidationError, RuntimeError):  # the planner still has the reference pictures
        return "(no description could be read)"


def measured_table(stats: dict, look: Look) -> str:
    lines = []
    for name, label in LABELS.items():
        target, spread = look.target[name], TOLERANCE_SCALE * look.tolerance[name]
        low, high, value = target - spread, target + spread, stats[name]
        verdict = "raise it" if value < low else "lower it" if value > high else "matches"
        lines.append(f"- {label}: {value:.1f}, wanted {low:.1f} to {high:.1f} -> {verdict}")
    return "\n".join(lines)


def steer(action: dict, stats: dict, look: Look) -> dict:
    """The model's slider sizes with the directions the numbers ask for, at most MAX_KNOBS of them.

    A slider whose number already matches goes to 0; an edit with nothing left is no_change.
    """
    if action["tool"] != "param_edit":
        return action
    wanted = {}
    for name, knob in KNOB_OF.items():
        target, spread = look.target[name], TOLERANCE_SCALE * look.tolerance[name]
        direction = int(stats[name] < target - spread) - int(stats[name] > target + spread)
        wanted[knob] = direction * abs(action[knob])
    kept = sorted((knob for knob in wanted if wanted[knob]), key=lambda k: -abs(wanted[k]))[:MAX_KNOBS]
    if not kept:
        return {"tool": "no_change"}
    return {**action, **{knob: wanted[knob] if knob in kept else 0.0 for knob in KNOBS}}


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
    words: str | None = None,
) -> dict:
    """{"valid": True, observed_difference, action}, or why the reply is not valid. With `words`
    the prompt carries that description and none of the numbers."""
    pictures = [current, *refs[:REFS_SHOWN]]
    paths = [small_copy(picture, cache_dir / "images") for picture in pictures]
    template = PROMPT
    if words is not None:
        template = PROMPTS / "planner_words.txt"
        history = [line.split(": style gap")[0] for line in history]
    prompt = template.read_text("utf-8").format(
        last=len(pictures),
        table="" if words is not None else measured_table(report["stats"], look),
        words=words,
        critique=critique_text(critique),
        history="\n".join(f"- {line}" for line in history) or "nothing yet",
        knobs=knob_lines(),
    )
    try:
        step = vlm.ask(paths, prompt, Step, cache_dir=cache_dir, keep_invalid=True)
    except (ValidationError, RuntimeError) as error:  # RuntimeError: cut off at the context limit
        return {"valid": False, "error": f"{type(error).__name__}: {error}"}
    return {"valid": True, **step}

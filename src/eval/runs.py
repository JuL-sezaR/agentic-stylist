"""Saved runs for the trace viewer: find them, load their pictures, write one card per round.

Two layouts: traces/runs/<name>/ from scripts/stylist.py (pictures and trace.json), and
traces/<experiment>/<id>.json from the runner, whose pictures are in data/ and results/.
"""

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image

from agent.instruct import LABEL
from agent.loop import describe


def _has_rounds(path: Path) -> bool:
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and "rounds" in data


def list_runs(root: Path) -> dict[str, Path]:
    """label -> trace file; the saved runs first. Baseline traces have no rounds and are left out."""
    traces = root / "traces"
    saved = {f"runs/{p.parent.name}": p for p in sorted(traces.glob("runs/*/trace.json"))}
    experiments = {
        f"{p.parent.name}/{p.stem}": p
        for p in sorted(traces.glob("*/*.json"))
        if (root / "results" / p.parent.name / "outputs" / f"{p.stem}.png").is_file()
        and _has_rounds(p)
    }
    return saved | experiments


def _read(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def load_run(path: Path, root: Path) -> dict:
    """{"input", "result", "refs", "trace"} of one trace file."""
    trace = json.loads(path.read_text("utf-8"))
    if path.name == "trace.json":
        folder = path.parent
        refs = sorted(folder.glob("ref*.png"))
        picture, result = folder / "input.png", folder / "result.png"
    else:
        images = root / "data" / "fivek" / "srgb"
        refs = [images / "expert_c" / f"{name}.png" for name in trace.get("references", [])]
        picture = images / "input" / f"{path.stem}.png"
        result = root / "results" / path.parent.name / "outputs" / f"{path.stem}.png"
    return {
        "input": _read(picture),
        "result": _read(result),
        "refs": [_read(ref) for ref in refs],
        "trace": trace,
    }


def _judge(verdict: Mapping | None) -> str:
    if not verdict:
        return "not asked"
    if not verdict["valid"]:
        return f"invalid reply ({verdict['error'].splitlines()[0]})"
    if "instruction_done" in verdict:
        natural = verdict.get("naturalness")  # not asked before the week 4 review
        issues = ", ".join(verdict["issues"]) or "none"
        defects = ", ".join(verdict.get("defects", [])) or "none"
        return (
            f"done {verdict['instruction_done']}/5, issues: {issues}"
            + (f", natural {natural}/5, defects: {defects}" if natural else "")
        )
    return (
        f"style {verdict['style_match']}/5, natural {verdict['naturalness']}/5, issues: "
        f"{', '.join(verdict['issues']) or 'none'}; {verdict['suggested_fix']}"
    )


def _edit_cost(report: Mapping) -> float | None:
    """What the critic charged for the edit: the score is -(style distance) - (edit cost).
    None for the ablation where the judge's marks are the score; it checks no limits."""
    if not report["passes"]:
        return None
    return max(-report["score"] - report["style_distance"], 0.0)  # no "-0.000" from rounding


def _why_not_better(report: Mapping, best: Mapping) -> str | None:
    """Why the score of an eligible edit did not beat the best image so far, in words."""
    cost, best_cost = _edit_cost(report), _edit_cost(best)
    if cost is None or best_cost is None:
        return None
    gap, best_gap = report["style_distance"], best["style_distance"]
    gain, extra = best_gap - gap, cost - best_cost
    change = f"{best_gap:.3f} -> {gap:.3f}"
    if gain > 0:
        return (
            f"the style gap fell {change} (by {gain:.3f}), but the edit cost rose by {extra:.3f}, "
            "no less than that gain"
        )
    reason = f"the style gap {'rose' if gain < 0 else 'did not change:'} {change}"
    if extra < 0:
        return f"{reason}, and the edit cost fell by only {-extra:.3f}"
    return f"{reason}, and the edit cost rose by {extra:.3f}"


def _start_lines(part: Mapping) -> list[str]:
    if part.get("started_from") != "start":  # the loop began from the photo itself
        return []
    start = part["start"]
    return [
        "**Start:** a light colour match to the references was applied before round 1 "
        f"(style gap {start['style_distance']:.2f}, edit size {start['edit_size']:.1f})",
        "",
    ]


def _style_cards(part: Mapping) -> list[str]:
    lines, best = _start_lines(part), part.get("start")
    for entry in part["rounds"]:
        lines += _style_card(entry, best)
        if entry["decision"].startswith("kept"):
            best = entry.get("report", best)
    return lines


def _style_card(entry: Mapping, best: Mapping | None) -> list[str]:
    title = describe(entry["action"]) if "action" in entry else "no readable plan"
    lines = [f"#### Round {entry['round']}: {title}"]
    lines.append(f"- planner saw: {entry.get('observed_difference') or entry.get('error', '')}")
    if entry.get("proposed", entry.get("action")) != entry.get("action"):
        proposed = describe(entry["proposed"])
        lines.append(f"- model proposed: {proposed}; the numbers set each slider's direction")
    if "report" in entry:
        report = entry["report"]
        failed = [name for name, ok in report["passes"].items() if not ok]
        cost = _edit_cost(report)
        lines.append(
            f"- critic: score {report['score']:.3f}, style distance "
            f"{report['style_distance']:.2f}, edit size {report['edit_size']:.1f}"
            + (f", edit cost {cost:.3f}" if cost is not None else "")
            + (f", FAILED {', '.join(failed)}" if failed else "")
        )
        lines.append(f"- judge: {_judge(entry.get('judge'))}")
    lines.append(f"- decision: **{entry['decision']}**")
    if entry["decision"].startswith("not better") and best and "report" in entry:
        if why := _why_not_better(entry["report"], best):
            lines.append(f"- why: {why}")
    return lines


def _edit_cards(part: Mapping) -> list[str]:
    return [line for entry in part["rounds"] for line in _edit_card(entry)]


def _edit_card(entry: Mapping) -> list[str]:
    lines = [f"#### Round {entry['round']}: local_edit on “{entry['target']}”"]
    lines.append(f"- seed {entry['seed']}, mask grown by {entry['grow']:.3f}")
    if "mask_share" in entry:
        lines.append(f"- mask {entry['mask_share']:.1%}, leakage {entry['leakage']:.2f}")
    if "clip_inside" in entry:
        before, after = entry["clip_inside"]
        lines.append(f"- CLIP in mask {before:.3f} -> {after:.3f}")
    if "judge" in entry:
        lines.append(f"- judge: {_judge(entry['judge'])}")
    return [*lines, f"- decision: **{entry['decision']}**"]


def _edit_outcome(part: Mapping) -> tuple[str, str]:
    """(stop reason, note) of an edit. Old traces said "accepted"; no edit is shown as that."""
    reason, note = part["stop_reason"], part["note"]
    if part.get("returned_round") and not note.startswith(LABEL):
        note = f"{LABEL}: {note}"
    return ("early_stop" if reason == "accepted" else reason), note


def cards(trace: Mapping) -> str:
    """Markdown: the parts of a run, each with its starting step and one card per round."""
    if "mode" in trace:
        parts = [("Style", trace.get("style"), _style_cards), ("Edit", trace.get("edit"), _edit_cards)]
        lines = [f"**mode: {trace['mode']}** {trace.get('instruction') or ''}"]
    else:
        parts, lines = [("Style", trace, _style_cards)], []
    for title, part, write in parts:
        if not part:
            continue
        outcome = _edit_outcome(part) if write is _edit_cards else (part["stop_reason"], part["note"])
        lines.append(f"### {title}: {outcome[0]} ({outcome[1]})")
        lines += write(part)
    return "\n".join(lines)

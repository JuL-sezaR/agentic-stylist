"""The agent: plan, act, check, then stop or go again. Returns the best eligible state seen."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agent import judge as vlm_judge
from agent import planner, vlm
from eval import critic as numeric
from eval import metrics
from tools.profile import StyleProfile
from tools.registry import apply_call


@dataclass(frozen=True)
class Budget:
    rounds: int = 4
    calls: int = 8  # planner and judge requests together
    epsilon: float = 0.02  # a smaller gain in score is no progress
    patience: int = 2  # rounds without progress before stopping


def describe(call: dict) -> str:
    settings = ", ".join(f"{name} {value}" for name, value in call.items() if name != "tool" and value)
    return f"{call['tool']}({settings})"


def outcome(report: dict, best: dict) -> str:
    """The decision, with what the planner needs to choose better next time."""
    if not report["eligible"]:
        failed = ", ".join(name for name, ok in report["passes"].items() if not ok)
        return f"rejected, over a hard limit: {failed}"
    verdict = "kept" if report["score"] > best["score"] else "not better"
    return (
        f"{verdict}: style gap {best['style_distance']:.2f} -> {report['style_distance']:.2f} "
        f"(0 is matched), edit size {report['edit_size']:.1f}, "
        f"score {report['score']:.3f} against {best['score']:.3f}"
    )


def run_loop(
    image: np.ndarray,
    *,
    plan: Callable,  # (best image, its report, last critique, history) -> step
    critic: Callable,  # (result) -> report
    judge: Callable | None,  # (result) -> verdict; None: the numbers decide alone
    apply: Callable,  # (image, call) -> image
    budget: Budget = Budget(),
    start_image: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """(result, trace). Every call is applied to the best image so far; the first is `start_image`
    if it passes the hard limits, else the input."""
    best, best_report, started_from, best_round = image.copy(), None, "input", 0
    if start_image is not None and (report := critic(start_image))["eligible"]:
        best, best_report, started_from = start_image.copy(), report, "start"
    start = best_report = best_report or critic(best)
    rounds: list[dict] = []
    history: list[str] = []
    tried_on_best: set[str] = set()
    critique, calls, stall = None, 0, 0
    reason = "accepted" if start["matched"] else None
    while reason is None:
        number = len(rounds) + 1
        step = plan(best, best_report, critique, history)
        calls += 1
        entry = {"round": number, **step}
        rounds.append(entry)
        if step["valid"] and step["action"]["tool"] == "no_change":
            entry["decision"] = "stop: the planner proposes no change"
            reason = "planner_done"
            break
        gain, accepted = 0.0, False
        if not step["valid"]:
            entry["decision"] = "invalid plan"
            history.append(f"round {number}: your reply could not be read")  # a new prompt
        else:
            action_key = json.dumps(step["action"], sort_keys=True)
            if action_key in tried_on_best:
                entry |= {
                    "report": None,
                    "judge": None,
                    "decision": "skipped, already tried on this image",
                }
                history.append(
                    f"round {number}: {describe(step['action'])} -> {entry['decision']}"
                )
            else:
                tried_on_best.add(action_key)
                result = apply(best, step["action"])
                report = critic(result)
                verdict = None
                judge_skipped = bool(judge and report["eligible"] and calls >= budget.calls)
                if judge and report["eligible"] and calls < budget.calls:  # cannot save a failure
                    verdict = judge(result)
                    calls += 1
                entry |= {"report": report, "judge": verdict}
                damaged = vlm_judge.damaged(verdict)
                entry["decision"] = (
                    "rejected, the judge says the photo is badly damaged"
                    if damaged
                    else outcome(report, best_report)
                )
                history.append(
                    f"round {number}: {describe(step['action'])} -> {entry['decision']}"
                )
                better = (
                    report["eligible"]
                    and report["score"] > best_report["score"]
                    and not damaged
                )
                critique = {"report": report, "judge": verdict, "kept": better}
                if better:
                    gain = report["score"] - best_report["score"]
                    best, best_report, best_round = result, report, number
                    tried_on_best.clear()
                    accepted = (
                        report["matched"]
                        and not judge_skipped
                        and vlm_judge.accepts(verdict)
                    )
        stall = 0 if gain >= budget.epsilon else stall + 1
        if accepted:
            reason = "accepted"
        elif stall >= budget.patience:
            reason = "stalled"
        elif number >= budget.rounds:
            reason = "round_budget"
        elif calls >= budget.calls:
            reason = "call_budget"
    note = f"returned the result of round {best_round}"
    if not rounds:
        note = f"the {started_from} already matches the references: nothing was tried"
    elif best_round == 0:
        note = "no eligible edit scored above the input: returned it unchanged"
        if started_from == "start":
            note = "no eligible edit scored above the starting image: returned it"
    return best, {
        "started_from": started_from,
        "start": start,
        "rounds": rounds,
        "stop_reason": reason,
        "returned_round": best_round,
        "note": note,
        "model_calls": calls,
        "valid": all(entry["valid"] for entry in rounds),
    }


def single_step(start: np.ndarray, *, plan: Callable, critic: Callable, apply: Callable):
    """The ablation without a critic: one planned call, returned unchecked."""
    step = plan(start, critic(start), None, [])
    edited = step["valid"] and step["action"]["tool"] != "no_change"
    entry = {"round": 1, **step, "decision": "returned without a critic"}
    result = apply(start, step["action"]) if edited else start.copy()
    return result, {
        "rounds": [entry],
        "stop_reason": "single_round",
        "returned_round": int(edited),
        "note": "no critic: the one planned call was returned as it is",
        "model_calls": 1,
        "valid": step["valid"],
    }


def run_agent(
    image: np.ndarray,
    refs: Sequence[np.ndarray],
    profile: StyleProfile,
    *,
    cache_dir: Path = vlm.CACHE_DIR,
    perceptual: Callable = metrics.lpips,
    budget: Budget = Budget(),
    start: dict | None = None,
    steered: bool = False,
    critic: str = "both",
    words: bool = False,
) -> tuple[np.ndarray, dict]:
    """The loop with the real planner, critic, judge and tools. `start` is a tool call whose result
    the loop begins from and measures edit cost from (the input, if that result fails a hard
    limit); `steered` takes the direction of every slider from the numbers.

    For the ablations: `critic` is "both", "numeric" (no judge), "vlm" (the judge's marks rank, with
    no hard limit) or "none" (one round, unchecked); with `words` the planner reads a description
    of the references where it would read their numbers."""
    if words and steered:
        raise ValueError("words cannot be used with steer: steering reads the references' numbers")
    look = numeric.reference_look(refs)
    text = planner.describe_refs(refs, cache_dir=cache_dir) if words else None

    def plan(current, report, critique, history):
        step = planner.plan(
            current, refs, look, report, critique, history, cache_dir=cache_dir, words=text
        )
        if not (steered and step["valid"]):
            return step
        action = planner.steer(step["action"], report["stats"], look)
        return {**step, "proposed": step["action"], "action": action}

    start_image = cost_from = None
    if start:
        start_image = apply_call(image, start, profile)
        numbers = numeric.measure(image, start_image, perceptual=perceptual)
        cost_from = start_image if all(numeric.limits_passed(numbers).values()) else image
    def judge(result):
        return vlm_judge.judge(image, result, refs, cache_dir=cache_dir)

    def assess(result):
        report = numeric.report(image, result, look, perceptual=perceptual, start=cost_from)
        if critic != "vlm":
            return report
        verdict = judge(result)  # asked again by the loop, and then answered from the cache
        marks = verdict["style_match"] + verdict["naturalness"] if verdict["valid"] else 0
        return {**report, "score": marks / 10, "matched": marks == 10, "eligible": True, "passes": {}}

    def apply(current, call):
        return apply_call(current, call, profile)

    if critic == "none":
        start_at = cost_from if cost_from is not None else image
        result, trace = single_step(start_at, plan=plan, critic=assess, apply=apply)
    else:
        result, trace = run_loop(
            image,
            start_image=start_image,
            plan=plan,
            critic=assess,
            judge=None if critic == "numeric" else judge,
            apply=apply,
            budget=budget,
        )
        trace["model_calls"] += critic == "vlm"  # the judge of the starting image
    if words:
        trace = {**trace, "words": text, "model_calls": trace["model_calls"] + 1}
    return result, trace

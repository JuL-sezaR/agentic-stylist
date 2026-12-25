"""The agent: plan, act, check, then stop or go again. Returns the best eligible state seen."""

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
    judge: Callable,  # (result) -> verdict
    apply: Callable,  # (image, call) -> image
    budget: Budget = Budget(),
) -> tuple[np.ndarray, dict]:
    """(result, trace). Every call is applied to the best image so far; the input is the first."""
    best, best_round = image.copy(), 0
    start = best_report = critic(best)
    rounds: list[dict] = []
    history: list[str] = []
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
            result = apply(best, step["action"])
            report = critic(result)
            verdict = None
            if report["eligible"] and calls < budget.calls:  # the judge cannot save a failure
                verdict = judge(result)
                calls += 1
            entry |= {"report": report, "judge": verdict}
            entry["decision"] = outcome(report, best_report)
            history.append(f"round {number}: {describe(step['action'])} -> {entry['decision']}")
            better = report["eligible"] and report["score"] > best_report["score"]
            critique = {"report": report, "judge": verdict, "kept": better}
            if better:
                gain = report["score"] - best_report["score"]
                best, best_report, best_round = result, report, number
                accepted = report["matched"] and vlm_judge.accepts(verdict)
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
    if best_round == 0:
        note = "no eligible edit scored above the input: returned it unchanged"
    return best, {
        "start": start,
        "rounds": rounds,
        "stop_reason": reason,
        "returned_round": best_round,
        "note": note,
        "model_calls": calls,
        "valid": all(entry["valid"] for entry in rounds),
    }


def run_agent(
    image: np.ndarray,
    refs: Sequence[np.ndarray],
    profile: StyleProfile,
    *,
    cache_dir: Path = vlm.CACHE_DIR,
    perceptual: Callable = metrics.lpips,
    budget: Budget = Budget(),
) -> tuple[np.ndarray, dict]:
    """The loop with the real planner, critic, judge and tools."""
    look = numeric.reference_look(refs)
    return run_loop(
        image,
        plan=lambda current, report, critique, history: planner.plan(
            current, refs, look, report, critique, history, cache_dir=cache_dir
        ),
        critic=lambda result: numeric.report(image, result, look, perceptual=perceptual),
        judge=lambda result: vlm_judge.judge(image, result, refs, cache_dir=cache_dir),
        apply=lambda current, call: apply_call(current, call, profile),
        budget=budget,
    )

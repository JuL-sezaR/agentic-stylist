import json

import numpy as np
import pytest

from agent.loop import Budget, run_loop

PHOTO = np.zeros((4, 4, 3), np.uint8)


def step(level):
    """A planned call; the fake tool adds `level` to the image."""
    return {"valid": True, "observed_difference": "", "action": {"tool": "add", "level": level}}


def fake_critic(scores, *, matched=(), ineligible=()):
    """`scores` maps the image's pixel value to its score."""

    def report(result):
        value = int(result[0, 0, 0])
        return {
            "score": scores[value],
            "style_distance": -scores[value],
            "edit_size": float(value),
            "matched": value in matched,
            "eligible": value not in ineligible,
            "passes": {"limit": value not in ineligible},
        }

    return report


def run(steps, critic, *, verdict=None, budget=Budget()):
    plans, seen = iter(steps), []

    def plan(current, report, critique, history):
        seen.append((int(current[0, 0, 0]), list(history), critique))
        return next(plans)

    result, trace = run_loop(
        PHOTO,
        plan=plan,
        critic=critic,
        judge=lambda result: verdict,
        apply=lambda current, call: current + np.uint8(call["level"]),
        budget=budget,
    )
    json.dumps(trace)
    return int(result[0, 0, 0]), trace, seen


def test_stops_when_accepted():
    value, trace, _ = run([step(1)], fake_critic({0: -1.0, 1: 0.0}, matched={1}))

    assert value == 1 and trace["stop_reason"] == "accepted" and len(trace["rounds"]) == 1


def test_a_photo_that_already_matches_needs_no_model_call():
    value, trace, _ = run([], fake_critic({0: 0.0}, matched={0}))

    assert value == 0 and trace["stop_reason"] == "accepted" and trace["model_calls"] == 0
    assert "nothing was tried" in trace["note"]


def test_the_judge_can_lower_acceptance():
    verdict = {"valid": True, "style_match": 5, "naturalness": 2, "issues": [], "suggested_fix": ""}

    _, trace, _ = run(
        [step(1)] * 4, fake_critic({0: -1.0, 1: -0.5, 2: -0.5}, matched={1}), verdict=verdict
    )

    assert trace["stop_reason"] == "stalled"


def test_the_judge_cannot_override_a_failed_limit():
    verdict = {"valid": True, "style_match": 5, "naturalness": 5, "issues": [], "suggested_fix": ""}

    value, trace, _ = run(
        [step(1)] * 2,
        fake_critic({0: -1.0, 1: 0.0}, matched={1}, ineligible={1}),
        verdict=verdict,
    )

    assert value == 0 and trace["stop_reason"] == "stalled"
    assert all(entry["judge"] is None for entry in trace["rounds"])


def test_stops_after_two_rounds_without_a_real_improvement():
    scores = {0: -1.0, 1: -0.999, 2: -0.998}

    value, trace, _ = run([step(1)] * 4, fake_critic(scores))

    assert trace["stop_reason"] == "stalled" and len(trace["rounds"]) == 2
    assert value == 2 and trace["returned_round"] == 2  # small gains are still kept


def test_stops_after_four_rounds():
    scores = {level: level / 10 for level in range(6)}

    value, trace, _ = run([step(1)] * 6, fake_critic(scores), budget=Budget(calls=99))

    assert value == 4 and trace["stop_reason"] == "round_budget" and len(trace["rounds"]) == 4


def test_stops_at_the_call_budget():
    scores = {level: level / 10 for level in range(6)}

    _, trace, _ = run([step(1)] * 6, fake_critic(scores), budget=Budget(calls=3))

    assert trace["stop_reason"] == "call_budget" and trace["model_calls"] == 3


def test_returns_the_best_seen_and_builds_on_it():
    scores = {0: -1.0, 1: -0.2, 3: -0.8, 4: -0.9}

    value, trace, seen = run([step(1), step(2), step(3)], fake_critic(scores))

    assert value == 1 and trace["returned_round"] == 1 and trace["stop_reason"] == "stalled"
    assert [current for current, _, _ in seen] == [0, 1, 1]  # a rejected move is not built on
    assert "not better" in seen[2][1][1] and seen[2][2]["report"]["score"] == -0.8


def test_with_no_eligible_edit_the_input_is_returned_and_the_trace_says_so():
    value, trace, _ = run(
        [step(1), step(2)], fake_critic({0: -1.0, 1: 0.0, 2: 0.0}, ineligible={1, 2})
    )

    assert value == 0 and trace["returned_round"] == 0
    assert "no eligible edit" in trace["note"]


@pytest.mark.parametrize(
    ("steps", "reason", "rounds"),
    [
        ([{"valid": True, "observed_difference": "", "action": {"tool": "no_change"}}], "planner_done", 1),
        ([{"valid": False, "error": "bad"}] * 2, "stalled", 2),
    ],
)
def test_no_change_stops_and_bad_replies_count_as_no_progress(steps, reason, rounds):
    value, trace, _ = run(steps, fake_critic({0: -1.0}))

    assert value == 0 and trace["stop_reason"] == reason and len(trace["rounds"]) == rounds
    assert trace["valid"] == (reason == "planner_done")


def test_an_unreadable_reply_changes_the_next_prompt():
    _, _, seen = run([{"valid": False, "error": "bad"}] * 2, fake_critic({0: -1.0}))

    assert "could not be read" in seen[1][1][0]  # else temperature 0 repeats the same reply


def run_from(start, steps, critic):
    plans = iter(steps)
    result, trace = run_loop(
        PHOTO,
        start_image=np.full((4, 4, 3), start, np.uint8),
        plan=lambda *args: next(plans),
        critic=critic,
        judge=lambda result: None,
        apply=lambda current, call: current + np.uint8(call["level"]),
    )
    return int(result[0, 0, 0]), trace


def test_an_eligible_starting_image_is_the_first_state_and_is_kept_unless_beaten():
    value, trace = run_from(1, [step(1), step(2)], fake_critic({1: -0.5, 2: -0.9, 3: -0.7}))

    assert value == 1 and trace["returned_round"] == 0 and trace["started_from"] == "start"
    assert trace["start"]["score"] == -0.5


def test_a_starting_image_over_a_limit_is_dropped_for_the_input():
    value, trace = run_from(1, [], fake_critic({0: 0.0, 1: 0.5}, matched={0}, ineligible={1}))

    assert value == 0 and trace["started_from"] == "input"


def test_a_result_the_judge_finds_badly_damaged_never_becomes_best():
    verdict = {"valid": True, "style_match": 5, "naturalness": 1, "issues": [], "suggested_fix": ""}

    value, trace, _ = run([step(1)] * 4, fake_critic({0: -1.0, 1: -0.1, 2: -0.1}), verdict=verdict)

    assert value == 0 and trace["returned_round"] == 0
    assert trace["rounds"][0]["decision"].startswith("rejected, the judge")


def test_without_a_judge_only_the_planner_is_counted():
    result, trace = run_loop(
        PHOTO,
        plan=lambda *args: step(1),
        critic=fake_critic({0: -1.0, 1: 0.0}, matched={1}),
        judge=None,
        apply=lambda current, call: current + np.uint8(call["level"]),
    )

    assert trace["stop_reason"] == "accepted" and trace["model_calls"] == 1
    assert trace["rounds"][0]["judge"] is None and result[0, 0, 0] == 1

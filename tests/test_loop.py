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
    assert all(entry.get("judge") is None for entry in trace["rounds"])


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


def test_edit_is_not_accepted_when_judge_was_skipped_for_call_budget():
    judged = []
    result, trace = run_loop(
        PHOTO,
        plan=lambda *args: step(1),
        critic=fake_critic({0: -1.0, 1: 0.0}, matched={1}),
        judge=lambda img: judged.append(img) or {"valid": True, "style_match": 1, "naturalness": 1},
        apply=lambda current, call: current + np.uint8(call["level"]),
        budget=Budget(calls=1),
    )

    assert judged == []
    assert result[0, 0, 0] == 1
    assert trace["stop_reason"] == "call_budget"


def test_identical_repeated_call_on_same_best_is_skipped_and_resets_after_improvement():
    applied = []
    plans = iter([step(2), step(2), step(1), step(1)])

    def apply(current, call):
        applied.append((int(current[0, 0, 0]), call["level"]))
        return current + np.uint8(call["level"])

    result, trace = run_loop(
        PHOTO,
        plan=lambda *args: next(plans),
        critic=fake_critic({0: -1.0, 2: -1.5, 1: -0.5, 20: 0.0}),
        judge=None,
        apply=apply,
        budget=Budget(rounds=4, calls=8, patience=3),
    )

    assert applied == [(0, 2), (0, 1), (1, 1)]
    skipped = trace["rounds"][1]
    assert skipped["decision"].startswith("skipped")
    assert "report" not in skipped and "judge" not in skipped
    assert result[0, 0, 0] == 1

    # Verify trace readers (CLI formatter and viewer cards) handle skipped rounds cleanly.
    from eval import runs, trace as trace_fmt

    full_record = {
        "id": "d1",
        "system": "agent",
        "references": ["p1"],
        "start": {
            "score": -1.0,
            "style_distance": 1.0,
            "edit_size": 0.0,
            "lpips_input": 0.0,
            "edge_ssim_input": 1.0,
            "tone_order": 1.0,
            "new_clipped_pct": 0.0,
            "passes": {"limit": True},
        },
        "rounds": [
            {
                "round": 1,
                "valid": True,
                "observed_difference": "darker",
                "action": {"tool": "add", "level": 2},
                "decision": "skipped, already tried on this image",
            }
        ],
        "stop_reason": "stalled",
        "returned_round": 0,
        "note": "stalled",
        "model_calls": 1,
    }
    assert "skipped" in trace_fmt.format_trace(full_record)
    assert "skipped" in runs.cards(full_record)


def test_single_step_critic_none_drops_ineligible_start(monkeypatch):
    from agent.loop import run_agent
    from tools.profile import build_style_profile

    photo = np.full((16, 16, 3), 100, np.uint8)
    profile = build_style_profile([photo], embed=lambda imgs: np.ones((len(imgs), 3)))
    seen_start = []

    monkeypatch.setattr("agent.loop.apply_call", lambda img, call, prof: np.full_like(img, 250))
    monkeypatch.setattr(
        "agent.loop.numeric.limits_passed", lambda numbers: {"lpips_input": False}
    )

    def fake_plan(current, refs, look, report, critique, history, **kwargs):
        seen_start.append(int(current[0, 0, 0]))
        return {"valid": True, "observed_difference": "", "action": {"tool": "no_change"}}

    monkeypatch.setattr("agent.loop.planner.plan", fake_plan)

    result, _ = run_agent(
        photo,
        [photo],
        profile,
        perceptual=lambda a, b: 0.0,
        start={"tool": "moment_match", "alpha": 0.25},
        critic="none",
    )

    assert seen_start == [100]
    assert int(result[0, 0, 0]) == 100

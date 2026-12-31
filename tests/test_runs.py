import json

import numpy as np
from PIL import Image

from eval.runs import cards, list_runs, load_run

PICTURE = np.zeros((4, 6, 3), np.uint8)
REPORT = {
    "score": -0.5,
    "style_distance": 0.4,
    "edit_size": 2.0,
    "passes": {"lpips_input": True, "tone_order": False},
}
STYLE = {
    "rounds": [
        {
            "round": 1,
            "observed_difference": "too dark",
            "action": {"tool": "param_edit", "exposure": 0.3},
            "report": REPORT,
            "judge": {
                "valid": True,
                "style_match": 3,
                "naturalness": 4,
                "issues": ["too_dark"],
                "suggested_fix": "brighter",
            },
            "decision": "kept",
        }
    ],
    "stop_reason": "stalled",
    "note": "returned the result of round 1",
}
EDIT = {
    "rounds": [
        {
            "round": 1,
            "target": "the plate",
            "seed": 0,
            "grow": 0.015,
            "mask_share": 0.25,
            "leakage": 0.0,
            "clip_inside": [0.2, 0.3],
            "judge": {"valid": False, "error": "ValidationError: x"},
            "decision": "rated 0/5",
        }
    ],
    "stop_reason": "round_budget",
    "note": "unchanged",
}


def test_cards_show_one_round_each_with_tool_scores_and_critique():
    text = cards({"mode": "both", "style": STYLE, "edit": EDIT})

    assert text.count("#### Round 1") == 2
    for part in ("param_edit(exposure 0.3)", "style distance 0.40", "FAILED tone_order"):
        assert part in text
    for part in ("brighter", "kept", "the plate", "CLIP in mask 0.200 -> 0.300", "stalled"):
        assert part in text
    assert "invalid reply" in text


def write_run(folder, trace):
    folder.mkdir(parents=True)
    for name in ("input", "result", "ref1"):
        Image.fromarray(PICTURE).save(folder / f"{name}.png")
    (folder / "trace.json").write_text(json.dumps(trace), "utf-8")


def test_saved_runs_and_experiment_traces_are_found_and_loaded(tmp_path):
    write_run(tmp_path / "traces" / "runs" / "mine", {"mode": "style", "style": STYLE})
    images = tmp_path / "data" / "fivek" / "srgb"
    for folder in (images / "input", images / "expert_c", tmp_path / "results" / "agent" / "outputs"):
        folder.mkdir(parents=True)
        for name in ("a1", "r1"):
            Image.fromarray(PICTURE).save(folder / f"{name}.png")
    experiment = tmp_path / "traces" / "agent"
    experiment.mkdir()
    (experiment / "a1.json").write_text(
        json.dumps({"id": "a1", "references": ["r1"], **STYLE}), "utf-8"
    )

    baseline = tmp_path / "traces" / "b0"
    (tmp_path / "results" / "b0" / "outputs").mkdir(parents=True)
    baseline.mkdir()
    Image.fromarray(PICTURE).save(tmp_path / "results" / "b0" / "outputs" / "a1.png")
    (baseline / "a1.json").write_text(json.dumps({"id": "a1"}), "utf-8")

    runs = list_runs(tmp_path)

    assert list(runs) == ["runs/mine", "agent/a1"]
    for path in runs.values():
        run = load_run(path, tmp_path)
        assert run["input"].shape == run["result"].shape == PICTURE.shape
        assert len(run["refs"]) == 1 and "#### Round 1" in cards(run["trace"])


def test_a_card_shows_what_the_model_proposed_when_the_numbers_changed_it():
    proposed = {"tool": "param_edit", "exposure": -0.3}
    steered = {**STYLE["rounds"][0], "proposed": proposed}

    text = cards({**STYLE, "rounds": [steered]})

    assert "model proposed: param_edit(exposure -0.3)" in text
    assert "model proposed" not in cards(STYLE)


def test_an_instruction_edit_is_shown_as_a_best_attempt_even_from_an_old_trace():
    old = {"stop_reason": "accepted", "note": "returned the result of round 1", "returned_round": 1,
           "rounds": []}

    text = cards({"mode": "instruction", "instruction": "x", "edit": old})

    assert "best attempt, please check" in text and "accepted" not in text


def report(gap, cost, **changes):
    return {"score": -gap - cost, "style_distance": gap, "edit_size": 9.8,
            "passes": {"tone_order": True}, **changes}


def style_trace(start, *rounds):
    action = {"tool": "param_edit", "exposure": 0.3}
    entries = [{"round": number, "action": action, **entry} for number, entry in enumerate(rounds, 1)]
    return {"started_from": "start", "start": start, "rounds": entries, "stop_reason": "stalled",
            "note": "returned it"}


def test_the_starting_step_is_shown_before_round_1_only_when_the_run_began_from_it():
    trace = style_trace(report(0.22, 0.0), {"report": report(0.3, 0.1), "decision": "not better"})

    text = cards(trace)

    assert "light colour match" in text and "(style gap 0.22, edit size 9.8)" in text
    assert text.index("**Start:**") < text.index("#### Round 1")
    assert "**Start:**" not in cards({**trace, "started_from": "input"})
    assert "**Start:**" not in cards(STYLE)  # a trace from before the start was saved


def test_a_card_says_that_the_edit_cost_more_than_it_gained():
    text = cards(style_trace(
        report(0.22, 0.0), {"report": report(0.19, 0.05), "decision": "not better: ..."}
    ))

    assert "edit cost 0.050" in text
    assert "why: the style gap fell 0.220 -> 0.190 (by 0.030)" in text
    assert "the edit cost rose by 0.050, no less than that gain" in text


def test_the_reason_compares_with_the_last_kept_round_not_with_the_start():
    text = cards(style_trace(
        report(0.40, 0.0),
        {"report": report(0.20, 0.10), "decision": "kept: ..."},
        {"report": report(0.25, 0.08), "decision": "not better: ..."},
        {"report": report(0.20, 0.13), "decision": "not better: ..."},
    ))

    assert text.count("- why:") == 2  # none for the kept round
    assert "the style gap rose 0.200 -> 0.250, and the edit cost fell by only 0.020" in text
    assert "the style gap did not change: 0.200 -> 0.200, and the edit cost rose by 0.030" in text


def test_no_cost_or_reason_is_made_up_where_the_trace_has_none():
    marks = report(0.19, 0.05, score=0.7, passes={})  # the ablation scored by the judge's marks

    text = cards(style_trace(
        report(0.22, 0.0, score=0.8, passes={}),
        {"report": marks, "decision": "not better: ..."},
        {"decision": "skipped, already tried on this image"},  # no report and no judge
    ))

    assert "edit cost" not in text and "- why:" not in text
    assert "skipped, already tried on this image" in text


def test_list_runs_skips_corrupt_trace_json(tmp_path):
    outputs = tmp_path / "results" / "agent" / "outputs"
    outputs.mkdir(parents=True)
    Image.fromarray(PICTURE).save(outputs / "good.png")
    Image.fromarray(PICTURE).save(outputs / "broken.png")

    traces = tmp_path / "traces" / "agent"
    traces.mkdir(parents=True)
    (traces / "good.json").write_text(json.dumps(STYLE), "utf-8")
    (traces / "broken.json").write_text("{truncated", "utf-8")

    runs = list_runs(tmp_path)
    assert list(runs) == ["agent/good"]

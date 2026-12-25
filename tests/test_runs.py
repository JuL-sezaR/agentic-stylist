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

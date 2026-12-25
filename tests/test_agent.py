"""The real wiring of the agent: planner, critic, judge and tools, with a fake model."""

import json

import numpy as np
import pytest
from skimage.data import astronaut

from agent import vlm
from agent.loop import run_agent
from tools.profile import build_style_profile

PHOTO = astronaut()[::4, ::4]
REFS = [PHOTO // 2 + 100] * 3
ZEROS = dict.fromkeys(
    ("exposure", "contrast", "temperature", "tint", "saturation", "shadows", "highlights"), 0.0
)
PLAN = {
    "observed_difference": "darker",
    "action": {"tool": "param_edit", "alpha": 1.0, **ZEROS, "exposure": 0.3},
}
VERDICT = {
    "comparison": "a little darker",
    "style_match": 3,
    "naturalness": 4,
    "issues": [],
    "suggested_fix": "brighter",
}


def test_the_agent_measures_edits_and_tells_the_planner_what_it_tried(tmp_path, monkeypatch):
    prompts = []

    def chat(body):
        text = body["messages"][0]["content"]
        prompts.append(text)
        return json.dumps(VERDICT if "naturalness" in text.split("schema:")[1] else PLAN)

    monkeypatch.setattr(vlm, "_chat", chat)
    profile = build_style_profile(REFS, embed=lambda images: np.ones((len(images), 3)))

    result, trace = run_agent(
        PHOTO,
        REFS,
        profile,
        cache_dir=tmp_path,
        perceptual=lambda a, b: 0.0,
        start={"tool": "hist_match", "alpha": 0.25},
    )

    assert trace["started_from"] == "start" and not np.array_equal(result, PHOTO)
    assert trace["start"]["edit_size"] > 0 and trace["rounds"][0]["report"]["edit_size"] > 0
    planned = [p for p in prompts if "Already tried" in p]
    assert "round 1: param_edit" in planned[1] and "round 1:" not in planned[0]


def run_with(tmp_path, monkeypatch, **options):
    """(result, trace, prompts) of one agent run with a fake model."""
    prompts = []

    planned_calls = 0

    def chat(body):
        nonlocal planned_calls
        text = body["messages"][0]["content"]
        prompts.append(text)
        schema = text.split("schema:")[1]
        if "naturalness" in schema:
            return json.dumps(VERDICT)
        if "observed_difference" in schema:
            planned_calls += 1
            step = {
                **PLAN,
                "action": {**PLAN["action"], "exposure": round(0.2 + 0.1 * planned_calls, 2)},
            }
            return json.dumps(step)
        return json.dumps({"description": "soft and warm"})

    monkeypatch.setattr(vlm, "_chat", chat)
    profile = build_style_profile(REFS, embed=lambda images: np.ones((len(images), 3)))
    result, trace = run_agent(
        PHOTO,
        REFS,
        profile,
        cache_dir=tmp_path,
        perceptual=lambda a, b: 0.0,
        start={"tool": "moment_match", "alpha": 0.25},
        **options,
    )
    return result, trace, prompts


def judged(prompts):
    return [p for p in prompts if "You judge" in p]


def test_without_a_critic_the_one_planned_edit_is_returned_unjudged(tmp_path, monkeypatch):
    result, trace, prompts = run_with(tmp_path, monkeypatch, critic="none")

    assert len(prompts) == trace["model_calls"] == 1 and not judged(prompts)
    assert trace["stop_reason"] == "single_round" and trace["returned_round"] == 1
    assert not np.array_equal(result, PHOTO)


def test_the_numeric_critic_alone_never_asks_the_judge(tmp_path, monkeypatch):
    _, trace, prompts = run_with(tmp_path, monkeypatch, critic="numeric")

    assert not judged(prompts) and trace["model_calls"] == len(trace["rounds"])


def test_the_vlm_critic_ranks_by_the_judge_and_has_no_hard_limits(tmp_path, monkeypatch):
    _, trace, _ = run_with(tmp_path, monkeypatch, critic="vlm")

    report = trace["rounds"][0]["report"]
    assert trace["start"]["score"] == report["score"] == 0.7 and report["passes"] == {}
    assert trace["returned_round"] == 0  # the judge's marks did not rise
    assert trace["model_calls"] == 2 * len(trace["rounds"]) + 1  # and one for the start


def test_with_words_the_planner_reads_a_description_instead_of_numbers(tmp_path, monkeypatch):
    _, trace, prompts = run_with(tmp_path, monkeypatch, words=True)

    planned = [p for p in prompts if "Already tried" in p]
    assert all("soft and warm" in p and "wanted" not in p for p in planned)
    assert not any("style gap" in p for p in planned)
    assert trace["model_calls"] == 1 + 2 * len(trace["rounds"])  # one more for the description


def test_words_cannot_be_steered_by_numbers(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="steer"):
        run_with(tmp_path, monkeypatch, words=True, steered=True)

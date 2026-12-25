"""The real wiring of the agent: planner, critic, judge and tools, with a fake model."""

import json

import numpy as np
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

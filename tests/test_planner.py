import json
from pathlib import Path

import pytest
from skimage.data import astronaut

from agent import judge, planner, vlm
from agent.issues import ISSUES, knob_lines, markdown
from eval import critic

PHOTO = astronaut()[::4, ::4]
REFS = [PHOTO // 2, PHOTO // 2 + 60, PHOTO, PHOTO // 3]
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def chat(monkeypatch):
    bodies = []

    class Chat:
        reply = "not json"

        def __call__(self, body):
            bodies.append(body)
            return self.reply

    fake = Chat()
    fake.bodies = bodies
    monkeypatch.setattr(vlm, "_chat", fake)
    return fake


def plan(tmp_path, critique=None, history=()):
    look = critic.reference_look(REFS)
    report = critic.report(PHOTO, PHOTO, look, perceptual=lambda a, b: 0.0)
    return planner.plan(PHOTO, REFS, look, report, critique, list(history), cache_dir=tmp_path)


def test_every_issue_has_a_knob_and_the_document_cannot_drift():
    assert all(meaning and knob for meaning, knob in ISSUES.values())
    assert (ROOT / "docs" / "issues.md").read_text("utf-8") == markdown()


def test_the_planner_sees_the_numbers_the_critique_the_history_and_the_knobs(chat, tmp_path):
    chat.reply = json.dumps({"observed_difference": "dark", "action": {"tool": "no_change"}})
    verdict = {"valid": True, "style_match": 2, "naturalness": 4, "issues": ["too_dark"]}
    critique = {
        "kept": False,
        "report": {"passes": {"new_clipped_pct": False}, "new_clipped_pct": 40.0},
        "judge": verdict | {"suggested_fix": "open the shadows"},
    }

    step = plan(tmp_path, critique, ["round 1: hist_match alpha 1 -> rejected"])

    assert step == {"valid": True, "observed_difference": "dark", "action": {"tool": "no_change"}}
    text = chat.bodies[0]["messages"][0]["content"]
    assert knob_lines() in text and "round 1: hist_match" in text
    assert "too_dark" in text and "open the shadows" in text and "new_clipped_pct" in text
    assert "median lightness" in text and "wanted" in text
    assert "IMAGE 1 does not include it" in text
    assert len(chat.bodies[0]["messages"][0]["images"]) == 4  # photo and three references


def test_the_judge_sees_original_result_and_references(chat, tmp_path):
    chat.reply = json.dumps(
        {
            "comparison": "colder",
            "issues": ["too_cool"],
            "suggested_fix": "warmer",
            "style_match": 3,
            "naturalness": 4,
        }
    )

    verdict = judge.judge(PHOTO, PHOTO // 2, REFS, cache_dir=tmp_path)

    assert verdict["valid"] and verdict["issues"] == ["too_cool"]
    assert len(chat.bodies[0]["messages"][0]["images"]) == 5


@pytest.mark.parametrize("bad", ["not json", '{"style_match": 9}'])
def test_bad_replies_are_reported_not_raised(bad, chat, tmp_path):
    chat.reply = bad

    assert not judge.judge(PHOTO, PHOTO, REFS, cache_dir=tmp_path)["valid"]
    assert not plan(tmp_path)["valid"]


@pytest.mark.parametrize(
    ("verdict", "accepted"),
    [
        (None, True),
        ({"valid": False}, True),
        ({"valid": True, "style_match": 2, "naturalness": 3}, True),
        ({"valid": True, "style_match": 1, "naturalness": 5}, False),
        ({"valid": True, "style_match": 5, "naturalness": 2}, False),
    ],
)
def test_acceptance(verdict, accepted):
    assert judge.accepts(verdict) == accepted


def test_steer_takes_directions_from_the_numbers_and_keeps_two_knobs():
    look = critic.Look(
        dict.fromkeys(critic.STYLE, 50.0), dict.fromkeys(critic.STYLE, 1.0)
    )
    stats = dict.fromkeys(critic.STYLE, 50.0) | {"median": 30.0, "chroma": 70.0, "bright": 40.0}
    zeros = dict.fromkeys(planner.KNOBS, 0.0)
    proposed = {"tool": "param_edit", "alpha": 1.0, **zeros}
    proposed |= {"exposure": -0.5, "saturation": 0.4, "contrast": 0.9, "highlights": 0.2, "tint": 1.0}

    steered = planner.steer(proposed, stats, look)

    assert steered == {"tool": "param_edit", "alpha": 1.0, **zeros, "exposure": 0.5, "saturation": -0.4}
    assert proposed["exposure"] == -0.5  # the input is not changed


def test_steer_leaves_other_tools_and_turns_an_empty_edit_into_no_change():
    look = critic.Look(dict.fromkeys(critic.STYLE, 50.0), dict.fromkeys(critic.STYLE, 1.0))
    matching = dict.fromkeys(critic.STYLE, 50.0)
    call = {"tool": "hist_match", "alpha": 0.3}
    zeros = dict.fromkeys(planner.KNOBS, 0.0)

    assert planner.steer(call, matching, look) == call
    edit = {"tool": "param_edit", "alpha": 1.0, **zeros, "exposure": 1.0}
    assert planner.steer(edit, matching, look) == {"tool": "no_change"}

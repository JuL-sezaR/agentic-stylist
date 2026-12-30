import json

import numpy as np
import pytest

from agent import vlm
from eval import referee

BLANK = np.zeros((20, 30, 3), np.uint8)
AGENT, SINGLE = BLANK + np.uint8(10), BLANK + np.uint8(20)
REFS = [BLANK + np.uint8(n) for n in (1, 2, 3, 4)]


def by(rule):
    """A fake judge: rule(first, second) -> "A", "B" or None for an invalid reply."""

    def choose(original, refs, first, second, instruction):
        letter = rule(first, second)
        return {"valid": bool(letter), "better": letter}

    return choose


def win(rule, agent=AGENT, single=SINGLE):
    return referee.compare_pair(BLANK, REFS, agent, single, "x", choose=by(rule))["agent_win"]


def test_only_a_choice_that_survives_the_swap_counts():
    assert win(lambda a, b: "A" if a.mean() < b.mean() else "B") == 1  # prefers the agent's
    assert win(lambda a, b: "A" if a.mean() > b.mean() else "B") == 0
    assert win(lambda a, b: "A") == 0.5  # looks at the position only
    assert win(lambda a, b: "B") == 0.5
    assert win(lambda a, b: None) == 0.5


def test_equal_pictures_are_a_tie_without_a_question():
    assert win(lambda a, b: pytest.fail("asked"), single=AGENT) == 0.5


def test_the_judge_may_not_be_from_the_critics_family():
    assert "qwen" in vlm.MODEL
    referee.check_family(referee.MODEL)
    with pytest.raises(ValueError, match="family"):
        referee.check_family(vlm.MODEL)


@pytest.fixture
def requests(monkeypatch):
    sent = []

    def chat(body):
        sent.append(body)
        marks = {"instruction_done": 3, "style_match": 2, "naturalness": 5}
        return json.dumps({"comparison": "c", "better": "B"} | marks)

    monkeypatch.setattr(vlm, "_chat", chat)
    return sent


def test_the_pair_prompt_numbers_its_pictures(requests, tmp_path):
    reply = referee.ask_choice(BLANK, REFS, AGENT, SINGLE, "make it {x} blue", cache_dir=tmp_path)

    message = requests[0]["messages"][0]
    assert reply["valid"] and reply["better"] == "B"
    assert requests[0]["model"] == referee.MODEL and len(message["images"]) == 6
    assert "IMAGE 2 to IMAGE 4 are" in message["content"]
    assert "IMAGE 5 and IMAGE 6" in message["content"] and "make it {x} blue" in message["content"]


def test_the_marks_prompt_numbers_its_pictures(requests, tmp_path):
    reply = referee.ask_marks(BLANK, REFS[:1], AGENT, "blue", cache_dir=tmp_path)

    message = requests[0]["messages"][0]
    assert reply["instruction_done"] == 3 and len(message["images"]) == 3
    assert "IMAGE 2 to IMAGE 2 are" in message["content"]
    assert "IMAGE 3 is the result" in message["content"]


def test_an_invalid_reply_is_reported_not_raised(monkeypatch, tmp_path):
    monkeypatch.setattr(vlm, "_chat", lambda body: '{"better": "C"}')
    assert not referee.ask_choice(BLANK, REFS, AGENT, SINGLE, "x", cache_dir=tmp_path)["valid"]

import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from agent import b2, vlm
from tools.color import param_edit
from tools.profile import build_style_profile

NEUTRAL = dict.fromkeys(
    ("exposure", "contrast", "temperature", "tint", "saturation", "shadows", "highlights"), 0
)
BRIGHTER = {"tool": "param_edit", "alpha": 1, **NEUTRAL, "exposure": 1}
WARMER = {"tool": "param_edit", "alpha": 1, **NEUTRAL, "temperature": 1}


def reply(*calls):
    return json.dumps({"observed_difference": "darker", "calls": list(calls)})


@pytest.fixture
def chat(monkeypatch):
    """A fake model: set chat.reply; chat.bodies records every real request."""

    class Chat:
        reply = reply(BRIGHTER, WARMER)
        bodies = []

        def __call__(self, body):
            self.bodies.append(body)
            return self.reply

    fake = Chat()
    fake.bodies = []
    monkeypatch.setattr(vlm, "_chat", fake)
    return fake


@pytest.fixture
def run(tmp_path):
    rng = np.random.default_rng(0)
    photo = rng.integers(40, 200, (300, 900, 3), np.uint8)
    refs = [np.full((600, 600, 3), level, np.uint8) for level in (90, 120, 150, 180, 210)]
    look = build_style_profile(refs, embed=lambda images: np.ones((len(images), 3)))

    def call():
        return photo, b2.run_b2(photo, refs, look, cache_dir=tmp_path)

    return call


def test_the_calls_are_applied_in_order(chat, run):
    photo, (result, trace) = run()

    assert trace["valid"] and [c["tool"] for c in trace["calls"]] == ["param_edit"] * 2
    assert np.array_equal(result, param_edit(param_edit(photo, exposure=1), temperature=1))


def test_the_model_sees_small_images_and_the_numbers(chat, run):
    run()

    message = chat.bodies[0]["messages"][0]
    sizes = [Image.open(io.BytesIO(base64.b64decode(i))).size for i in message["images"]]
    assert sizes == [(448, 149), (448, 448), (448, 448), (448, 448)]
    assert "lightness mean" in message["content"] and "references minus photo" in message["content"]


def test_a_second_run_makes_no_model_call(chat, run):
    before = vlm.real_calls

    _, (first, _) = run()
    _, (second, _) = run()

    assert len(chat.bodies) == 1 and vlm.real_calls - before == 1
    assert np.array_equal(first, second)


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        reply(),
        reply({"tool": "hist_match", "alpha": 3}),
        reply({"tool": "sharpen", "alpha": 1}),
        reply({**BRIGHTER, "exposure": 9}),
    ],
)
def test_an_invalid_reply_means_no_edit_and_is_reported(bad, chat, run):
    chat.reply = bad

    photo, (result, trace) = run()

    assert np.array_equal(result, photo)
    assert not trace["valid"] and trace["error"]
    assert "calls" not in trace


@pytest.mark.parametrize(
    "call", [{"tool": "hist_match", "alpha": 1}, {"tool": "moment_match", "alpha": 1}]
)
def test_the_matching_tools_can_be_called(call, chat, run):
    chat.reply = reply(call)

    photo, (result, trace) = run()

    assert trace["valid"] and not np.array_equal(result, photo)


def test_a_run_killed_while_writing_leaves_no_broken_image_behind(tmp_path, monkeypatch):
    def killed(picture, path, **options):
        path.write_bytes(b"half a PNG")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Image.Image, "save", killed)
        with pytest.raises(KeyboardInterrupt):
            b2.small_copy(np.zeros((8, 8, 3), np.uint8), tmp_path)

    path = b2.small_copy(np.zeros((8, 8, 3), np.uint8), tmp_path)

    assert Image.open(path).size == (8, 8)


def test_the_difference_is_references_minus_photo():
    dark, bright = np.full((8, 8, 3), 40, np.uint8), np.full((8, 8, 3), 200, np.uint8)
    look = build_style_profile([bright], embed=lambda images: np.ones((len(images), 3)))

    text = b2.build_prompt(dark, look, 1)

    assert "references minus photo: lightness mean +" in text


def test_empty_refs_raise_value_error(tmp_path):
    from agent import judge as vlm_judge

    photo = np.full((8, 8, 3), 100, np.uint8)
    look = build_style_profile([photo], embed=lambda images: np.ones((len(images), 3)))

    with pytest.raises(ValueError, match="refs must not be empty"):
        b2.run_b2(photo, [], look, cache_dir=tmp_path)

    with pytest.raises(ValueError, match="refs must not be empty"):
        vlm_judge.judge(photo, photo, [], cache_dir=tmp_path)

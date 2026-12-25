import io
import json

import pytest
from pydantic import BaseModel, ValidationError

from agent import vlm


class Answer(BaseModel):
    warm: bool


@pytest.fixture
def calls(monkeypatch):
    made = []

    def fake_chat(body):
        made.append(body)
        return '{"warm": true}'

    monkeypatch.setattr(vlm, "_chat", fake_chat)
    return made


def test_identical_request_is_answered_from_cache(tmp_path, calls):
    image = tmp_path / "a.jpg"
    image.write_bytes(b"one")

    first = vlm.ask([image], "warm?", Answer, cache_dir=tmp_path)
    second = vlm.ask([image], "warm?", Answer, cache_dir=tmp_path)

    assert first == second == {"warm": True}
    assert len(calls) == 1


def test_changed_image_prompt_or_model_calls_again(tmp_path, calls):
    image = tmp_path / "a.jpg"
    image.write_bytes(b"one")
    vlm.ask([image], "warm?", Answer, cache_dir=tmp_path)

    vlm.ask([image], "cold?", Answer, cache_dir=tmp_path)
    vlm.ask([image], "warm?", Answer, model="other", cache_dir=tmp_path)
    image.write_bytes(b"two")
    vlm.ask([image], "warm?", Answer, cache_dir=tmp_path)

    assert len(calls) == 4


def test_an_answer_cut_off_by_the_context_limit_raises(tmp_path, monkeypatch):
    reply = {"done_reason": "length", "message": {"content": '{"warm": tr'}}
    monkeypatch.setattr(
        vlm.urllib.request,
        "urlopen",
        lambda request, timeout: io.BytesIO(json.dumps(reply).encode()),
    )

    with pytest.raises(RuntimeError, match="ran out of context"):
        vlm.ask([], "warm?", Answer, cache_dir=tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_invalid_answer_raises_and_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "_chat", lambda body: "not json")

    with pytest.raises(ValidationError):
        vlm.ask([], "warm?", Answer, cache_dir=tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_keep_invalid_caches_a_bad_answer_so_a_re_run_makes_no_call(tmp_path, monkeypatch):
    made = []
    monkeypatch.setattr(vlm, "_chat", lambda body: made.append(body) or '{"warm": "perhaps"}')
    before = vlm.real_calls

    for _ in range(2):
        with pytest.raises(ValidationError):
            vlm.ask([], "warm?", Answer, cache_dir=tmp_path, keep_invalid=True)

    assert len(made) == 1
    assert vlm.real_calls - before == 1


def test_the_request_overrides_the_model_files_presence_penalty(tmp_path, calls):
    vlm.ask([], "warm?", Answer, cache_dir=tmp_path)

    assert calls[0]["options"]["presence_penalty"] == 0

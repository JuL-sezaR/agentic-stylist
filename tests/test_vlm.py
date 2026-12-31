import io
import json
import urllib.error

import pytest
from PIL import Image
from pydantic import BaseModel, ValidationError

from agent import vlm


class Answer(BaseModel):
    warm: bool


class OtherAnswer(BaseModel):
    bright: bool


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


def test_image_order_changes_cache_key(tmp_path, calls):
    img_a = tmp_path / "a.jpg"
    img_b = tmp_path / "b.jpg"
    img_a.write_bytes(b"aaa")
    img_b.write_bytes(b"bbb")

    vlm.ask([img_a, img_b], "compare", Answer, cache_dir=tmp_path)
    vlm.ask([img_b, img_a], "compare", Answer, cache_dir=tmp_path)

    assert len(calls) == 2


def test_schema_change_invalidates_cache(tmp_path, monkeypatch):
    made = []

    def fake_chat(body):
        made.append(body)
        return '{"warm": true}' if "warm" in body["format"]["properties"] else '{"bright": false}'

    monkeypatch.setattr(vlm, "_chat", fake_chat)
    assert vlm.ask([], "check", Answer, cache_dir=tmp_path) == {"warm": True}
    assert vlm.ask([], "check", OtherAnswer, cache_dir=tmp_path) == {"bright": False}
    assert len(made) == 2


def test_chat_raises_on_length_empty_and_connection_error(monkeypatch):
    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(
        vlm.urllib.request,
        "urlopen",
        lambda req, timeout=600: FakeResponse(
            json.dumps({"done_reason": "length", "message": {"content": ""}}).encode()
        ),
    )
    with pytest.raises(RuntimeError, match="ran out of context"):
        vlm._chat({"model": "test"})

    monkeypatch.setattr(
        vlm.urllib.request,
        "urlopen",
        lambda req, timeout=600: FakeResponse(
            json.dumps({"done_reason": "stop", "message": {"content": "   ", "thinking": "hmm"}}).encode()
        ),
    )
    with pytest.raises(RuntimeError, match="thinking tokens only"):
        vlm._chat({"model": "test"})

    def fail_open(req, timeout=600):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(vlm.urllib.request, "urlopen", fail_open)
    with pytest.raises(RuntimeError, match="ollama serve"):
        vlm._chat({"model": "test"})


def test_ollama_host_env_normalization(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11435")
    assert vlm._chat_url() == "http://127.0.0.1:11435/api/chat"

    monkeypatch.setenv("OLLAMA_HOST", "http://example.local:11434/")
    assert vlm._chat_url() == "http://example.local:11434/api/chat"

    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434/api/chat")
    assert vlm._chat_url() == "http://127.0.0.1:11434/api/chat"

    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0")
    assert vlm._chat_url() == "http://0.0.0.0:11434/api/chat"


def test_chat_http_error_surfaces_ollama_error_body(monkeypatch):
    def fail_http(req, timeout=600):
        raise urllib.error.HTTPError(
            req.full_url,
            404,
            "Not Found",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"model \'missing\' not found"}'),
        )

    monkeypatch.setattr(vlm.urllib.request, "urlopen", fail_http)

    with pytest.raises(RuntimeError, match="Ollama HTTP 404.*model 'missing' not found") as caught:
        vlm._chat({"model": "missing"})

    assert "ollama serve" not in str(caught.value)
    assert not isinstance(caught.value, vlm.NoAnswer)


def test_chat_handles_null_token_counts_timeout_and_invalid_json(monkeypatch):
    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(
        vlm.urllib.request,
        "urlopen",
        lambda req, timeout=600: FakeResponse(
            json.dumps(
                {
                    "prompt_eval_count": None,
                    "eval_count": None,
                    "message": {"content": '{"warm": true}'},
                }
            ).encode()
        ),
    )
    assert vlm._chat({"model": "test"}) == '{"warm": true}'

    def fail_timeout(req, timeout=600):
        raise TimeoutError("timed out")

    monkeypatch.setattr(vlm.urllib.request, "urlopen", fail_timeout)
    with pytest.raises(RuntimeError, match="Ollama request failed"):
        vlm._chat({"model": "test"})

    monkeypatch.setattr(
        vlm.urllib.request,
        "urlopen",
        lambda req, timeout=600: FakeResponse(b"not-json"),
    )
    with pytest.raises(RuntimeError, match="invalid JSON"):
        vlm._chat({"model": "test"})


def test_real_calls_not_incremented_on_unreachable_server(tmp_path, monkeypatch):
    def fail_chat(body):
        raise RuntimeError("Could not reach Ollama")

    monkeypatch.setattr(vlm, "_chat", fail_chat)
    before = vlm.real_calls

    with pytest.raises(RuntimeError, match="Could not reach Ollama"):
        vlm.ask([], "warm?", Answer, cache_dir=tmp_path)

    assert vlm.real_calls == before


def test_max_image_side_downscales_large_images(tmp_path):
    img_path = tmp_path / "large.png"
    Image.new("RGB", (400, 200), color=(255, 0, 0)).save(img_path)

    raw = vlm._load_image_bytes(img_path, max_image_side=None)
    assert raw == img_path.read_bytes()

    resized_bytes = vlm._load_image_bytes(img_path, max_image_side=100)
    with Image.open(io.BytesIO(resized_bytes)) as resized:
        assert resized.size == (100, 50)


def test_an_unreachable_server_is_not_a_reply_to_score(monkeypatch):
    def fail_open(request, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(vlm.urllib.request, "urlopen", fail_open)

    with pytest.raises(RuntimeError) as caught:
        vlm._chat({"model": "test"})

    assert not isinstance(caught.value, vlm.NoAnswer)


def test_keep_invalid_caches_no_answer_so_re_run_makes_no_call(tmp_path, monkeypatch):
    made = []

    def empty_chat(body):
        made.append(body)
        raise vlm.NoAnswer("model ran out of context")

    monkeypatch.setattr(vlm, "_chat", empty_chat)

    for _ in range(2):
        with pytest.raises(vlm.NoAnswer, match="ran out of context"):
            vlm.ask([], "warm?", Answer, cache_dir=tmp_path, keep_invalid=True)

    assert len(made) == 1


def test_ollama_host_with_scheme_keeps_default_port(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "https://tunnel.example.com")
    assert vlm._chat_url() == "https://tunnel.example.com/api/chat"

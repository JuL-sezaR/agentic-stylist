"""The one door to the VLM: ask(images, prompt, schema), cached on disk."""

import base64
import hashlib
import http.client
import io
import json
import os
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from PIL import Image
from pydantic import BaseModel

from agent import replay

MODEL = "qwen3.5:9b"  # check: docs/decisions.md
_DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_URL = _DEFAULT_OLLAMA_URL
# presence_penalty: the model file sets 1.5; 0 did better on B2 (docs/decisions.md)
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 8192, "presence_penalty": 0}
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "vlm"
_NO_ANSWER_KEY = "__vlm_no_answer__"
real_calls = 0  # requests this process sent to the model; cache hits do not count
tokens = {"prompt": 0, "output": 0}  # of those requests, as Ollama counts them


class NoAnswer(RuntimeError):
    """The model replied, but with nothing usable. Callers score this; an unreachable server is
    a plain RuntimeError and stops the run."""


def _chat_url() -> str:
    """Resolve Ollama chat endpoint, honoring OLLAMA_HOST unless OLLAMA_URL is overridden."""
    if OLLAMA_URL != _DEFAULT_OLLAMA_URL:
        return OLLAMA_URL
    host = os.environ.get("OLLAMA_HOST", "").strip()
    if not host:
        return OLLAMA_URL
    has_scheme = host.startswith(("http://", "https://"))
    if not has_scheme:
        host = f"http://{host}"
    parsed = urllib.parse.urlsplit(host)
    netloc = parsed.netloc
    if not has_scheme and parsed.port is None and parsed.hostname:
        host_part = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
        userinfo = ""
        if parsed.username is not None:
            userinfo = parsed.username
            if parsed.password is not None:
                userinfo = f"{userinfo}:{parsed.password}"
            userinfo = f"{userinfo}@"
        netloc = f"{userinfo}{host_part}:11434"
    path = parsed.path.rstrip("/")
    if path.endswith("/api/chat"):
        path = path[: -len("/api/chat")]
    return f"{parsed.scheme}://{netloc}{path}/api/chat"


def _load_image_bytes(image: str | Path, max_image_side: int | None) -> bytes:
    raw = Path(image).read_bytes()
    if max_image_side is None:
        return raw
    if max_image_side <= 0:
        raise ValueError(f"max_image_side must be positive, got {max_image_side}")
    with Image.open(io.BytesIO(raw)) as img:
        if max(img.size) <= max_image_side:
            return raw
        resized = img.copy()
        resized.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="PNG")
        return buf.getvalue()


def _chat(body: dict) -> str:
    url = _chat_url()
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = str(exc.reason)
        try:
            raw_body = exc.read().decode("utf-8", errors="replace").strip()
            if raw_body:
                try:
                    parsed = json.loads(raw_body)
                    detail = str(parsed.get("error", raw_body)) if isinstance(parsed, dict) else raw_body
                except json.JSONDecodeError:
                    detail = raw_body
        except Exception:
            pass
        raise RuntimeError(f"Ollama HTTP {exc.code} at {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {url}. Is `ollama serve` running? ({exc})"
        ) from exc
    except (TimeoutError, ConnectionResetError, http.client.HTTPException) as exc:
        raise RuntimeError(f"Ollama request failed at {url}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Ollama returned invalid JSON at {url}: {exc}") from exc
    tokens["prompt"] += reply.get("prompt_eval_count") or 0
    tokens["output"] += reply.get("eval_count") or 0

    if reply.get("done_reason") == "length":  # else it surfaces as a baffling JSON error
        raise NoAnswer(f"{body['model']} ran out of context before finishing its answer")

    message = reply.get("message") or {}
    content = message.get("content") or ""
    if not content.strip():
        thinking = message.get("thinking")
        extra = " (model returned thinking tokens only)" if thinking else ""
        raise NoAnswer(f"{body['model']} returned an empty response{extra}")
    return content


def _write_cache(cached: Path, key: str, content: str) -> None:
    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cached.parent,
            prefix=f".{key}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(content)
            tmp_path = Path(handle.name)
        tmp_path.replace(cached)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def ask(
    images: Sequence[str | Path],
    prompt: str,
    schema: type[BaseModel],
    *,
    model: str = MODEL,
    cache_dir: Path = CACHE_DIR,
    keep_invalid: bool = False,
    max_image_side: int | None = None,
) -> dict:
    """Return the model's JSON answer, validated against `schema`.

    Images are sent in the order given. An answer that fails validation raises
    pydantic.ValidationError and is not cached, unless `keep_invalid`: a caller that scores the
    failure (B2) must see it again on a re-run without a new call.
    """
    global real_calls
    session = replay.current_session()
    if session is not None:
        hit, answer = session.consume(model, schema)
        if hit:
            return answer

    blobs = [_load_image_bytes(image, max_image_side) for image in images]
    shape = schema.model_json_schema()
    text = f"{prompt}\n\nAnswer with JSON that follows this schema:\n{json.dumps(shape)}"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "format": shape,
        "options": OPTIONS,
        "think": False,
        "stream": False,
    }
    key_parts = [body, [hashlib.sha256(blob).hexdigest() for blob in blobs]]
    if max_image_side is not None:
        key_parts.append({"max_image_side": max_image_side})
    key = hashlib.sha256(json.dumps(key_parts, sort_keys=True).encode()).hexdigest()
    cached = cache_dir / f"{key}.json"
    if cached.exists():
        stored = cached.read_text("utf-8")
        try:
            parsed = json.loads(stored)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and _NO_ANSWER_KEY in parsed:
            raise NoAnswer(parsed[_NO_ANSWER_KEY])
        return schema.model_validate_json(stored).model_dump()

    message = {**body["messages"][0], "images": [base64.b64encode(b).decode() for b in blobs]}
    try:
        content = _chat({**body, "messages": [message]})
    except NoAnswer as exc:
        real_calls += 1
        if keep_invalid:
            _write_cache(cached, key, json.dumps({_NO_ANSWER_KEY: str(exc)}))
        raise
    real_calls += 1
    if keep_invalid:
        _write_cache(cached, key, content)
        return schema.model_validate_json(content).model_dump()

    validated = schema.model_validate_json(content)
    _write_cache(cached, key, content)
    return validated.model_dump()

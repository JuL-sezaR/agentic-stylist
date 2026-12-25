"""The one door to the VLM: ask(images, prompt, schema), cached on disk."""

import base64
import hashlib
import json
import os
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

MODEL = "qwen3.5:9b"  # check: docs/decisions.md
OLLAMA_URL = "http://localhost:11434/api/chat"
# presence_penalty: the model file sets 1.5; 0 did better on B2 (docs/decisions.md)
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 8192, "presence_penalty": 0}
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "vlm"
real_calls = 0  # requests this process sent to the model; cache hits do not count
tokens = {"prompt": 0, "output": 0}  # of those requests, as Ollama counts them


def _chat(body: dict) -> str:
    request = urllib.request.Request(
        OLLAMA_URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.load(response)
    tokens["prompt"] += reply.get("prompt_eval_count", 0)
    tokens["output"] += reply.get("eval_count", 0)
    if reply.get("done_reason") == "length":  # else it surfaces as a baffling JSON error
        raise RuntimeError(f"{body['model']} ran out of context before finishing its answer")
    return reply["message"]["content"]


def ask(
    images: Sequence[str | Path],
    prompt: str,
    schema: type[BaseModel],
    *,
    model: str = MODEL,
    cache_dir: Path = CACHE_DIR,
    keep_invalid: bool = False,
) -> dict:
    """Return the model's JSON answer, validated against `schema`.

    Images are sent in the order given. An answer that fails validation raises
    pydantic.ValidationError and is not cached, unless `keep_invalid`: a caller that scores the
    failure (B2) must see it again on a re-run without a new call.
    """
    global real_calls
    blobs = [Path(image).read_bytes() for image in images]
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
    key = hashlib.sha256(json.dumps(key_parts, sort_keys=True).encode()).hexdigest()
    cached = cache_dir / f"{key}.json"
    if cached.exists():
        return schema.model_validate_json(cached.read_text("utf-8")).model_dump()

    message = {**body["messages"][0], "images": [base64.b64encode(b).decode() for b in blobs]}
    real_calls += 1
    content = _chat({**body, "messages": [message]})
    if not keep_invalid:
        schema.model_validate_json(content)

    cache_dir.mkdir(parents=True, exist_ok=True)
    partial = cached.with_suffix(f".{os.getpid()}.tmp")
    partial.write_text(content, "utf-8")
    partial.replace(cached)
    return schema.model_validate_json(content).model_dump()

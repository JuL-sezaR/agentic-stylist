"""Portable, cross-platform replay tape for notebook VLM examples.

Keyed by (task name, call order, model, schema name, optional fingerprint) rather than raw PNG
bytes or exact pixel hashes, so saved answers replay identically on Windows, macOS, Linux and
Colab without Ollama or disk writes to `notebooks/replay_cache/`.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

TAPE_VERSION = 1


@dataclass
class ReplaySession:
    tape_path: Path
    task: str
    model: str
    calls: list[dict[str, Any]] = field(default_factory=list)
    matched_task: bool = False
    strict: bool = False
    cursor: int = 0
    replayed: int = 0
    live: int = 0

    def consume(self, model: str, schema: type[BaseModel]) -> tuple[bool, dict[str, Any] | None]:
        """Return `(True, validated_answer)` on tape hit, or `(False, None)` to fall through."""
        if (
            self.matched_task
            and self.cursor < len(self.calls)
            and self.model == model
            and self.calls[self.cursor].get("schema") == schema.__name__
        ):
            entry = self.calls[self.cursor]
            self.cursor += 1
            self.replayed += 1
            payload = entry["response"]
            if isinstance(payload, dict):
                from agent import vlm

                if vlm._NO_ANSWER_KEY in payload:
                    raise vlm.NoAnswer(payload[vlm._NO_ANSWER_KEY])
            return True, schema.model_validate(payload).model_dump()

        if self.strict:
            raise RuntimeError(
                f"Replay miss for task {self.task!r} call #{self.cursor} "
                f"({schema.__name__}, model={model})"
            )
        self.live += 1
        return False, None


_ACTIVE_REPLAY: ContextVar[ReplaySession | None] = ContextVar("_ACTIVE_REPLAY", default=None)


def current_session() -> ReplaySession | None:
    """Return the active replay session for this context, if any."""
    return _ACTIVE_REPLAY.get()


@contextmanager
def replay_tape(
    tape_path: Path,
    task: str,
    *,
    fingerprint: dict[str, Any] | None = None,
    strict: bool = False,
) -> Iterator[ReplaySession]:
    """Activate a portable replay tape for `task` within this `with` block."""
    tape_path = Path(tape_path)
    tape_model = ""
    calls: list[dict[str, Any]] = []
    matched_task = False

    if tape_path.is_file():
        data = json.loads(tape_path.read_text("utf-8"))
        tape_model = str(data.get("model", ""))
        entry = (data.get("tasks") or {}).get(task)
        if isinstance(entry, dict) and (
            fingerprint is None or entry.get("fingerprint") == fingerprint
        ):
            raw_calls = entry.get("calls")
            if isinstance(raw_calls, list):
                calls = raw_calls
                matched_task = True

    session = ReplaySession(
        tape_path=tape_path,
        task=task,
        model=tape_model,
        calls=calls,
        matched_task=matched_task,
        strict=strict,
    )
    token = _ACTIVE_REPLAY.set(session)
    try:
        yield session
    finally:
        _ACTIVE_REPLAY.reset(token)

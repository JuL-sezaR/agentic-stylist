import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import BaseModel, ValidationError
from skimage import data

from agent import b2, replay, vlm
from agent.loop import run_agent
from agent.router import STYLE_START
from eval import metrics
from tools.color import param_edit
from tools.profile import build_style_profile


class TinyAnswer(BaseModel):
    warm: bool


class OtherAnswer(BaseModel):
    bright: bool


def _write_tape(path: Path, tasks: dict, *, model: str = vlm.MODEL) -> Path:
    payload = {"version": replay.TAPE_VERSION, "model": model, "tasks": tasks}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_replay_hits_despite_pixel_and_png_encoding_differences(tmp_path, monkeypatch):
    tape_dir = tmp_path / "tape"
    tape_dir.mkdir()
    tape = _write_tape(
        tape_dir / "replay.json",
        {
            "sample": {
                "fingerprint": {"temperature": -0.8},
                "calls": [{"schema": "TinyAnswer", "response": {"warm": True}}],
            }
        },
    )

    def fail_chat(body):
        raise AssertionError("_chat must not be called on replay hit")

    monkeypatch.setattr(vlm, "_chat", fail_chat)

    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    arr = np.full((16, 16, 3), 100, dtype=np.uint8)
    Image.fromarray(arr).save(img_a, compress_level=1)
    arr_perturbed = arr.copy()
    arr_perturbed[0, 0, 0] = 101  # +/-1 LSB platform rounding difference
    Image.fromarray(arr_perturbed).save(img_b, compress_level=9)
    assert img_a.read_bytes() != img_b.read_bytes()

    with replay.replay_tape(tape, "sample", fingerprint={"temperature": -0.8}, strict=True) as sess:
        ans = vlm.ask([img_b], "warm?", TinyAnswer, cache_dir=tmp_path / "cache")

    assert ans == {"warm": True}
    assert sess.replayed == 1 and sess.live == 0
    assert [p.name for p in tape_dir.iterdir()] == ["replay.json"]


def test_replay_fingerprint_mismatch_falls_through_or_raises_when_strict(tmp_path, monkeypatch):
    tape = _write_tape(
        tmp_path / "replay.json",
        {
            "sample": {
                "fingerprint": {"temperature": -0.8},
                "calls": [{"schema": "TinyAnswer", "response": {"warm": True}}],
            }
        },
    )
    called = []
    monkeypatch.setattr(vlm, "_chat", lambda body: called.append(body) or '{"warm": false}')

    with replay.replay_tape(tape, "sample", fingerprint={"temperature": 0.5}, strict=False) as sess:
        ans = vlm.ask([], "warm?", TinyAnswer, cache_dir=tmp_path / "cache")

    assert ans == {"warm": False}
    assert len(called) == 1 and sess.replayed == 0 and sess.live == 1

    with pytest.raises(RuntimeError, match="Replay miss"):
        with replay.replay_tape(tape, "sample", fingerprint={"temperature": 0.5}, strict=True):
            vlm.ask([], "warm?", TinyAnswer, cache_dir=tmp_path / "cache2")


def test_replay_schema_mismatch_and_invalid_payload(tmp_path):
    tape = _write_tape(
        tmp_path / "replay.json",
        {
            "wrong_schema": {
                "calls": [{"schema": "TinyAnswer", "response": {"warm": True}}],
            },
            "bad_payload": {
                "calls": [{"schema": "TinyAnswer", "response": {"warm": "not-a-bool"}}],
            },
        },
    )

    with pytest.raises(RuntimeError, match="Replay miss"):
        with replay.replay_tape(tape, "wrong_schema", strict=True):
            vlm.ask([], "bright?", OtherAnswer, cache_dir=tmp_path / "cache")

    with pytest.raises(ValidationError):
        with replay.replay_tape(tape, "bad_payload", strict=True):
            vlm.ask([], "warm?", TinyAnswer, cache_dir=tmp_path / "cache")


def test_committed_notebook_replay_tape_replays_all_8_tasks_offline(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    replay_dir = root / "notebooks" / "replay_cache"
    tape = replay_dir / "replay.json"
    assert tape.is_file()
    before_files = sorted(p.relative_to(replay_dir).as_posix() for p in replay_dir.rglob("*"))
    assert before_files == ["replay.json"]

    def fail_chat(body):
        raise AssertionError("Committed replay tape must make zero Ollama calls")

    monkeypatch.setattr(vlm, "_chat", fail_chat)

    looks = {
        "cool": {"temperature": -0.8, "contrast": -0.2, "saturation": -0.4, "exposure": 0.3},
        "warm": {"temperature": 0.8, "contrast": 0.35, "saturation": 0.25, "shadows": 0.3},
    }
    photos = {name: getattr(data, name)() for name in ("coffee", "chelsea", "astronaut", "rocket")}

    total_replayed, total_live, agent_wins = 0, 0, 0
    for look, params in looks.items():
        for name, photo in photos.items():
            refs = [param_edit(pic, **params) for other, pic in photos.items() if other != name]
            answer = param_edit(photo, **params)
            profile = build_style_profile(refs)
            with replay.replay_tape(tape, f"{look}/{name}/b2", fingerprint=params, strict=True) as s_b2:
                one_call, _ = b2.run_b2(photo, refs, profile, cache_dir=tmp_path)
            with replay.replay_tape(tape, f"{look}/{name}/agent", fingerprint=params, strict=True) as s_ag:
                agent_img, _ = run_agent(
                    photo, refs, profile, cache_dir=tmp_path, start=STYLE_START, steered=True
                )
            total_replayed += s_b2.replayed + s_ag.replayed
            total_live += s_b2.live + s_ag.live
            if metrics.delta_e00(answer, agent_img) < metrics.delta_e00(answer, one_call) - 1e-6:
                agent_wins += 1

    after_files = sorted(p.relative_to(replay_dir).as_posix() for p in replay_dir.rglob("*"))
    assert total_replayed == 45
    assert total_live == 0
    assert agent_wins == 8
    assert after_files == ["replay.json"]

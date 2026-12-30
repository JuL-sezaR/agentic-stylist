import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from agent import vlm
from agent.router import run_request
from eval import exp3
from tools.edit import EditRefused

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)
PHOTO = RNG.integers(0, 256, (50, 60, 3), np.uint8)
REFS = [RNG.integers(0, 256, (40, 40, 3), np.uint8) for _ in range(2)]


def own_set(root, table: bytes, photos=("a.jpg",)):
    folder = root / "data" / "own"
    for name in ("photos", "refs"):
        (folder / name).mkdir(parents=True)
    for photo in photos:
        Image.fromarray(PHOTO).save(folder / "photos" / photo)
    Image.fromarray(REFS[0]).save(folder / "refs" / "r.JPG")
    (folder / "requests.csv").write_bytes(table)


def test_the_unsplash_set_is_the_committed_split(tmp_path):
    split = json.loads((ROOT / "splits" / "unsplash.json").read_text("utf-8"))
    folder = tmp_path / "data" / "unsplash" / "photos"
    folder.mkdir(parents=True)
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "unsplash.json").write_text(json.dumps(split), "utf-8")
    with pytest.raises(FileNotFoundError, match="40 photo"):
        exp3.load_requests("unsplash", tmp_path)
    for photo in [*split["references"], *(r["photo_id"] for r in split["requests"])]:
        (folder / f"{photo}.jpg").touch()

    requests, refs = exp3.load_requests("unsplash", tmp_path)

    assert len(requests) == 30 and len(refs) == 10
    assert requests[0]["instruction"] == "make the sky a deeper blue"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1254"])
@pytest.mark.parametrize("separator", [",", ";"])
def test_own_requests_read_what_excel_writes(tmp_path, encoding, separator):
    lines = [("photo", "instruction", "question"), ("a.jpg", "make the sky blue", "göğü mavi yap")]
    text = "\r\n".join(separator.join(line) for line in lines)
    own_set(tmp_path, text.encode(encoding))

    (request,), refs = exp3.load_requests("own", tmp_path)

    assert request["id"] == "a" and request["path"].is_file() and len(refs) == 1
    assert request["instruction"] == "make the sky blue" and request["question"] == "göğü mavi yap"


@pytest.mark.parametrize(
    ("table", "error"),
    [
        (b"photo,instruction\na.jpg,\n", "line 2"),
        (b"photo,instruction\na.jpg,x\na.png,y\n", "twice: a"),
        (b"photo,instruction\n", "no photos"),
        (b"photo,instruction\nb.jpg,x\n", "missing"),
    ],
)
def test_a_wrong_own_table_is_named(tmp_path, table, error):
    own_set(tmp_path, table)
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        exp3.load_requests("own", tmp_path)


def test_the_single_pass_styles_then_edits_once_and_keeps_the_size():
    seen = []

    def style(image, refs, profile):
        return image // 2, {"valid": True, "calls": []}

    def editor(image, instruction, seed):
        seen.append((image.copy(), instruction, seed))
        return image[:48, :56]  # sizes are rounded down to a multiple of 8

    result, trace = exp3.single_pass(
        PHOTO, REFS, "words", style=style, editor=editor, build_profile=lambda refs: None
    )

    assert result.shape == PHOTO.shape and trace["model_calls"] == 1 and trace["note"] == ""
    assert len(seen) == 1 and (seen[0][0] == PHOTO // 2).all() and seen[0][1:] == ("words", 0)


def test_a_refused_single_pass_keeps_the_style_step():
    def refuse(image, instruction, seed):
        raise EditRefused("refused")

    result, trace = exp3.single_pass(
        PHOTO,
        REFS,
        "words",
        style=lambda image, refs, profile: (image // 2, {"valid": False}),
        editor=refuse,
        build_profile=lambda refs: None,
    )

    assert (result == PHOTO // 2).all() and trace["note"] == "no valid colour plan; refused"


def raising(error, cause=None):
    def run(image, **_):
        raise error from cause

    return run


def test_the_agent_scores_an_unusable_reply_but_not_a_missing_server():
    unusable = raising(RuntimeError("routing"), vlm.NoAnswer("empty"))
    for run in (unusable, raising(ValueError("could not tell what 'x' should change"))):
        result, trace = exp3.agent(PHOTO, REFS, "x", run=run)
        assert (result == PHOTO).all() and trace["model_calls"] == 1 and trace["note"]

    with pytest.raises(RuntimeError, match="reach"):
        exp3.agent(PHOTO, REFS, "x", run=raising(RuntimeError("Could not reach Ollama"), OSError()))
    with pytest.raises(ValueError, match="shape"):
        exp3.agent(PHOTO, REFS, "x", run=raising(ValueError("bad shape")))


def test_the_agent_does_both_parts_whatever_the_router_says():
    """In the first trial the router chose "instruction" and the reference look was skipped."""
    edit = {"stop_reason": "early_stop", "returned_round": 1, "model_calls": 1}

    def run(replies):
        asked = []

        def route(image, words, has_refs):
            asked.append(has_refs)
            return dict(zip(("mode", "target"), replies[len(asked) - 1]))

        def request(image, **options):
            return run_request(
                image,
                **options,
                style=lambda image, refs: (image // 2, {"stop_reason": "s", "model_calls": 2}),
                instruct=lambda image, words, target: (image + np.uint8(1), {**edit, "to": target}),
            )

        return *exp3.agent(PHOTO, REFS, "x", run=request, route=route), asked

    result, trace, asked = run([("instruction", "the sky")])
    assert (result == PHOTO // 2 + 1).all() and trace["edit"]["to"] == "the sky"
    assert trace["routed"] == "instruction" and trace["mode"] == "both"
    assert trace["model_calls"] == 4 and asked == [True]

    result, trace, asked = run([("style", ""), ("instruction", "the sky")])
    assert (result == PHOTO // 2 + 1).all() and trace["routed"] == "style"
    assert trace["model_calls"] == 5 and asked == [True, False]

    result, trace, _ = run([("style", ""), ("style", " ")])
    assert (result == PHOTO).all() and trace["note"] == "no target named"
    assert trace["model_calls"] == 2


def test_a_new_version_of_the_systems_runs_finished_photos_again(tmp_path, monkeypatch):
    log = []
    exp3.answer(tmp_path, PHOTO, REFS, "x", systems=systems(log))
    monkeypatch.setattr(exp3, "VERSION", exp3.VERSION + 1)
    assert not exp3.answer(tmp_path, PHOTO, REFS, "x", systems=systems(log))[1]


def systems(log):
    def make(name, change):
        def run(image, refs, instruction):
            log.append(name)
            return image + np.uint8(change), {"model_calls": 1, "note": name}

        return run

    return {"single_pass": make("single_pass", 1), "agent": make("agent", 2)}


def test_a_finished_photo_is_reused_until_something_changes(tmp_path):
    log = []
    first, reused = exp3.answer(tmp_path, PHOTO, REFS, "x", systems=systems(log))
    assert not reused and log == ["single_pass", "agent"]
    assert exp3.answer(tmp_path, PHOTO, REFS, "x", systems=systems(log)) == (first, True)
    assert len(log) == 2

    for image, refs, words, redo in [
        (PHOTO, REFS, "y", False),
        (PHOTO, REFS[:1], "y", False),
        (PHOTO[::-1].copy(), REFS[:1], "y", False),
        (PHOTO[::-1].copy(), REFS[:1], "y", True),
    ]:
        before = len(log)
        exp3.answer(tmp_path, image, refs, words, systems=systems(log), redo=redo)
        assert len(log) == before + 2
    assert len(exp3.references(tmp_path)) == 1  # the second reference is gone
    assert (exp3.picture(tmp_path, "agent") == PHOTO[::-1] + np.uint8(2)).all()


def test_an_interrupted_photo_is_not_taken_for_a_finished_one(tmp_path):
    log = []
    exp3.answer(tmp_path, PHOTO, REFS, "x", systems=systems(log))
    broken = systems(log) | {"agent": raising_system}
    with pytest.raises(RuntimeError):
        exp3.answer(tmp_path, PHOTO, REFS, "y", systems=broken)
    assert not (tmp_path / "record.json").exists()


def raising_system(image, refs, instruction):
    raise RuntimeError("out of memory")


def test_the_score_has_a_row_per_system_and_an_untouched_floor(tmp_path):
    record, _ = exp3.answer(
        tmp_path, PHOTO, [PHOTO], "x", systems={**systems([]), "agent": lambda i, r, t: (i, {})}
    )
    rows = pd.DataFrame(exp3.score(tmp_path, "a", record)).set_index("system")

    assert list(rows.index) == list(exp3.SYSTEMS)
    assert rows.style_distance["no_edit"] == 0 and rows.edit_size["no_edit"] == 0
    assert list(rows.changed) == [0, 1, 0]


def test_a_lower_style_distance_wins():
    rows = [
        {"id": i, "system": s, "style_distance": d + int(i) / 100, "seconds": 1, "model_calls": 1}
        for i in "123"
        for s, d in (("single_pass", 2.0), ("agent", 1.0))
    ]
    summary = exp3.summarize(pd.DataFrame(rows)).set_index(["system", "metric"])
    assert summary.win_rate["agent", "style_distance"] == 1


def test_a_limited_run_has_its_own_git_ignored_folder():
    assert exp3.run_name("own", None) == "exp3_own"
    assert exp3.run_name("unsplash", 2) == "exp3_unsplash-limit2"
    assert "/results/*-limit*/" in (ROOT / ".gitignore").read_text("utf-8").splitlines()


def test_no_script_makes_a_survey_of_unsplash_photos():
    spec = importlib.util.spec_from_file_location("survey", ROOT / "scripts" / "survey_exp3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.FOLDER == ROOT / "data" / "own" / "survey"
    assert "/data/" in (ROOT / ".gitignore").read_text("utf-8").splitlines()

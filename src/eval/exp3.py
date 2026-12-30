"""Experiment 3: a reference look plus an instruction on one photo, with no ground truth.

Two systems see the same photo, references and words, and use the same two models (the planner VLM
and the instruction editor):

- `single_pass`: B2 picks colour settings once, then the editor runs once on the whole photo.
  Nothing is checked, masked or retried.
- `agent`: agent.router.run_request, the system in use (start, critic loop, grounded edit, retries),
  told to do both parts. Its router reads only the words of the edit, and on the first two photos it
  chose "instruction" and dropped the reference look; `routed` records what it would have done.

Both work at 512 px, so that sharpness does not give a system away in the human study. Pictures and
traces stay in .cache/exp3/ (git-ignored): Unsplash photos must not be published (docs/data.md).
"""

import csv
import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pydantic import ValidationError

from agent import vlm
from agent.b2 import run_b2
from agent.router import ask_route, run_request
from eval import stats
from eval.critic import edit_size, look_stats, reference_look, style_distance
from tools.edit import EditRefused, magicbrush_edit
from tools.profile import build_style_profile

ROOT = Path(__file__).resolve().parents[2]
SETS = ("unsplash", "own")
SYSTEMS = ("no_edit", "single_pass", "agent")
METRICS = ("style_distance", "seconds", "model_calls")
VERSION = 2  # of the two systems: raise it when one changes, so that finished photos run again
SEED = 0  # of the single editor pass; the agent's first attempt uses the same one


def load_requests(name: str, root: Path = ROOT) -> tuple[list[dict], list[Path]]:
    """([{"id", "path", "instruction", "question"}], reference paths) of one photo set.

    `unsplash` is splits/unsplash.json. `own` is a set we picked ourselves, in data/own/: photos/, refs/ and requests.csv with the
    columns photo, instruction (English, the models read it) and question (what survey readers see).
    """
    if name == "unsplash":
        folder = root / "data" / "unsplash" / "photos"
        split = json.loads((root / "splits" / "unsplash.json").read_text("utf-8"))
        requests = [
            {
                "id": item["photo_id"],
                "path": folder / f"{item['photo_id']}.jpg",
                "instruction": item["instruction"],
                "question": item["instruction"],
            }
            for item in split["requests"]
        ]
        refs = [folder / f"{ref}.jpg" for ref in split["references"]]
    elif name == "own":
        folder = root / "data" / "own"
        requests = _own_requests(folder)
        pictures = (".jpg", ".jpeg", ".png")
        refs = sorted(p for p in (folder / "refs").glob("*") if p.suffix.lower() in pictures)
        if not refs:
            raise ValueError(f"no .jpg or .png reference photos in {folder / 'refs'}")
    else:
        raise ValueError(f"unknown photo set {name!r}")
    if missing := [path for path in [*(r["path"] for r in requests), *refs] if not path.is_file()]:
        raise FileNotFoundError(f"{len(missing)} photo(s) missing, first {missing[0]}")
    return requests, refs


def _own_requests(folder: Path) -> list[dict]:
    table = folder / "requests.csv"
    if not table.is_file():
        raise FileNotFoundError(f"{table} is missing")
    try:  # Excel on a Turkish Windows writes ; as separator, and UTF-8 only when asked to
        text = table.read_text("utf-8-sig")
    except UnicodeDecodeError:
        text = table.read_text("cp1254")
    separator = ";" if ";" in text.partition("\n")[0] else ","
    rows = list(csv.DictReader(text.splitlines(), delimiter=separator))
    requests = []
    for line, row in enumerate(rows, 2):
        cells = {(key or "").strip(): (value or "") for key, value in row.items() if key}
        photo, instruction = (cells.get(key, "").strip() for key in ("photo", "instruction"))
        if not photo or not instruction:
            raise ValueError(f"{table} line {line} needs a photo and an instruction")
        requests.append(
            {
                "id": Path(photo).stem,
                "path": folder / "photos" / photo,
                "instruction": instruction,
                "question": cells.get("question", "").strip() or instruction,
            }
        )
    if not requests:
        raise ValueError(f"{table} lists no photos")
    ids = [request["id"] for request in requests]
    if repeated := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"{table} lists a photo name twice: {', '.join(repeated)}")
    return requests


def single_pass(
    image: np.ndarray,
    refs: Sequence[np.ndarray],
    instruction: str,
    *,
    style: Callable = run_b2,
    editor: Callable = magicbrush_edit,
    build_profile: Callable = build_style_profile,
) -> tuple[np.ndarray, dict]:
    """The look, then the edit, each in one go. A step that fails is skipped, and the note says so."""
    styled, plan = style(image, refs, build_profile(refs))
    notes = [] if plan["valid"] else ["no valid colour plan"]
    try:
        result = editor(styled, instruction, SEED)
    except EditRefused as error:
        result = styled
        notes.append(str(error))
    if result.shape != image.shape:  # the editor rounds sizes down to a multiple of 8
        result = np.array(Image.fromarray(result).resize(image.shape[1::-1]))
    return result, {"model_calls": 1, "note": "; ".join(notes), "style": plan}


def agent(
    image: np.ndarray,
    refs: Sequence[np.ndarray],
    instruction: str,
    *,
    run: Callable = run_request,
    route: Callable = ask_route,
) -> tuple[np.ndarray, dict]:
    """The system in use, with the mode fixed to "both": every request of this experiment is a look
    and an edit, and the single pass always does both. A reply without a target leaves the photo
    unchanged, as in experiment 2; an unreachable model still stops the run."""
    routed = []

    def both(image: np.ndarray, words: str, has_refs: bool) -> dict:
        reply = route(image, words, has_refs)
        routed.append(reply["mode"])
        if not reply["target"].strip():  # "style" names none: ask as for an edit without references
            reply = route(image, words, False)
            routed.append(reply["mode"])
        return {"mode": "both", "target": reply["target"]}

    def failed(note: str) -> tuple[np.ndarray, dict]:
        facts = {"model_calls": max(1, len(routed)), "note": note, "routed": "".join(routed[:1])}
        return image.copy(), facts

    try:
        result, trace = run(image, refs=refs, instruction=instruction, route=both)
    except RuntimeError as error:
        if not isinstance(error.__cause__, ValidationError | vlm.NoAnswer):
            raise
        return failed("the request could not be routed")
    except ValueError as error:
        if "could not tell what" not in str(error):
            raise
        return failed("no target named")
    notes = [f"mode {trace['mode']}"]
    if "style" in trace:
        notes.append(f"style {trace['style']['stop_reason']}")
    if "edit" in trace:
        edit = trace["edit"]
        notes.append(f"edit {edit['stop_reason']}, round {edit['returned_round']} returned")
    calls = trace["model_calls"] + max(0, len(routed) - 1)  # run_request counts one routing call
    facts = {"note": "; ".join(notes), "routed": "".join(routed[:1]), "model_calls": calls}
    return result, {**trace, **facts}


def fingerprint(image: np.ndarray, refs: Sequence[np.ndarray], instruction: str) -> str:
    digest = hashlib.sha256(f"{VERSION} {instruction}".encode())
    for picture in (image, *refs):
        digest.update(str(picture.shape).encode() + picture.tobytes())
    return digest.hexdigest()


def answer(
    folder: Path,
    image: np.ndarray,
    refs: Sequence[np.ndarray],
    instruction: str,
    *,
    systems: Mapping[str, Callable],
    redo: bool = False,
) -> tuple[dict, bool]:
    """(record, whether it was already there). Pictures go to `folder`, and record.json last, so an
    interrupted photo is done again and a finished one is not."""
    key = fingerprint(image, refs, instruction)
    done = folder / "record.json"
    if done.is_file() and not redo:
        record = json.loads(done.read_text("utf-8"))
        if record["key"] == key and set(systems) <= set(record["systems"]):
            return record, True
    folder.mkdir(parents=True, exist_ok=True)
    done.unlink(missing_ok=True)
    for old in folder.glob("ref*.png"):  # an earlier run may have had more references
        old.unlink()
    pictures = {"input": image, "no_edit": image}
    pictures |= {f"ref{number:02}": ref for number, ref in enumerate(refs, 1)}
    record = {"key": key, "instruction": instruction, "systems": {}}
    for name, system in systems.items():
        calls, started = vlm.real_calls, time.perf_counter()
        pictures[name], trace = system(image, refs, instruction)
        seconds = time.perf_counter() - started
        record["systems"][name] = {
            "seconds": seconds,
            "new_calls": vlm.real_calls - calls,
            **trace,
        }
    for name, picture in pictures.items():
        Image.fromarray(picture).save(folder / f"{name}.png")
    done.write_text(json.dumps(record, indent=1), "utf-8")
    return record, False


def picture(folder: Path, name: str) -> np.ndarray:
    with Image.open(folder / f"{name}.png") as image:
        return np.array(image.convert("RGB"))


def references(folder: Path) -> list[np.ndarray]:
    return [picture(folder, path.stem) for path in sorted(folder.glob("ref*.png"))]


def score(folder: Path, photo_id: str, record: dict) -> list[dict]:
    """One row per system. `style_distance` is what the agent's own critic minimises, so it favours
    the agent; the judge and the people do not share it."""
    original, look = picture(folder, "input"), reference_look(references(folder))
    rows = []
    for name in SYSTEMS:
        result = picture(folder, name)
        facts = record["systems"].get(name, {})
        rows.append(
            {
                "id": photo_id,
                "system": name,
                "style_distance": style_distance(look_stats(result), look),
                "edit_size": edit_size(original, result),
                "changed": int((result != original).any()),
                "seconds": facts.get("seconds", 0.0),
                "model_calls": facts.get("model_calls", 0),
                "new_calls": facts.get("new_calls", 0),
                "routed": facts.get("routed", ""),
                "note": facts.get("note", ""),
            }
        )
    return rows


def summarize(table: pd.DataFrame, metrics: Sequence[str] = METRICS) -> pd.DataFrame:
    by_system = {name: part.set_index("id") for name, part in table.groupby("system", sort=False)}
    return stats.compare(by_system, baseline="single_pass", metrics=metrics)


def run_name(photo_set: str, limit: int | None) -> str:
    """The folder under results/: a limited run never overwrites the full results."""
    return f"exp3_{photo_set}" + ("" if limit is None else f"-limit{limit}")

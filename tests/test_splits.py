import json
from pathlib import Path

import pandas as pd
import pytest

from eval.splits import split_fivek, split_magicbrush, split_unsplash

SPLITS = Path(__file__).resolve().parents[1] / "splits"
IDS = [f"a{n:04}" for n in range(40)]


def committed(name: str) -> dict:
    return json.loads((SPLITS / name).read_text("utf-8"))


def test_fivek_split_is_disjoint_and_ignores_input_order():
    split = split_fivek(IDS, seed=1, n_dev=5, n_test=20, n_refs=4)

    groups = [set(split[key]) for key in ("dev", "test", "reference_pool")]
    assert [len(g) for g in groups] == [5, 20, 15]
    assert set().union(*groups) == set(IDS)
    assert split == split_fivek(IDS[::-1], seed=1, n_dev=5, n_test=20, n_refs=4)


def test_fivek_references_are_distinct_pool_ids():
    split = split_fivek(IDS, seed=1, n_dev=5, n_test=20, n_refs=4)

    assert set(split["references"]) == set(split["dev"] + split["test"])
    for refs in split["references"].values():
        assert len(set(refs)) == 4
        assert set(refs) <= set(split["reference_pool"])


@pytest.mark.parametrize("ids", [IDS[:10], IDS + IDS[:1]])
def test_fivek_split_rejects_too_few_or_duplicate_ids(ids):
    with pytest.raises(ValueError):
        split_fivek(ids, seed=1, n_dev=5, n_test=20, n_refs=4)


def test_magicbrush_split_takes_first_turns_only():
    dev = [(str(n), turn) for n in range(10) for turn in (1, 2)]
    test = [(str(n), turn) for n in range(100, 120) for turn in (1, 2)]

    split = split_magicbrush(dev, test, seed=1, n_dev=4, n_test=6)

    assert [len(split["dev"]), len(split["test"])] == [4, 6]
    assert all(key["turn_index"] == 1 for key in split["dev"] + split["test"])
    assert len({key["img_id"] for key in split["test"]}) == 6


def test_magicbrush_split_rejects_images_shared_between_dev_and_test():
    with pytest.raises(ValueError):
        split_magicbrush([("1", 1)], [("1", 1)], seed=1, n_dev=1, n_test=1)


def test_unsplash_split_references_share_a_look_and_requests_show_their_subject():
    described = {f"p{n}": "sunset over hills" for n in range(8)}  # reference candidates
    described |= {f"p{n}": "blue sky over a field" for n in range(8, 13)}
    described |= {f"p{n}": "parked cars" for n in range(13, 18)}
    described |= {"grey": "grayscale sky", "hidden": "a man reading"}
    photos = pd.DataFrame(described.items(), columns=["photo_id", "ai_description"])
    tags = {f"p{n}": ["sunset"] for n in range(8)}
    tags |= {f"p{n}": ["sky"] for n in range(8, 13)} | {f"p{n}": ["car"] for n in range(13, 18)}
    tags |= {"grey": ["sky"], "hidden": ["car"]}
    keywords = pd.DataFrame(
        [(photo, word, 95.0) for photo, words in tags.items() for word in words]
        + [("p0", "sky", 95.0), ("p8", "car", 10.0)],
        columns=["photo_id", "keyword", "ai_service_1_confidence"],
    )

    split = split_unsplash(
        photos,
        keywords,
        {"sky": "bluer sky", "car": "red car"},
        look="sunset",
        seed=1,
        per_subject=5,
        n_refs=6,
    )

    requests = {item["photo_id"]: item["instruction"] for item in split["requests"]}
    assert requests == {f"p{n}": "bluer sky" for n in range(8, 13)} | {
        f"p{n}": "red car" for n in range(13, 18)
    }
    assert len(set(split["references"])) == 6
    assert set(split["references"]) <= {f"p{n}" for n in range(8)}


def test_committed_fivek_split():
    split = committed("fivek.json")
    dev, test, pool = (set(split[key]) for key in ("dev", "test", "reference_pool"))

    assert [len(dev), len(test), len(pool)] == [50, 200, 150]
    assert dev.isdisjoint(test) and dev.isdisjoint(pool) and test.isdisjoint(pool)
    assert dev | test | pool == set((SPLITS / "fivek_ids.txt").read_text("utf-8").splitlines())
    assert set(split["references"]) == dev | test
    for image_id, refs in split["references"].items():
        assert len(refs) == len(set(refs)) == 10
        assert image_id not in refs
        assert set(refs) <= pool


def test_committed_magicbrush_split():
    split = committed("magicbrush.json")
    keys = {part: [(k["img_id"], k["turn_index"]) for k in split[part]] for part in ("dev", "test")}

    assert [len(set(keys["dev"])), len(set(keys["test"]))] == [50, 150]
    assert [len(keys["dev"]), len(keys["test"])] == [50, 150]
    assert all(turn == 1 for _, turn in keys["dev"] + keys["test"])
    assert {i for i, _ in keys["dev"]}.isdisjoint(i for i, _ in keys["test"])


def test_committed_unsplash_split():
    split = committed("unsplash.json")
    requests = [item["photo_id"] for item in split["requests"]]

    assert [len(set(requests)), len(set(split["references"]))] == [30, 10]
    assert set(requests).isdisjoint(split["references"])
    assert all(item["instruction"].strip() for item in split["requests"])

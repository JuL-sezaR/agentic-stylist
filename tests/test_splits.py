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


def test_unsplash_split_picks_disjoint_colour_photos_with_instructions():
    photos = pd.DataFrame(
        {
            "photo_id": [f"p{n}" for n in range(20)],
            "photographer_username": ["one"] * 8 + [f"other{n}" for n in range(12)],
        }
    )
    keywords = pd.DataFrame(
        [(f"p{n}", "sky", 95.0) for n in range(8, 14)]
        + [(f"p{n}", "car", 95.0) for n in range(14, 20)]
        + [("p14", "black and white", 40.0), ("p8", "car", 10.0)],
        columns=["photo_id", "keyword", "ai_service_1_confidence"],
    )

    split = split_unsplash(
        photos,
        keywords,
        {"sky": "bluer sky", "car": "red car"},
        seed=1,
        per_subject=3,
        n_refs=5,
    )

    requests = [item["photo_id"] for item in split["requests"]]
    assert len(set(requests)) == 6
    assert "p14" not in requests
    assert {item["instruction"] for item in split["requests"]} == {"bluer sky", "red car"}
    assert len(set(split["references"])) == 5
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

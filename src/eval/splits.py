"""Deterministic dev / test / reference splits. Pure functions: same input and seed, same split."""

import random
from collections.abc import Iterable, Mapping, Sequence

import pandas as pd

MIN_KEYWORD_CONFIDENCE = 90  # Unsplash keyword confidence, 0 to 100


def split_fivek(ids: Sequence[str], *, seed: int, n_dev: int, n_test: int, n_refs: int) -> dict:
    """Split `ids` into dev, test and a reference pool.

    Every dev and test id gets an ordered list of `n_refs` pool ids; K references are its first K.
    """
    if len(set(ids)) != len(ids):
        raise ValueError("the id list has duplicates")
    if len(ids) < n_dev + n_test + n_refs:
        raise ValueError(f"{len(ids)} ids cannot fill dev, test and a pool of {n_refs} or more")
    rng = random.Random(seed)
    shuffled = rng.sample(sorted(ids), len(ids))
    dev, test, pool = (
        shuffled[:n_dev],
        shuffled[n_dev : n_dev + n_test],
        shuffled[n_dev + n_test :],
    )
    return {
        "seed": seed,
        "expert": "c",
        "dev": dev,
        "test": test,
        "reference_pool": pool,
        "references": {image_id: rng.sample(pool, n_refs) for image_id in dev + test},
    }


def split_magicbrush(
    dev_keys: Iterable[tuple[str, int]],
    test_keys: Iterable[tuple[str, int]],
    *,
    seed: int,
    n_dev: int,
    n_test: int,
) -> dict:
    """Sample (img_id, turn_index) keys of first turns from the dataset's own dev and test sets."""
    dev = sorted({(img, turn) for img, turn in dev_keys if turn == 1})
    test = sorted({(img, turn) for img, turn in test_keys if turn == 1})
    if {img for img, _ in dev} & {img for img, _ in test}:
        raise ValueError("MagicBrush dev and test share source images")
    rng = random.Random(seed)

    def pick(keys: list, count: int) -> list[dict]:
        return [{"img_id": img, "turn_index": turn} for img, turn in rng.sample(keys, count)]

    return {"seed": seed, "dev": pick(dev, n_dev), "test": pick(test, n_test)}


def split_unsplash(
    photos: pd.DataFrame,
    keywords: pd.DataFrame,
    instructions: Mapping[str, str],
    *,
    look: str,
    seed: int,
    per_subject: int,
    n_refs: int,
) -> dict:
    """Pick reference photos that share a look (the `look` keyword) and, for each subject keyword
    in `instructions`, `per_subject` other photos whose description names that subject."""
    rng = random.Random(seed)
    sure = keywords[keywords.ai_service_1_confidence >= MIN_KEYWORD_CONFIDENCE]
    description = photos.set_index("photo_id").ai_description.fillna("").str.lower()
    # colour instructions make no sense on black-and-white photos
    grey = set(keywords.photo_id[keywords.keyword == "black and white"])
    grey |= set(description.index[description.str.contains("grayscale")])

    references = rng.sample(sorted(set(sure.photo_id[sure.keyword == look]) - grey), n_refs)

    # a photo that already has the reference look would not test the style transfer
    taken = grey | set(keywords.photo_id[keywords.keyword == look])
    requests = []
    for subject, instruction in instructions.items():
        named = description.index[description.str.contains(rf"\b{subject}s?\b")]
        candidates = sorted((set(sure.photo_id[sure.keyword == subject]) & set(named)) - taken)
        for photo_id in rng.sample(candidates, per_subject):
            taken.add(photo_id)
            requests.append({"photo_id": photo_id, "subject": subject, "instruction": instruction})
    return {"seed": seed, "reference_look": look, "references": references, "requests": requests}

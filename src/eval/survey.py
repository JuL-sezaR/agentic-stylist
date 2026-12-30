"""The human study of experiment 3: blind A/B sheets, and the win rate from the form's answers."""

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import wilcoxon

RESAMPLES = 10_000
WIDTH, GAP, TITLE = 1600, 20, 44  # pixels of a question sheet
MAX_RESULT_HEIGHT = 900
QUESTION = re.compile(r"\bsoru\s*(\d+)\b", re.IGNORECASE)
ANSWER = re.compile(r"^\s*([AB])\b", re.IGNORECASE)


def assign(ids: Sequence[str], pairs: int, seed: int = 0) -> pd.DataFrame:
    """Which photo is question 1, 2, ... and which system is A. The agent is A on half of them."""
    rng = np.random.default_rng(seed)
    chosen = [ids[i] for i in rng.permutation(len(ids))[:pairs]]
    agent_is_a = rng.permutation(np.arange(len(chosen)) % 2 == 0)
    return pd.DataFrame(
        {
            "question": range(1, len(chosen) + 1),
            "id": chosen,
            "A": np.where(agent_is_a, "agent", "single_pass"),
            "B": np.where(agent_is_a, "single_pass", "agent"),
        }
    )


def _fit(image: np.ndarray, width: int, height: int) -> Image.Image:
    picture = Image.fromarray(image)
    scale = min(width / picture.width, height / picture.height)
    size = (max(1, round(picture.width * scale)), max(1, round(picture.height * scale)))
    return picture.resize(size, Image.Resampling.LANCZOS)


def sheet(
    original: np.ndarray, refs: Sequence[np.ndarray], a: np.ndarray, b: np.ndarray
) -> Image.Image:
    """One picture per question: original and references on top, A and B below."""
    top = [("Orijinal", original), *(("Referans", ref) for ref in refs)]
    rows = [(top, 320), ([("A", a), ("B", b)], MAX_RESULT_HEIGHT)]
    font = ImageFont.load_default(size=32)
    placed, y = [], GAP
    for pictures, height in rows:
        width = (WIDTH - GAP * (len(pictures) + 1)) // len(pictures)
        fitted = [(title, _fit(image, width, height)) for title, image in pictures]
        for number, (title, picture) in enumerate(fitted):
            placed.append((GAP + number * (width + GAP), y, title, picture))
        y += TITLE + max(picture.height for _, picture in fitted) + GAP
    page = Image.new("RGB", (WIDTH, y), "white")
    draw = ImageDraw.Draw(page)
    for x, top_edge, title, picture in placed:
        draw.text((x, top_edge), title, fill="black", font=font)
        page.paste(picture, (x, top_edge + TITLE))
    return page


def read_answers(form: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """One row per answer: respondent, question, id, answer, chosen. Question columns are those whose
    title holds "Soru <number>"; every other column (time, consent, e-mail) is dropped."""
    columns = {}
    for title in form.columns:
        if found := QUESTION.search(str(title)):
            number = int(found[1])
            if number in columns:
                raise ValueError(f"two columns of the form are called Soru {number}")
            columns[number] = title
    wanted = set(key.question)
    if set(columns) != wanted:
        raise ValueError(
            f"the form and the key differ: missing {sorted(wanted - set(columns))}, "
            f"unknown {sorted(set(columns) - wanted)}"
        )
    lookup = key.set_index("question")
    rows = []
    for respondent, line in enumerate(form.to_dict("records"), 1):
        for number, title in sorted(columns.items()):
            value = line[title]
            if pd.isna(value) or not str(value).strip():
                continue  # not answered
            letter = ANSWER.match(str(value))
            if not letter:
                raise ValueError(f"answer {value!r} to question {number} is neither A nor B")
            answer = letter[1].upper()
            rows.append(
                {
                    "respondent": respondent,
                    "question": number,
                    "id": lookup.id[number],
                    "answer": answer,
                    "chosen": lookup[answer][number],
                }
            )
    if not rows:
        raise ValueError("the form has no answers yet")
    return pd.DataFrame(rows)


def win_rate(pairs: pd.DataFrame, seed: int = 0) -> dict[str, float]:
    """The agent's share of all answers. Answers of one person, and answers about one photo, are not
    independent, so the 95% interval resamples people and photos together. The Wilcoxon test asks
    whether the photos' shares differ from one half."""
    votes = (
        pairs.assign(agent=(pairs.chosen == "agent").astype(float))
        .pivot(index="respondent", columns="question", values="agent")
        .to_numpy()
    )
    given = (~np.isnan(votes)).astype(float)
    wins = np.nan_to_num(votes)
    people, photos = votes.shape
    rng = np.random.default_rng(seed)
    who = rng.multinomial(people, np.full(people, 1 / people), RESAMPLES)
    what = rng.multinomial(photos, np.full(photos, 1 / photos), RESAMPLES)
    count = ((who @ given) * what).sum(axis=1)
    rates = ((who @ wins) * what).sum(axis=1)[count > 0] / count[count > 0]
    low, high = np.quantile(rates, [0.025, 0.975])
    shares = wins.sum(axis=0) / given.sum(axis=0)
    return {
        "people": people,
        "questions": photos,
        "answers": int(given.sum()),
        "agent_win_rate": float(wins.sum() / given.sum()),
        "ci_low": float(low),
        "ci_high": float(high),
        "photos_agent": int((shares > 0.5).sum()),
        "photos_single_pass": int((shares < 0.5).sum()),
        "photos_split": int((shares == 0.5).sum()),
        "wilcoxon_p": float(wilcoxon(shares - 0.5).pvalue) if (shares != 0.5).any() else 1.0,
        "picked_a": float((pairs.answer == "A").mean()),
    }

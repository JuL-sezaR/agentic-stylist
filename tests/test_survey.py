import numpy as np
import pandas as pd
import pytest

from eval import survey

IDS = [f"p{n}" for n in range(24)]


def test_the_agent_is_a_on_half_of_the_questions_and_the_draw_repeats():
    key = survey.assign(IDS, 20)

    assert len(key) == 20 and key.id.is_unique and list(key.question) == list(range(1, 21))
    assert (key.A == "agent").sum() == 10 and (key.A != key.B).all()
    assert list(key.id) != IDS[:20]
    pd.testing.assert_frame_equal(key, survey.assign(IDS, 20))
    assert len(survey.assign(IDS[:3], 20)) == 3


def form(key, letters):
    """One row per person; `letters` gives each person's answer to each question."""
    table = pd.DataFrame(
        letters, columns=[f"Soru {n}: Hangisi?" for n in key.question], dtype=object
    )
    table.insert(0, "Zaman damgası", "2026/12/31")
    table.insert(1, "Kabul ediyorum", "Evet")
    return table


def test_answers_are_read_through_the_key_and_nothing_personal_is_kept():
    key = survey.assign(IDS, 12)  # Soru 1 must not match Soru 12
    pairs = survey.read_answers(form(key, [list(key.A.map({"agent": "A"}).fillna("B"))] * 2), key)

    assert set(pairs.columns) == {"respondent", "question", "id", "answer", "chosen"}
    assert len(pairs) == 24 and (pairs.chosen == "agent").all()
    assert dict(zip(pairs.question, pairs.id)) == dict(zip(key.question, key.id))


def test_blank_answers_are_skipped_and_odd_ones_are_named():
    key = survey.assign(IDS, 2)
    pairs = survey.read_answers(form(key, [["a (sol)", None], ["B", " "]]), key)
    assert list(pairs.answer) == ["A", "B"] and list(pairs.respondent) == [1, 2]

    with pytest.raises(ValueError, match="neither"):
        survey.read_answers(form(key, [["A", "ikisi de"]]), key)
    with pytest.raises(ValueError, match="no answers"):
        survey.read_answers(form(key, [[None, None]]), key)
    with pytest.raises(ValueError, match=r"missing \[2\]"):
        survey.read_answers(form(key, [["A", "B"]]).iloc[:, :-1], key)
    with pytest.raises(ValueError, match=r"unknown \[2\]"):
        survey.read_answers(form(key, [["A", "B"]]), key[:1])


def votes(table):
    return pd.DataFrame(
        [
            {"respondent": r, "question": q, "answer": "A", "chosen": "agent" if v else "single_pass"}
            for r, line in enumerate(table)
            for q, v in enumerate(line)
            if v is not None
        ]
    )


def test_the_win_rate_and_its_interval():
    table = np.random.default_rng(1).random((10, 20)) < 0.7
    result = survey.win_rate(votes(table))

    assert result["agent_win_rate"] == pytest.approx(table.mean())
    assert result["ci_low"] < table.mean() < result["ci_high"]
    assert result["people"] == 10 and result["questions"] == 20 and result["answers"] == 200
    assert result["photos_agent"] + result["photos_single_pass"] + result["photos_split"] == 20
    assert survey.win_rate(votes([[1, 1], [1, 1]]))["ci_low"] == 1


def test_people_who_agree_do_not_make_the_interval_narrow():
    """200 answers that differ only by photo are 20 observations, not 200."""
    by_photo = np.tile(np.arange(20) % 2 == 0, (10, 1))
    result = survey.win_rate(votes(by_photo))
    assert result["ci_high"] - result["ci_low"] > 0.35  # 0.14 if the answers were independent


def test_missing_answers_are_not_counted_as_losses():
    result = survey.win_rate(votes([[1, None], [1, 0], [1, 0]]))
    assert result["agent_win_rate"] == pytest.approx(3 / 5) and result["answers"] == 5


def test_a_sheet_holds_every_picture_at_one_size():
    grey = np.full((341, 512, 3), 100, np.uint8)
    red, blue = grey.copy(), grey.copy()
    red[..., 0], blue[..., 2] = 255, 255
    tall = np.full((512, 200, 3), 50, np.uint8)

    page = np.array(survey.sheet(grey, [grey, tall, grey], red, blue))

    is_red, is_blue = (page == (255, 100, 100)).all(axis=2), (page == (100, 100, 255)).all(axis=2)
    assert is_red.sum() == is_blue.sum() > 350_000
    assert np.where(is_red)[1].max() < np.where(is_blue)[1].min()  # A is on the left
    assert page.shape[1] == survey.WIDTH
    survey.sheet(tall, [tall], tall, tall)

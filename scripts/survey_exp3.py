"""Experiment 3, step 3: the human study, on the `own` photo set.

Never on the Unsplash Lite dataset, whose photos must not be published (docs/data.md).

    uv run python scripts/survey_exp3.py make               # 20 sheets in data/own/survey/
    uv run python scripts/survey_exp3.py score answers.csv  # results/human_{pairs,summary}.csv

`make` needs `run_exp3.py --set own` first. It writes soru-01.png ... for the form, sorular.txt with
the texts to paste, and key.csv, which says who is A and who is B: do not show it to anyone who
answers. `score` reads the CSV that Google Forms exports.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from agent.b2 import REFS_SHOWN
from eval import exp3, survey

FOLDER = exp3.ROOT / "data" / "own" / "survey"
MIN_PEOPLE = 10
INTRO = """FORMUN BAŞINA:
Bu anket bir ders projesi içindir ve yaklaşık 5 dakika sürer. İsim veya e-posta toplamıyoruz;
cevaplar yalnızca toplu olarak proje raporunda kullanılacaktır. Katılım isteğe bağlıdır.
Her soruda üstte orijinal fotoğraf ve referanslar, altta A ve B sonuçları var.

İLK SORU (zorunlu, tek seçenekli): Cevaplarımın bu ders projesinde kullanılmasını kabul ediyorum.

SORULAR (seçenekler: A ve B; hepsi zorunlu; başlıktaki "Soru 1" kısmını silme):
"""


def make(args: argparse.Namespace) -> None:
    key_path = FOLDER / "key.csv"
    if key_path.is_file() and not args.force:
        raise SystemExit(
            f"{key_path} exists: a new one would not fit a form that is already made. "
            "Use --force only if no form uses it."
        )
    metrics = exp3.ROOT / "results" / exp3.run_name("own", None) / "metrics.csv"
    if not metrics.is_file():
        raise SystemExit(f"{metrics} is missing: run scripts/run_exp3.py --set own first")
    store = exp3.ROOT / ".cache" / "exp3" / "own"
    ids, same = [], []
    for photo_id in pd.read_csv(metrics, dtype={"id": str}).id.unique():
        results = [exp3.picture(store / photo_id, name) for name in ("agent", "single_pass")]
        (same if np.array_equal(*results) else ids).append(photo_id)
    if same:
        print(f"left out, both results are the same picture: {', '.join(same)}")
    if not ids:
        raise SystemExit("no pair is left to ask about")
    key = survey.assign(ids, args.pairs)
    if len(key) < args.pairs:
        print(f"only {len(key)} pairs, {args.pairs} were wanted")
    questions = {request["id"]: request["question"] for request in exp3.load_requests("own")[0]}

    FOLDER.mkdir(parents=True, exist_ok=True)
    for old in FOLDER.glob("soru-*.png"):
        old.unlink()
    lines = []
    for row in key.itertuples():
        folder = store / row.id
        page = survey.sheet(
            exp3.picture(folder, "input"),
            exp3.references(folder)[:REFS_SHOWN],
            exp3.picture(folder, row.A),
            exp3.picture(folder, row.B),
        )
        page.save(FOLDER / f"soru-{row.question:02}.png")
        lines.append(
            f'Soru {row.question}: İstek: "Referanslara benzet ve {questions[row.id]}". '
            "Hangisi bu isteği daha iyi yerine getirmiş?"
        )
    (FOLDER / "sorular.txt").write_text(INTRO + "\n".join(lines) + "\n", "utf-8-sig")
    key.to_csv(key_path, index=False)
    print(f"{len(key)} sheets, sorular.txt and key.csv in {FOLDER}")


def score(args: argparse.Namespace) -> None:
    key_path = FOLDER / "key.csv"
    for path in (key_path, args.answers):
        if not path.is_file():
            raise SystemExit(f"{path} is missing")
    form = pd.read_csv(args.answers, encoding="utf-8-sig", dtype=str)
    try:
        pairs = survey.read_answers(form, pd.read_csv(key_path, dtype={"id": str}))
    except ValueError as error:
        raise SystemExit(str(error)) from error
    summary = survey.win_rate(pairs)
    results = exp3.ROOT / "results"
    pairs.to_csv(results / "human_pairs.csv", index=False)
    pd.DataFrame([summary]).to_csv(
        results / "human_summary.csv", index=False, float_format="%.5g"
    )
    print(
        f"the agent was chosen in {summary['agent_win_rate']:.0%} of {summary['answers']} answers "
        f"(95% interval {summary['ci_low']:.0%} to {summary['ci_high']:.0%}, "
        f"{summary['people']} people, {summary['questions']} photos)"
    )
    print(
        f"photos won by the agent {summary['photos_agent']}, by the single pass "
        f"{summary['photos_single_pass']}, split {summary['photos_split']}; "
        f"Wilcoxon p {summary['wilcoxon_p']:.3f}; A was picked in {summary['picked_a']:.0%}"
    )
    if summary["people"] < MIN_PEOPLE:
        print(f"fewer than {MIN_PEOPLE} people answered: say so in the report")


def main() -> None:
    parser = argparse.ArgumentParser(description="The human study of experiment 3.")
    commands = parser.add_subparsers(required=True)
    make_parser = commands.add_parser("make")
    make_parser.add_argument("--pairs", type=int, default=20)
    make_parser.add_argument("--force", action="store_true", help="replace an existing key")
    make_parser.set_defaults(run=make)
    score_parser = commands.add_parser("score")
    score_parser.add_argument("answers", type=Path)
    score_parser.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

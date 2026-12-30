"""Experiment 3, step 2: the independent judge, a local model from another family than the critic.

    ollama pull ministral-3:8b
    uv run python scripts/judge_exp3.py --set unsplash [--limit N]

Reads what scripts/run_exp3.py made with the same --set and --limit. Writes judge_pairs.csv,
judge_marks.csv and judge_summary.csv next to its metrics.csv. Answers are cached, so a re-run
continues where it stopped.
"""

import argparse
import functools
import urllib.error

import pandas as pd

from eval import exp3, referee, stats


def judge_photo(folder, instruction: str, model: str) -> tuple[dict, list[dict]]:
    original, refs = exp3.picture(folder, "input"), exp3.references(folder)
    results = {name: exp3.picture(folder, name) for name in exp3.SYSTEMS}
    choose = functools.partial(referee.ask_choice, model=model)
    pair = referee.compare_pair(
        original, refs, results["agent"], results["single_pass"], instruction, choose=choose
    )
    marks = []
    for name, result in results.items():
        reply = referee.ask_marks(original, refs, result, instruction, model=model)
        row = {"system": name, "valid": int(reply["valid"])}
        marks.append(row | {mark: reply.get(mark) for mark in referee.MARKS})
    return pair, marks


def summarize(pairs: pd.DataFrame, marks: pd.DataFrame) -> pd.DataFrame:
    """The agent's win rate against the single pass (a tie counts half), then the marks of photos
    where every reply was valid."""
    mean, low, high = stats.bootstrap(pairs.agent_win)
    rows = [
        {"system": "agent", "metric": "pair_win_rate", "images": len(pairs)}
        | {"mean": mean, "ci_low": low, "ci_high": high}
    ]
    whole = marks[marks.groupby("id").valid.transform("min") == 1]
    if whole.empty:
        return pd.DataFrame(rows)
    return pd.concat(
        [pd.DataFrame(rows), exp3.summarize(whole, metrics=referee.MARKS)], ignore_index=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge the results of experiment 3.")
    parser.add_argument("--set", choices=exp3.SETS, required=True, dest="photo_set")
    parser.add_argument("--limit", type=int, help="the same as for run_exp3.py")
    parser.add_argument("--model", default=referee.MODEL, help="an Ollama model that sees images")
    args = parser.parse_args()
    try:
        referee.check_family(args.model)
    except ValueError as error:
        parser.error(str(error))

    out = exp3.ROOT / "results" / exp3.run_name(args.photo_set, args.limit)
    if not (out / "metrics.csv").is_file():
        raise SystemExit(f"{out / 'metrics.csv'} is missing: run scripts/run_exp3.py first")
    ids = pd.read_csv(out / "metrics.csv", dtype={"id": str}).id.unique()
    instructions = {r["id"]: r["instruction"] for r in exp3.load_requests(args.photo_set)[0]}

    pairs, marks = [], []
    for number, photo_id in enumerate(ids, 1):
        folder = exp3.ROOT / ".cache" / "exp3" / args.photo_set / photo_id
        try:
            pair, rows = judge_photo(folder, instructions[photo_id], args.model)
        except RuntimeError as error:
            cause = error.__cause__
            if isinstance(cause, urllib.error.HTTPError) and cause.code == 404:
                raise SystemExit(f"the model is not there: ollama pull {args.model}") from error
            raise
        pairs.append({"id": photo_id, "judge": args.model, **pair})
        marks += [{"id": photo_id, "judge": args.model, **row} for row in rows]
        print(f"{number}/{len(ids)} {photo_id}", flush=True)

    pairs, marks = pd.DataFrame(pairs), pd.DataFrame(marks)
    summary = summarize(pairs, marks)
    pairs.to_csv(out / "judge_pairs.csv", index=False)
    marks.to_csv(out / "judge_marks.csv", index=False)
    summary.to_csv(out / "judge_summary.csv", index=False, float_format="%.5g")
    print(summary[["system", "metric", "images", "mean", "ci_low", "ci_high"]].round(3).to_string())
    asked = pairs[~pairs.agent_first.isin(["same", "invalid"])]
    asked = asked[asked.agent_second != "invalid"]
    if len(asked):
        # a judge that only looks at the position picks A both times
        flips = (asked.agent_first != asked.agent_second).mean()
        print(f"choices that changed when A and B were swapped: {flips:.0%} of {len(asked)}")
    print(f"invalid replies: {(marks.valid == 0).sum()} of {len(marks)} marks")


if __name__ == "__main__":
    main()

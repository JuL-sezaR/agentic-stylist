"""The week 5 tables: ablations on the first 20 dev ids, and quality against K.

    uv run python scripts/report_week5.py   # after the runs listed in README.md, "Week 5 runs"
    uv run python scripts/report_week5.py --split test --first 100   # the K sweep of a test run

Writes results/ablation.csv, results/exp1_k_sweep.csv and results/k_sweep.png from the saved
metrics (for test: only the sweep, as *_test). A run that is not on disk is printed as "not run" and left out. "Edited" counts come from
the traces, which are not committed: without them the column is empty.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from eval import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIRST = 20
FULL = "agent_start_steer"
ABLATIONS = {  # results folder -> the label in the tables
    "b0": "no edit (B0)",
    "b2": "single pass (B2)",
    FULL: "full agent (no region tool offered)",
    "start_only": "start alone, no loop",
    "ablation_no_critic": "single round, no critic",
    "ablation_numeric_critic": "numeric critic only (no judge)",
    "ablation_vlm_critic": "VLM critic only (no hard limits)",
    "ablation_region_start_only": "region_match start alone",
    "ablation_region_start": "agent starting from region_match",
    "agent_start": "agent without steering",
    "ablation_text_refs": "words for reference numbers (no steering)",
}
KS = (1, 3, 5, 10)
SWEEP = {  # system -> (results folder of K = 5, label, also run on the whole split, colour, marker)
    "b0": ("b0", "B0 no edit", True, "#6c757d", "x"),
    "b1": ("b1", "B1 histogram match", True, "#257de0", "o"),
    "b2": ("b2", "B2 single VLM call", False, "#f47230", "s"),
    "start_only": ("start_only", "start alone (moment match 0.25)", True, "#00b894", "^"),
    FULL: (FULL, "agent", False, "#f2a600", "D"),
}


def read(folder: Path, ids: list[str]) -> pd.DataFrame | None:
    """The per-image metrics of `ids`, or None when the run is not there or does not cover them."""
    path = folder / "metrics.csv"
    if not path.is_file():
        return None
    table = pd.read_csv(path).set_index("id")
    return table.loc[ids] if set(ids) <= set(table.index) else None


def edited(name: str, ids: list[str]) -> int | None:
    """How many images the loop returned an edit for."""
    paths = [ROOT / "traces" / name / f"{image_id}.json" for image_id in ids]
    if not all(path.is_file() for path in paths):
        return None
    traces = [json.loads(path.read_text("utf-8")) for path in paths]
    if "returned_round" not in traces[0]:
        return None
    return sum(trace["returned_round"] > 0 for trace in traces)


def ablation_table(ids: list[str]) -> pd.DataFrame:
    tables = {}
    for name in ABLATIONS:
        table = read(RESULTS / name, ids)
        if table is None:
            print(f"not run: {name}")
        else:
            tables[name] = table
    rows = stats.compare(tables, baseline="b2")  # difference, p and win rate are against B2
    against_full = stats.compare(tables, baseline=FULL).set_index(["system", "metric"])
    for ours, theirs in (("difference", "vs_full"), ("diff_low", "vs_full_low"),
                         ("diff_high", "vs_full_high"), ("wilcoxon_p", "vs_full_p"),
                         ("win_rate", "vs_full_win_rate")):
        rows[theirs] = [against_full.loc[(r.system, r.metric), ours] for r in rows.itertuples()]
    calls = {name: table.model_calls.mean() for name, table in tables.items()}
    rows["calls"] = rows.system.map(calls)
    rows["edited"] = rows.system.map({name: edited(name, ids) for name in tables}).astype("Int64")
    rows.insert(1, "label", rows.system.map(ABLATIONS))
    return rows


def sweep_table(split: list[str], first: int, suffix: str) -> pd.DataFrame:
    """Per K and system on the first ids (all comparable), and B1 and the start on the whole split."""
    parts = []
    for images, ids, systems in (
        (first, split[:first], list(SWEEP)),
        (len(split), split, [name for name, entry in SWEEP.items() if entry[2]]),
    ):
        for k in KS:
            tables = {}
            for name in systems:
                base = SWEEP[name][0]
                folder = RESULTS / f"{base}{suffix}"
                if k != 5 and base != "b0":
                    folder = RESULTS / "k_sweep" / f"{base}-k{k}{suffix}"
                table = read(folder, ids)
                if table is None:
                    print(f"not run: {name} at K={k} on {images} images")
                else:
                    tables[name] = table
            baseline = "b2" if "b2" in tables else next(iter(tables), None)
            if baseline is None:
                continue
            rows = stats.compare(tables, baseline=baseline)
            if baseline != "b2":  # no B2 on all 50: intervals only
                rows = rows[["system", "metric", "images", "mean", "ci_low", "ci_high"]]
            rows.insert(1, "k", k)
            parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def plot(sweep: pd.DataFrame, first: int, split: str, path: Path) -> None:
    data = sweep[sweep.metric == "delta_e00"]
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for offset, (name, (_, label, whole_split, colour, marker)) in enumerate(SWEEP.items()):
        line = data[(data.system == name) & (data.images == first)].sort_values("k")
        if line.empty:
            continue
        x = line.k + 0.12 * (offset - (len(SWEEP) - 1) / 2)  # so that the intervals do not sit on each other
        errors = [line["mean"] - line.ci_low, line.ci_high - line["mean"]]
        axis.errorbar(x, line["mean"], yerr=errors, color=colour, marker=marker, markersize=7,
                      linewidth=2, capsize=3, label=f"{label}, first {first}")
        whole = data[(data.system == name) & (data.images > first)].sort_values("k")
        if whole_split and not whole.empty:
            axis.plot(whole.k, whole["mean"], color=colour, linestyle="--", linewidth=1.5,
                      label=f"{label}, all {whole.images.iloc[0]}")
    axis.set_xticks(KS)
    axis.set_xlabel("reference photos per image (K)")
    axis.set_ylabel("mean dE00 to expert C (lower is better)")
    axis.set_title(f"Quality against K, {split} images (bars: 95% bootstrap)", fontsize=11)
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", color="#e5e5e5")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(fontsize=8, frameon=False, ncol=2, loc="lower center")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 5 tables from the saved runs.")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--first", type=int, default=FIRST, help="images of the B2 and agent sweep")
    args = parser.parse_args()
    ids = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))[args.split]
    suffix = "" if args.split == "dev" else f"-{args.split}"
    tag = suffix.replace("-", "_")

    sweep = sweep_table(ids, args.first, suffix)
    sweep.to_csv(RESULTS / f"exp1_k_sweep{tag}.csv", index=False, float_format="%.5g")
    plot(sweep, args.first, args.split, RESULTS / f"k_sweep{tag}.png")
    columns = ["system", "k", "images", "mean", "ci_low", "ci_high", "wilcoxon_p", "win_rate"]
    print(sweep[sweep.metric == "delta_e00"][columns].round(3).to_string(index=False))
    if args.split != "dev":
        return
    ablation = ablation_table(ids[:FIRST])
    ablation.to_csv(RESULTS / "ablation.csv", index=False, float_format="%.5g")
    shown = ["label", "mean", "ci_low", "ci_high", "difference", "wilcoxon_p", "win_rate",
             "vs_full", "vs_full_p", "vs_full_win_rate", "calls", "edited"]
    print(ablation[ablation.metric == "delta_e00"][shown].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

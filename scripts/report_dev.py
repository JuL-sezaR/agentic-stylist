"""The dev-set tables: every system on the tuning half, the held-out half and all 50.

    uv run python scripts/report_dev.py      # after run_experiment.py for every config

Writes results/dev_table.csv (means), results/dev_paired.csv (per-image dE00 differences with a 95%
bootstrap interval, a Wilcoxon p and the win rate) and results/dev_stats.csv (every system and
metric on all 50: interval, and the same comparison against B2), and prints what the traces did.
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from eval import runner, stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# agent_start_steer is the system in use and agent_start the same without steering; start_only is
# it without its loop; agent is week 3's (cost from the input)
SYSTEMS = (
    "b0", "b1", "b1_low", "b2", "grid", "agent",
    "start_only", "agent_hist", "agent_start", "agent_start_steer",
)
AGENT = "agent_start_steer"
PAIRS = (
    (AGENT, "b0"), (AGENT, "b2"), (AGENT, "b1_low"), (AGENT, "start_only"), (AGENT, "agent"),
    (AGENT, "agent_start"), ("agent_hist", "b1_low"), ("start_only", "b0"),
    ("b1_low", "b0"), ("agent", "b0"), ("grid", "b0"),
)
TUNING = 25  # first dev ids, on which the critic was tuned
COLUMNS = ["psnr", "ssim", "delta_e00", "lpips", "seconds", "model_calls"]


def load(dev: list[str]) -> dict[str, pd.DataFrame]:
    tables = {}
    for name in SYSTEMS:
        table = pd.read_csv(RESULTS / name / "metrics.csv").set_index("id")
        if sorted(table.index) != sorted(dev):
            raise SystemExit(f"results/{name}/metrics.csv does not cover the dev set: rerun it")
        tables[name] = table.loc[dev]
    return tables


def tables(metrics: dict[str, pd.DataFrame], dev: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    halves = {"tuning": dev[:TUNING], "held_out": dev[TUNING:], "all": dev}
    means, paired = [], []
    for half, ids in halves.items():
        for name, table in metrics.items():
            means.append({"half": half, "system": name} | table.loc[ids, COLUMNS].mean().to_dict())
        for name, other in PAIRS:
            ours, theirs = metrics[name].delta_e00[ids], metrics[other].delta_e00[ids]
            row = stats.paired(ours, theirs, "delta_e00")
            paired.append(
                {"half": half, "system": name, "against": other}
                | {"delta_e00_difference": row["difference"], "ci_low": row["diff_low"]}
                | {"ci_high": row["diff_high"], "better": int((ours < theirs).sum())}
                | {"worse": int((ours > theirs).sum()), "images": len(ids)}
                | {"wilcoxon_p": row["wilcoxon_p"], "win_rate": row["win_rate"]}
            )
    return pd.DataFrame(means), pd.DataFrame(paired)


def trace_facts(dev: list[str], metrics: dict[str, pd.DataFrame]) -> None:
    stops, calls, issues, scores = Counter(), Counter(), Counter(), Counter()
    returned_edit, made_worse, over_limit, verdicts, valid_verdicts = [], [], 0, 0, 0
    for image_id in dev:
        trace = json.loads((ROOT / "traces" / AGENT / f"{image_id}.json").read_text("utf-8"))
        stops[trace["stop_reason"]] += 1
        if trace["returned_round"]:
            returned_edit.append(image_id)
            start = metrics["start_only"].delta_e00[image_id]  # did the loop's edit help?
            if metrics[AGENT].delta_e00[image_id] > start:
                made_worse.append(image_id)
        for entry in trace["rounds"]:
            calls[entry["action"]["tool"] if "action" in entry else "invalid reply"] += 1
            over_limit += "report" in entry and not entry["report"]["eligible"]
            verdict = entry.get("judge")
            if verdict:
                verdicts += 1
                if verdict["valid"]:
                    valid_verdicts += 1
                    issues.update(verdict["issues"])
                    scores[verdict["style_match"], verdict["naturalness"]] += 1
    print(f"\nstops: {dict(stops)}")
    print(f"planned calls: {dict(calls)}; over a hard limit: {over_limit}")
    print(f"changed the start: {len(returned_edit)}, of which worse than the start: {len(made_worse)}")
    print(f"judge replies valid: {valid_verdicts}/{verdicts}")
    print(f"(style_match, naturalness): {dict(sorted(scores.items()))}")
    print(f"issues named: {dict(issues.most_common())}")


def main() -> None:
    dev = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))["dev"]
    metrics = load(dev)
    means, paired = tables(metrics, dev)
    means.to_csv(RESULTS / "dev_table.csv", index=False, float_format="%.4f")
    paired.to_csv(RESULTS / "dev_paired.csv", index=False, float_format="%.4f")
    per_system = stats.compare(metrics, baseline="b2")
    per_system.to_csv(RESULTS / "dev_stats.csv", index=False, float_format="%.5g")
    print(means.round(3).to_string(index=False))
    print(paired.round(2).to_string(index=False))
    trace_facts(dev, metrics)


if __name__ == "__main__":
    main()

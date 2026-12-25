"""Evidence for the error analysis: the worst 10% of dev by dE00 of the agent, with a proposed class.

    uv run python scripts/error_analysis.py   # needs data/ and results/agent_start_steer/outputs/

Writes results/error_cases.csv (numbers only). The expert retouch is used here for scoring: after
the run, never by the agent. The classes are proposals for the team, who fill `team_label`.
"""

import json
from pathlib import Path

import pandas as pd

from eval import critic, metrics, runner
from tools.color import hist_match, moment_match
from tools.profile import build_style_profile
from tools.registry import apply_call

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "fivek" / "srgb"
RESULTS = ROOT / "results"
SHARE = 0.1
K = 5


def flat(images):  # the CLIP embedding plays no part here
    return [[1.0]] * len(images)


def evidence(image_id: str, splits: dict, start: dict) -> dict:
    """How far the expert's retouch is from the references' look, and what the critic thinks of it
    next to the agent's answer."""
    refs = [
        runner.load_image(IMAGES / "expert_c", ref) for ref in splits["references"][image_id][:K]
    ]
    look = critic.reference_look(refs)
    photo = runner.load_image(IMAGES / "input", image_id)
    expert = runner.load_image(IMAGES / "expert_c", image_id)
    result = runner.load_image(RESULTS / "agent_start_steer" / "outputs", image_id)
    profile, itself = (build_style_profile(images, embed=flat) for images in (refs, [expert]))
    # what the matching tools reach when the reference is the expert's retouch itself
    reachable = min(
        metrics.delta_e00(expert, tool(photo, itself)) for tool in (hist_match, moment_match)
    )
    started = apply_call(photo, start, profile)
    of_expert = critic.report(photo, expert, look, start=started)
    return {
        "id": image_id,
        "expert_gap_to_references": of_expert["style_distance"],
        "photo_gap_to_references": critic.style_distance(critic.look_stats(photo), look),
        "critic_score_expert": of_expert["score"],
        "critic_score_result": critic.report(photo, result, look, start=started)["score"],
        "expert_passes_limits": of_expert["eligible"],
        "delta_e00_expert_as_reference": reachable,
    }


def proposal(row: pd.Series, typical: pd.Series) -> str:
    """The first that applies; see docs/error-analysis.md."""
    if row.delta_e00_expert_as_reference > typical.delta_e00:
        return "tool limit"
    if row.expert_gap_to_references > typical.expert_gap_to_references:
        return "reference mismatch"
    if row.critic_score_expert <= row.critic_score_result or not row.expert_passes_limits:
        return "critic misjudgement"
    return "unclear"


def main() -> None:
    splits = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    dev = splits["dev"]
    start = runner.load_config(ROOT / "configs" / "agent_start_steer.yaml").start
    table = pd.DataFrame([evidence(image_id, splits, start) for image_id in dev]).set_index("id")
    for column, system in (("delta_e00", "agent_start_steer"), ("delta_e00_no_edit", "b0"),
                           ("delta_e00_start", "start_only"), ("delta_e00_b1", "b1")):
        table[column] = pd.read_csv(RESULTS / system / "metrics.csv").set_index("id").delta_e00
    typical = table.median(numeric_only=True)
    worst = table.nlargest(round(SHARE * len(dev)), "delta_e00").copy()
    worst["proposed"] = [proposal(row, typical) for row in worst.itertuples()]
    worst["team_label"] = ""
    worst.to_csv(RESULTS / "error_cases.csv", float_format="%.4f")
    print(worst.round(2).T.to_string())
    print("\ndev medians:")
    print(typical.round(3).to_string())
    prefers = (table.critic_score_expert > table.critic_score_result).sum()
    print(f"\ncritic scores the expert above the agent's result on {prefers}/{len(table)} images")
    gain = table.delta_e00_start - table.delta_e00
    print("loop helped most:", gain.nlargest(2).round(2).to_dict())
    print("loop hurt most:", gain.nsmallest(2).round(2).to_dict())
    print("best results:", table.delta_e00.nsmallest(2).round(2).to_dict())


if __name__ == "__main__":
    main()

"""One run's JSON trace as readable text."""

from collections.abc import Mapping

from agent.loop import describe


def _numbers(report: Mapping) -> str:
    failed = [name for name, ok in report["passes"].items() if not ok]
    return (
        f"score {report['score']:.3f}, style distance {report['style_distance']:.3f}, "
        f"edit size {report['edit_size']:.1f}, LPIPS {report['lpips_input']:.3f}, "
        f"edge SSIM {report['edge_ssim_input']:.3f}, tone order {report['tone_order']:.3f}, "
        f"new clipping {report['new_clipped_pct']:.1f}%"
        + (f"; FAILED {', '.join(failed)}" if failed else "")
    )


def _round(entry: Mapping) -> list[str]:
    lines = [f"round {entry['round']}: {entry.get('observed_difference') or entry.get('error', '')}"]
    if "action" in entry:
        lines.append(f"  call:     {describe(entry['action'])}")
    if "report" in entry:
        lines.append(f"  critic:   {_numbers(entry['report'])}")
    verdict = entry.get("judge")
    if verdict and verdict["valid"]:
        lines.append(
            f"  judge:    style {verdict['style_match']}/5, natural {verdict['naturalness']}/5, "
            f"issues {', '.join(verdict['issues']) or 'none'}; {verdict['suggested_fix']}"
        )
    elif verdict:
        lines.append(f"  judge:    invalid reply ({verdict['error'].splitlines()[0]})")
    return [*lines, f"  decision: {entry['decision']}"]


def format_trace(record: Mapping) -> str:
    lines = [f"{record['id']} ({record['system']}), references: {', '.join(record['references'])}"]
    if "start" in record:
        lines.append(f"input:      {_numbers(record['start'])}")
    for entry in record.get("rounds", []):
        lines += _round(entry)
    if "stop_reason" in record:
        lines.append(
            f"stop: {record['stop_reason']}; {record['note']}; {record['model_calls']} model calls"
        )
    if "metrics" in record:
        scores = ", ".join(f"{name} {value:.2f}" for name, value in record["metrics"].items())
        lines.append(f"against the expert (scoring only): {scores}")
    return "\n".join(lines)

from eval.trace import format_trace

REPORT = {
    "score": -0.31,
    "style_distance": 0.2,
    "lpips_input": 0.1,
    "edge_ssim_input": 0.9,
    "tone_order": 0.999,
    "new_clipped_pct": 1.5,
    "edit_size": 4.0,
    "passes": {"lpips_input": True},
}


def test_a_run_reads_as_text():
    verdict = {"valid": True, "style_match": 3, "naturalness": 4, "issues": ["too_dark"]}
    record = {
        "id": "a1",
        "system": "agent",
        "references": ["p1", "p2"],
        "start": REPORT,
        "rounds": [
            {
                "round": 1,
                "valid": True,
                "observed_difference": "darker",
                "action": {"tool": "hist_match", "alpha": 0.5},
                "report": REPORT,
                "judge": verdict | {"suggested_fix": "brighten"},
                "decision": "kept",
            },
            {"round": 2, "valid": False, "error": "bad JSON", "decision": "invalid plan"},
        ],
        "stop_reason": "stalled",
        "note": "returned the result of round 1",
        "model_calls": 3,
        "metrics": {"delta_e00": 9.5},
    }

    text = format_trace(record)

    for part in ("hist_match(alpha 0.5)", "too_dark", "brighten", "bad JSON", "stalled", "9.50"):
        assert part in text


def test_a_trace_without_rounds_still_prints():
    assert "a1" in format_trace({"id": "a1", "system": "b0", "references": []})

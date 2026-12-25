import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench_vlm.py"
spec = importlib.util.spec_from_file_location("bench_vlm", SCRIPT)
bench_vlm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench_vlm)


def test_summary_averages_successful_calls_only_and_lists_failures():
    calls = [(10.0, True), (2.0, True), (100.0, False), (4.0, True)]  # (seconds, succeeded)

    text = bench_vlm.summarize(calls)

    assert "valid 3/4" in text
    assert "first call 10.0s" in text
    assert "3.0s average of 2 successful calls" in text
    assert "failed: #3 after 100.0s" in text


def test_summary_without_any_successful_later_call():
    text = bench_vlm.summarize([(5.0, False), (6.0, False)])

    assert "valid 0/2" in text and "no average" in text

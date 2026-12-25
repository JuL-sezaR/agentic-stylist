import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_fivek.py"
spec = importlib.util.spec_from_file_location("prepare_fivek", SCRIPT)
prepare_fivek = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_fivek)


def test_a_file_cut_to_a_few_bytes_is_reported_instead_of_ending_the_run(tmp_path, monkeypatch):
    for folder, suffix in (("dng", ".dng"), ("expert_c", ".tif")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"a1{suffix}").write_bytes(b"II*\x00\x08\x00")  # half a TIFF header
    monkeypatch.setattr(prepare_fivek, "SOURCE", tmp_path)
    monkeypatch.setattr(prepare_fivek, "OUT", tmp_path / "srgb")

    reason = prepare_fivek.attempt("a1")

    assert reason is not None

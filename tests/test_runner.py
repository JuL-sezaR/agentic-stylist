import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pydantic import ValidationError

from agent import vlm
from eval import runner
from tools.color import moment_match
from tools.profile import build_style_profile

DEV, POOL = ["d1", "d2", "d3"], ["p1", "p2"]
SPLITS = {"dev": DEV, "test": ["t1"], "references": {i: POOL for i in [*DEV, "t1"]}}
LEVELS = {"d1": 40, "d2": 90, "d3": 140, "p1": 180, "p2": 200}


def flat(level):
    return np.full((64, 64, 3), level, np.uint8)


@pytest.fixture
def folders(tmp_path):
    for folder, offset in (("input", 0), ("expert_c", 10)):
        (tmp_path / folder).mkdir()
        for image_id, level in LEVELS.items():
            Image.fromarray(flat(level + offset)).save(tmp_path / folder / f"{image_id}.png")
    return {"images": tmp_path, "out": tmp_path / "results", "traces": tmp_path / "traces"}


def fake_profile(refs):
    return build_style_profile(refs, embed=lambda images: np.ones((len(images), 3)))


def fake_score(expert, result):
    return {"error": float(np.abs(expert.astype(int) - result).mean())}


def run(folders, system="b0", **more):
    config = runner.Config(name=f"x_{system}", system=system, k=2)
    return runner.run_experiment(
        config, splits=SPLITS, build_profile=fake_profile, measure=fake_score, **folders, **more
    )


def test_b0_writes_one_row_per_image_a_summary_outputs_and_traces(folders):
    rows = run(folders)

    folder = folders["out"] / "x_b0"
    saved = pd.read_csv(folder / "metrics.csv")
    assert list(saved.id) == list(rows.id) == DEV
    assert saved.error.tolist() == [10, 10, 10] and saved.model_calls.tolist() == [0, 0, 0]
    assert {"seconds", "new_calls"} <= set(saved.columns)
    summary = pd.read_csv(folder / "summary.csv", index_col="column")
    assert summary.loc["error", ["mean", "ci_low", "ci_high"]].tolist() == [10, 10, 10]
    assert np.array_equal(np.asarray(Image.open(folder / "outputs" / "d1.png")), flat(40))
    trace = json.loads((folders["traces"] / "x_b0" / "d1.json").read_text("utf-8"))
    assert trace["references"] == POOL and trace["metrics"] == {"error": 10}


def test_a_system_gets_the_reference_retouches_and_never_the_targets(folders, monkeypatch):
    seen = []

    def spy(image, refs, profile):
        seen.append([int(r[0, 0, 0]) for r in refs])
        return image.copy(), {"model_calls": 0}

    monkeypatch.setattr(runner, "system_for", lambda name, cache_dir: spy)

    run(folders, system="b1", limit=2)

    assert seen == [[190, 210], [190, 210]]  # expert_c of p1 and p2 only


def test_b1_moves_the_photo_to_the_reference_look(folders):
    run(folders, system="b1")

    result = np.asarray(Image.open(folders["out"] / "x_b1" / "outputs" / "d1.png"))
    assert 185 <= result.mean() <= 215


def test_b2_asks_once_per_image_and_a_second_run_makes_no_call(folders, tmp_path, monkeypatch):
    plan = {"observed_difference": "-", "calls": [{"tool": "hist_match", "alpha": 0.5}]}
    monkeypatch.setattr(vlm, "_chat", lambda body: json.dumps(plan))

    first, second = (run(folders, system="b2", cache_dir=tmp_path / "cache") for _ in range(2))

    assert first.new_calls.tolist() == [1, 1, 1] and second.new_calls.tolist() == [0, 0, 0]
    assert second.model_calls.tolist() == [1, 1, 1] and second.valid.all()
    assert first.error.tolist() == second.error.tolist()


def test_the_test_split_needs_the_flag(folders):
    config = runner.Config(name="x", system="b0", split="test")

    with pytest.raises(ValueError, match="--allow-test"):
        runner.run_experiment(config, splits=SPLITS, **folders)

    assert not folders["out"].exists()
    assert runner.split_ids(SPLITS, "test", allow_test=True) == ["t1"]
    assert runner.split_ids(SPLITS, "dev", allow_test=False) == DEV


def test_a_target_among_its_own_references_is_refused(folders):
    leaky = {**SPLITS, "references": {i: ["d1", "p1"] for i in DEV}}

    with pytest.raises(ValueError, match="own references"):
        runner.run_experiment(
            runner.Config(name="x", system="b0", k=2),
            splits=leaky,
            build_profile=fake_profile,
            measure=fake_score,
            **folders,
        )


@pytest.mark.parametrize(
    "change", [{"system": "b9"}, {"split": "train"}, {"k": 0}, {"name": "../x"}, {"typo": 1}]
)
def test_a_bad_config_is_refused(change, tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(json.dumps({"name": "x", "system": "b0"} | change), "utf-8")

    with pytest.raises(ValidationError):
        runner.load_config(path)


def test_plan_spread_counts_how_much_the_settings_vary():
    hist = {"tool": "hist_match", "alpha": 0.5}
    traces = [
        {"valid": True, "calls": [hist]},
        {"valid": True, "calls": [hist | {"alpha": 0.9}]},
        {"valid": True, "calls": [hist]},
        {"valid": False, "error": "x"},
    ]

    plans, table = runner.plan_spread(traces)

    assert plans == 2
    row = table.loc["hist_match.alpha"]
    assert (row.images, row.distinct, row["min"], row["max"]) == (3, 2, 0.5, 0.9)


def test_plan_spread_of_no_valid_reply_is_empty_not_an_error():
    plans, table = runner.plan_spread([{"valid": False, "error": "x"}])

    assert plans == 0 and table.empty


def test_the_agent_system_runs_the_loop_and_counts_its_calls(folders, monkeypatch):
    def loop(image, refs, profile, *, cache_dir):
        return image.copy(), {"model_calls": 3, "valid": True}

    monkeypatch.setattr(runner, "run_agent", loop)

    rows = run(folders, system="agent")

    assert rows.model_calls.tolist() == [3, 3, 3] and rows.valid.tolist() == [1, 1, 1]


def test_the_low_strength_control_edits_less_than_b1(folders):
    low = run(folders, system="b1_low", limit=1).error[0]
    full = run(folders, system="b1", limit=1).error[0]

    assert low != full


def test_a_limited_run_does_not_overwrite_the_full_results(folders):
    run(folders)

    run(folders, limit=2)

    full = pd.read_csv(folders["out"] / "x_b0" / "metrics.csv")
    short = pd.read_csv(folders["out"] / "x_b0-limit2" / "metrics.csv")
    assert len(full) == 3 and len(short) == 2
    assert len(list((folders["traces"] / "x_b0-limit2").iterdir())) == 2


def test_the_fixed_system_applies_its_one_call_without_the_model():
    call = {"tool": "moment_match", "alpha": 0.25}
    system = runner.system_for("fixed", None, start=call)
    image = np.random.default_rng(0).integers(0, 256, (16, 16, 3), np.uint8)
    profile = build_style_profile([image // 2], embed=lambda images: np.ones((len(images), 3)))

    result, trace = system(image, [], profile)

    assert trace == {"model_calls": 0} and np.array_equal(result, moment_match(image, profile, 0.25))


def test_first_shortens_the_split_and_keeps_the_folder_name(folders):
    config = runner.Config(name="short", system="b0", k=2, first=2)

    rows = runner.run_experiment(
        config, splits=SPLITS, build_profile=fake_profile, measure=fake_score, **folders
    )

    assert rows.id.tolist() == DEV[:2] and (folders["out"] / "short" / "metrics.csv").is_file()


def test_an_override_renames_the_run_and_is_validated():
    config = runner.Config(name="b1", system="b1")

    changed = runner.override(config, k=3, split="test", first=None)

    assert (changed.name, changed.k, changed.split, changed.first) == ("b1-k3-test", 3, "test", None)
    assert runner.override(config, k=None) == config
    assert runner.override(config, k=5, split="dev").name == "b1"  # nothing differs
    assert runner.override(config, first=20).name == "b1"  # keeps folder for report_week5.py
    with pytest.raises(ValidationError):
        runner.override(config, k=11)


def test_shorter_first_run_refuses_to_overwrite_full_metrics(folders):
    run(folders)
    shorter = runner.Config(name="x_b0", system="b0", k=2, first=2)

    with pytest.raises(ValueError, match="refusing to overwrite"):
        runner.run_experiment(
            shorter, splits=SPLITS, build_profile=fake_profile, measure=fake_score, **folders
        )

    saved = pd.read_csv(folders["out"] / "x_b0" / "metrics.csv")
    assert len(saved) == 3

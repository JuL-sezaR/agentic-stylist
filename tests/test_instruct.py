import json

import numpy as np
import pytest

from agent import router, vlm
from agent.instruct import crop_around, edit_loop, judge_edit
from agent.router import run_request
from tools.edit import EditRefused

PHOTO = np.zeros((8, 8, 3), np.uint8)


def verdict(done, *issues, target="", natural=5, defects=()):
    return {"valid": True, "instruction_done": done, "issues": list(issues), "target": target,
            "naturalness": natural, "defects": list(defects)}


def run(verdicts, *, found=True, refuse=()):
    """The fake editor writes 10 x (seed + 1) into the image, so the result tells which was kept."""
    replies, grounds = iter(verdicts), []

    def ground_fn(image, phrase, grow):
        grounds.append((phrase, grow))
        return np.full(image.shape[:2], found)

    def edit_fn(image, instruction, mask, seed):
        if seed in refuse:
            raise EditRefused("no")
        return image + np.uint8(10 * (seed + 1))

    result, trace = edit_loop(
        PHOTO, "do it", "the thing", ground_fn=ground_fn, edit_fn=edit_fn,
        judge_fn=lambda original, result: next(replies),
    )
    return int(result[0, 0, 0]), trace, grounds


def test_a_clean_done_edit_stops_the_loop_but_is_never_called_accepted():
    value, trace, grounds = run([verdict(4, natural=4)])

    assert value == 10 and trace["stop_reason"] == "early_stop" and len(grounds) == 1
    assert trace["note"].startswith("best attempt, please check")
    assert "accepted" not in json.dumps(trace)


def test_low_naturalness_or_a_defect_uses_all_attempts_and_returns_the_best():
    value, trace, _ = run(
        [verdict(3, natural=3), verdict(5, natural=3), verdict(4, natural=4, defects=["a smear"])]
    )

    assert value == 20 and trace["stop_reason"] == "round_budget" and len(trace["rounds"]) == 3
    assert trace["note"] == "best attempt, please check: returned the result of round 2"


def test_a_badly_damaged_result_is_never_returned():
    value, trace, _ = run([verdict(5, natural=1)] * 3)

    assert value == 0 and trace["returned_round"] == 0


def test_the_judge_is_asked_about_defects_and_naturalness(tmp_path, monkeypatch):
    sent = []
    reply = {"comparison": "-", "defects": ["cut off"], "issues": [], "target": "cup",
             "instruction_done": 5, "naturalness": 2}

    def chat(body):
        sent.append(body["messages"][0]["content"])
        return json.dumps(reply)

    monkeypatch.setattr(vlm, "_chat", chat)

    answer = judge_edit(PHOTO, PHOTO, "make it blue", cache_dir=tmp_path)

    assert answer["valid"] and answer["defects"] == ["cut off"] and answer["naturalness"] == 2
    assert "defects:" in sent[0] and "naturalness:" in sent[0]


def test_a_retry_takes_the_knob_of_the_issue_and_the_best_attempt_is_returned():
    value, trace, grounds = run(
        [verdict(3, "not_done"), verdict(2, "wrong_object", target="the cup"), verdict(2)]
    )

    assert value == 10 and trace["returned_round"] == 1 and trace["stop_reason"] == "round_budget"
    assert grounds[1][1] > grounds[0][1] and grounds[2][0] == "the cup"


def test_nothing_good_enough_leaves_the_photo_unchanged():
    for value, trace, _ in (run([verdict(1)] * 3), run([verdict(5)] * 2, refuse=(0, 1, 2))):
        assert value == 0 and trace["returned_round"] == 0

    value, trace, grounds = run([], found=False)
    assert value == 0 and trace["stop_reason"] == "target_not_found" and len(grounds) == 1


def routed(refs, instruction, mode):
    asked = []

    def route(image, instruction, has_refs):
        asked.append(has_refs)
        return {"mode": mode, "target": "the thing"}

    result, trace = run_request(
        PHOTO, refs=refs, instruction=instruction, route=route,
        style=lambda image, refs: (image + np.uint8(1), {}),
        instruct=lambda image, instruction, target: (image * np.uint8(3), {}),
    )
    return int(result[0, 0, 0]), trace["mode"], len(asked)


def test_the_inputs_decide_the_mode_where_they_can():
    assert routed([PHOTO], None, "both") == (1, "style", 0)
    assert routed([], "do it", "style") == (0, "instruction", 1)  # asked for the target only
    assert routed([PHOTO], "do it", "instruction") == (3, "both", 1)  # refs are never dropped
    assert routed([PHOTO], "do it", "style") == (1, "style", 1)  # style-only request stays style
    assert routed([PHOTO], "do it", "both") == (3, "both", 1)  # style first, then the edit

    _, trace = run_request(
        PHOTO,
        refs=[PHOTO],
        instruction="make the cup blue",
        route=lambda img, text, has_refs: {"mode": "instruction", "target": "the cup"},
        style=lambda img, refs: (img, {}),
        instruct=lambda img, text, target: (img, {}),
    )
    assert trace["mode"] == "both" and trace["routed"] == "instruction"


def test_the_judge_is_shown_the_masked_part_enlarged():
    image = np.zeros((100, 200, 3), np.uint8)
    image[40:60, 50:90] = 255
    mask = image[..., 0] > 0

    part = crop_around(image, mask)

    assert max(part.shape[:2]) == 448 and part.shape[1] > part.shape[0]
    assert part.mean() > 100  # mostly the masked square, not the black surroundings


def test_the_style_path_starts_from_the_low_match_and_steers(monkeypatch):
    seen = {}

    def fake_agent(image, refs, profile, **options):
        seen.update(options)
        return image, {}

    monkeypatch.setattr("agent.router.run_agent", fake_agent)
    monkeypatch.setattr("agent.router.build_style_profile", lambda refs: None)
    photo = np.full((8, 8, 3), 100, np.uint8)

    result, _ = router.run_style(photo, [photo])

    assert np.array_equal(result, photo)
    assert seen == {"start": router.STYLE_START, "steered": True}


def test_all_safety_refusals_report_safety_checker_in_note():
    value, trace, _ = run([verdict(5)] * 3, refuse=(0, 1, 2))

    assert value == 0 and trace["returned_round"] == 0
    assert "safety checker" in trace["note"]


def test_router_counts_route_call_and_wraps_invalid_route_reply():
    _, trace = run_request(
        PHOTO,
        refs=[PHOTO],
        instruction="make it blue",
        route=lambda img, text, has_refs: {"mode": "both", "target": "the cup"},
        style=lambda img, refs: (img, {"model_calls": 2}),
        instruct=lambda img, text, target: (img, {"model_calls": 3}),
    )
    assert trace["model_calls"] == 6

    def broken_route(img, text, has_refs):
        raise vlm.NoAnswer("cut off")

    with pytest.raises(RuntimeError, match="routing VLM reply was invalid"):
        run_request(PHOTO, instruction="make it blue", route=broken_route)


def test_router_run_style_transfers_back_to_full_resolution(monkeypatch):
    large = np.full((600, 800, 3), 100, np.uint8)
    transferred = []

    monkeypatch.setattr("agent.router.build_style_profile", lambda refs: None)
    monkeypatch.setattr(
        "agent.router.run_agent",
        lambda small, refs, profile, **kw: (small + np.uint8(10), {"model_calls": 1}),
    )

    def spy_transfer(full, small, small_result):
        transferred.append((full.shape, small.shape))
        return full + np.uint8(10)

    monkeypatch.setattr("agent.router.transfer", spy_transfer)

    out, trace = router.run_style(large, [large])

    assert out.shape == large.shape and trace["model_calls"] == 1
    assert transferred == [((600, 800, 3), (384, 512, 3))]

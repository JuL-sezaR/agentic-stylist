"""Experiment 2 on MagicBrush DEV turns: a single editor pass against ground, edit, judge, retry.

    uv run python scripts/run_magicbrush.py [--limit N]   # results/exp2_{magicbrush,summary}.csv
    uv run python scripts/run_magicbrush.py --split test --allow-test      # ..._test.csv, frozen

`single_pass` is the MagicBrush InstructPix2Pix editor once on the whole photo; `agent` is
agent.instruct with the target named by the router; `no_edit` returns the source (the floor that
pixel errors must be read against). `success` is the VLM judge's mark of at least 4 on the crop of
MagicBrush's own mask; the same VLM picks the agent's attempt, and it cannot tell good edits from
bad (week 4 review), so it is no measure of quality. Both csv files are rewritten after every turn. Pictures stay in .cache/exp2/.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pydantic import ValidationError

from agent import instruct, router, vlm
from eval import instruction, stats
from eval.magicbrush import turns
from tools.clip import clip_embed, dino_embed
from tools.edit import EditRefused, magicbrush_edit

ROOT = Path(__file__).resolve().parents[1]
PICTURES = ROOT / ".cache" / "exp2"
METRICS = ("l1", "l2", "clip_i", "dino", "clip_in_mask", "leakage", "success")
SEED = 0  # the agent's first attempt uses the same one


def single_pass(source: np.ndarray, text: str) -> tuple[np.ndarray, dict]:
    try:
        result = magicbrush_edit(source, text, SEED)
    except EditRefused as error:
        return source.copy(), {"model_calls": 0, "note": str(error)}
    if result.shape != source.shape:  # the editor rounds sizes down to a multiple of 8
        result = np.array(Image.fromarray(result).resize(source.shape[1::-1]))
    return result, {"model_calls": 0, "note": ""}


def agent(source: np.ndarray, text: str) -> tuple[np.ndarray, dict]:
    try:
        target = router.ask_route(source, text, False)["target"].strip()
    except (ValidationError, vlm.NoAnswer) as error:
        return source.copy(), {"model_calls": 1, "note": f"no target: {type(error).__name__}"}
    if not target:
        return source.copy(), {"model_calls": 1, "note": "no target named"}
    result, trace = instruct.instruct(source, text, target)
    return result, {
        "model_calls": trace["model_calls"] + 1,
        "rounds": len(trace["rounds"]),
        "note": trace["stop_reason"],
    }


def score(turn: dict, result: np.ndarray) -> dict:
    source, target, mask, text = (turn[name] for name in ("source", "target", "mask", "instruction"))
    verdict = instruct.judge_edit(
        instruct.crop_around(source, mask), instruct.crop_around(result, mask), text
    )
    done = verdict["instruction_done"] if verdict["valid"] else 0
    return {
        "l1": instruction.l1(target, result),
        "l2": instruction.l2(target, result),
        "clip_i": instruction.similarity(target, result, clip_embed),
        "dino": instruction.similarity(target, result, dino_embed),
        "clip_in_mask": instruction.text_score(result, mask, text),
        "leakage": instruction.leakage(source, result, mask),
        "judged_done": done,
        "success": int(done >= instruct.STOP_AT),
    }


def write(rows: list[dict], tag: str) -> None:
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / f"exp2_magicbrush{tag}.csv", index=False, float_format="%.5g")
    by_system = {name: part.set_index("id") for name, part in table.groupby("system", sort=False)}
    summary = stats.compare(by_system, baseline="single_pass", metrics=METRICS)
    summary.to_csv(ROOT / "results" / f"exp2_summary{tag}.csv", index=False, float_format="%.5g")


def output_tag(split: str, limit: int | None) -> str:
    """Suffix for output CSVs so limited runs never overwrite full split results."""
    tag = "" if split == "dev" else f"_{split}"
    if limit is not None:
        tag += f"_limit{limit}"
    return tag


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2 on MagicBrush dev turns.")
    parser.add_argument("--limit", type=int, help="only the first N turns")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--allow-test", action="store_true", help="really run the frozen test turns")
    args = parser.parse_args()
    chosen = turns(args.split, allow_test=args.allow_test)[: args.limit]
    tag = output_tag(args.split, args.limit)
    PICTURES.mkdir(parents=True, exist_ok=True)
    systems = {
        "no_edit": lambda source, text: (source.copy(), {"model_calls": 0, "note": ""}),
        "single_pass": single_pass,
        "agent": agent,
    }
    rows: list[dict] = []
    for number, turn in enumerate(chosen, 1):
        key = f"{turn['id']}-{turn['turn']}"
        for name, system in systems.items():
            calls, started = vlm.real_calls, time.perf_counter()
            result, facts = system(turn["source"], turn["instruction"])
            seconds = time.perf_counter() - started
            Image.fromarray(result).save(PICTURES / f"{key}-{name}.png")
            rows.append(
                {"id": key, "system": name, **score(turn, result), "seconds": seconds}
                | {
                    "model_calls": facts["model_calls"],
                    "new_calls": vlm.real_calls - calls,
                    "rounds": facts.get("rounds", ""),
                }
                | {"note": facts["note"]}
            )
        write(rows, tag)
        print(f"{number}/{len(chosen)} {key}", flush=True)
    table = pd.DataFrame(rows)
    means = table.groupby("system", sort=False)[[*METRICS, "seconds", "model_calls"]].mean()
    print(means.round(4).to_string())
    print(json.dumps(table[table.system == "agent"].note.value_counts().to_dict()))


if __name__ == "__main__":
    main()

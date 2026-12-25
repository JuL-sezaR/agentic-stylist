"""The experiment runner: one config, one split, one system; a metrics row per image."""

import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from agent import vlm
from agent.b2 import run_b2
from agent.grid import best_of_grid
from agent.loop import run_agent
from eval import metrics, stats
from tools.color import hist_match
from tools.profile import build_style_profile
from tools.region import with_regions
from tools.registry import apply_call

LOW_ALPHA = 0.25  # of the b1_low control


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^\w[\w.-]*$")  # a folder name under results/
    system: Literal["b0", "b1", "b1_low", "b2", "grid", "agent", "fixed"]
    split: Literal["dev", "test"] = "dev"
    k: int = Field(default=5, ge=1, le=10)  # reference photos per image
    start: dict[str, str | float] | None = None  # agent: where the loop begins; fixed: the edit
    steer: bool = False  # agent: slider directions from the measured numbers
    critic: Literal["both", "numeric", "vlm", "none"] = "both"  # agent ablations
    words: bool = False  # agent ablation: the planner reads a description, not reference numbers
    first: int | None = Field(default=None, ge=1)  # only the first N ids of the split


def load_config(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text("utf-8")))


def override(config: Config, **changes) -> Config:
    """A validated copy with the changes that are not None; another k or split gets its own name."""
    changes = {key: value for key, value in changes.items() if value is not None}
    suffix = f"-k{changes['k']}" if changes.get("k", config.k) != config.k else ""
    suffix += f"-{changes['split']}" if changes.get("split", config.split) != config.split else ""
    return Config.model_validate(config.model_dump() | changes | {"name": config.name + suffix})


def split_ids(splits: Mapping, name: str, allow_test: bool) -> list[str]:
    if name == "test" and not allow_test:
        raise ValueError("the test split is frozen: running it needs --allow-test")
    return splits[name]


def run_name(config: Config, limit: int | None) -> str:
    """The folder a run writes to: a limited run never overwrites the full results."""
    return config.name if limit is None else f"{config.name}-limit{limit}"


def load_image(folder: Path, image_id: str) -> np.ndarray:
    with Image.open(folder / f"{image_id}.png") as image:
        return np.array(image.convert("RGB"))  # writable: torch warns about views


def score(expert: np.ndarray, result: np.ndarray) -> dict[str, float]:
    names = ("psnr", "ssim", "delta_e00", "lpips")
    return {name: getattr(metrics, name)(expert, result) for name in names}


def system_for(name: str, cache_dir: Path, **agent_options) -> Callable:
    """(image, reference images, their profile) -> (result, trace)."""

    def b2(image, refs, profile):
        result, trace = run_b2(image, refs, profile, cache_dir=cache_dir)
        return result, {"model_calls": 1, **trace}

    def b1_low(image, refs, profile):
        return hist_match(image, profile, alpha=LOW_ALPHA), {"model_calls": 0}

    def fixed(image, refs, profile):  # the agent's start alone: what the loop has to beat
        return apply_call(image, agent_options["start"], profile), {"model_calls": 0}

    def agent(image, refs, profile):
        return run_agent(image, refs, profile, cache_dir=cache_dir, **agent_options)

    return {
        "b0": lambda image, refs, profile: (image.copy(), {"model_calls": 0}),
        "b1": lambda image, refs, profile: (hist_match(image, profile), {"model_calls": 0}),
        "b1_low": b1_low,
        "b2": b2,
        "grid": best_of_grid,
        "agent": agent,
        "fixed": fixed,
    }[name]


def summarize(rows: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Mean of every number column, with a 95% bootstrap interval over the images."""
    numbers = rows.drop(columns="id").astype(float)
    table = pd.DataFrame(
        {name: stats.bootstrap(numbers[name], seed) for name in numbers},
        index=["mean", "ci_low", "ci_high"],
    )
    return table.T.rename_axis("column")


def plan_spread(traces: Sequence[Mapping]) -> tuple[int, pd.DataFrame]:
    """(number of different plans, per tool setting how much it varies) over the valid traces."""
    plans = [trace["calls"] for trace in traces if trace.get("valid")]
    values: dict[str, list[float]] = {}
    for calls in plans:
        for call in calls:
            for name, value in call.items():
                if name != "tool":
                    values.setdefault(f"{call['tool']}.{name}", []).append(value)
    table = pd.DataFrame(
        [
            {
                "setting": setting,
                "images": len(seen),
                "distinct": len(set(seen)),
                "min": min(seen),
                "max": max(seen),
                "std": float(np.std(seen)),
            }
            for setting, seen in sorted(values.items())
        ],
        columns=["setting", "images", "distinct", "min", "max", "std"],
    )
    return len({json.dumps(calls, sort_keys=True) for calls in plans}), table.set_index("setting")


def run_experiment(
    config: Config,
    *,
    splits: Mapping,
    images: Path,
    out: Path,
    traces: Path,
    allow_test: bool = False,
    limit: int | None = None,
    cache_dir: Path = vlm.CACHE_DIR,
    build_profile: Callable = build_style_profile,
    measure: Callable = score,
) -> pd.DataFrame:
    """Run one system on a split and write metrics.csv, summary.csv, images and traces
    (to <name>-limit<N> when limited).

    The reference images are the expert's retouches of pool photos. A target's own retouch is read
    only after the system has answered, for scoring.
    """
    ids = split_ids(splits, config.split, allow_test)[: config.first][:limit]
    options = {}
    if config.start or config.steer:
        options = {"start": config.start, "steered": config.steer}
    if config.critic != "both":
        options["critic"] = config.critic
    if config.words:
        options["words"] = True
    uses_regions = bool(config.start) and config.start["tool"] == "region_match"
    system = system_for(config.system, cache_dir, **options)
    name = run_name(config, limit)
    folder, trace_folder = out / name, traces / name
    existing = folder / "metrics.csv"
    if existing.is_file():
        existing_rows = len(pd.read_csv(existing))
        if existing_rows > len(ids):
            raise ValueError(
                f"refusing to overwrite {existing} ({existing_rows} rows) with a shorter run "
                f"({len(ids)} rows); use --limit or --out"
            )
    for made in (folder / "outputs", trace_folder):
        made.mkdir(parents=True, exist_ok=True)

    rows = []
    for number, image_id in enumerate(ids, 1):
        ref_ids = splits["references"][image_id][: config.k]
        if image_id in ref_ids:
            raise ValueError(f"{image_id} is among its own references")
        image = load_image(images / "input", image_id)
        refs = [load_image(images / "expert_c", ref_id) for ref_id in ref_ids]
        calls_before, start = vlm.real_calls, time.perf_counter()
        profile = None if config.system == "b0" else build_profile(refs)
        if uses_regions:
            profile = with_regions(profile, refs)
        result, trace = system(image, refs, profile)
        seconds = time.perf_counter() - start

        scores = measure(load_image(images / "expert_c", image_id), result)
        row = {
            "id": image_id,
            **scores,
            "seconds": seconds,
            "model_calls": trace["model_calls"],  # answers the system needed
            "new_calls": vlm.real_calls - calls_before,  # of those, not from the cache
        }
        if "valid" in trace:
            row["valid"] = int(trace["valid"])
        rows.append(row)
        Image.fromarray(result).save(folder / "outputs" / f"{image_id}.png")
        record = {"id": image_id, "system": config.system, "references": ref_ids}
        record |= {"seconds": seconds, "metrics": scores, **trace}
        (trace_folder / f"{image_id}.json").write_text(json.dumps(record, indent=1), "utf-8")
        if number % 10 == 0:
            print(f"{config.name}: {number}/{len(ids)}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(folder / "metrics.csv", index=False, float_format="%.4f")
    summarize(table).to_csv(folder / "summary.csv", float_format="%.4f")
    return table

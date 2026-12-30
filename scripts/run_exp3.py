"""Experiment 3, step 1: the agent against a single pass on "reference look plus instruction".

    uv run python scripts/run_exp3.py --set unsplash --limit 2      # a trial
    uv run python scripts/run_exp3.py --set unsplash                # all 30 photos
    uv run python scripts/run_exp3.py --set own                     # data/own/, for the human study

Writes results/exp3_<set>/metrics.csv and summary.csv (exp3_<set>-limit<N> with --limit). Pictures
and traces stay in .cache/exp3/<set>/: a photo that is finished there is not run again, so an
interrupted run continues where it stopped. --redo runs finished photos again. Needs Ollama.
"""

import argparse
import time

import numpy as np
import pandas as pd
from stylist import read_photo

from eval import exp3
from tools.edit import EditRefused, magicbrush_edit
from tools.fullres import downscale
from tools.ground import ground
from tools.profile import build_style_profile

RUN = {"single_pass": exp3.single_pass, "agent": exp3.agent}


def warm_up() -> None:
    """Load (the first time: download) the models before the clock starts."""
    blank = np.full((64, 64, 3), 127, np.uint8)
    build_style_profile([blank])
    ground(blank, "sky")
    try:
        magicbrush_edit(blank, "make it brighter", 0)
    except EditRefused:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Run experiment 3 on one photo set.")
    parser.add_argument("--set", choices=exp3.SETS, required=True, dest="photo_set")
    parser.add_argument("--limit", type=int, help="only the first N photos")
    parser.add_argument("--k", type=int, default=5, help="reference photos used (default 5)")
    parser.add_argument("--redo", action="store_true", help="run finished photos again")
    args = parser.parse_args()
    if args.k < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--k and --limit must be at least 1")

    try:
        requests, ref_paths = exp3.load_requests(args.photo_set)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"{error}\nSee docs/data.md for the layout.") from error
    requests = requests[: args.limit]
    refs = [downscale(read_photo(path)) for path in ref_paths[: args.k]]
    print("loading the models (the first time they are downloaded, about 7 GB)", flush=True)
    warm_up()

    rows, spent = [], []
    for number, request in enumerate(requests, 1):
        folder = exp3.ROOT / ".cache" / "exp3" / args.photo_set / request["id"]
        started = time.perf_counter()
        record, reused = exp3.answer(
            folder,
            downscale(read_photo(request["path"])),
            refs,
            request["instruction"],
            systems=RUN,
            redo=args.redo,
        )
        rows += exp3.score(folder, request["id"], record)
        if reused:
            print(f"{number}/{len(requests)} {request['id']}: already done", flush=True)
            continue
        spent.append(time.perf_counter() - started)
        left = np.mean(spent) * (len(requests) - number) / 60
        print(
            f"{number}/{len(requests)} {request['id']}: {spent[-1]:.0f} s, "
            f"at most about {left:.0f} min left",
            flush=True,
        )

    table = pd.DataFrame(rows)
    out = exp3.ROOT / "results" / exp3.run_name(args.photo_set, args.limit)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "metrics.csv", index=False, float_format="%.5g")
    exp3.summarize(table).to_csv(out / "summary.csv", index=False, float_format="%.5g")
    columns = ["style_distance", "edit_size", "changed", "seconds", "model_calls"]
    print(table.groupby("system", sort=False)[columns].mean().round(3).to_string())
    routed = table[table.system == "agent"].routed.value_counts().to_dict()
    print(f"the router alone would have chosen: {routed} (the agent always did both)")
    print(f"tables in {out}\npictures in {exp3.ROOT / '.cache' / 'exp3' / args.photo_set}")


if __name__ == "__main__":
    main()

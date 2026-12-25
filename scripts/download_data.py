"""Download the datasets into data/. Safe to re-run: complete files are skipped.

    uv run python scripts/download_data.py fivek             # DNGs, expert C TIFFs, licences
    uv run python scripts/download_data.py fivek --verify    # only compare sizes with the server
    uv run python scripts/download_data.py magicbrush        # dev and test parquet
    uv run python scripts/download_data.py unsplash --zip unsplash-research-dataset-lite-latest.zip

Get the Unsplash Lite zip from https://unsplash.com/data/lite/latest first (read TERMS.md);
later runs of `unsplash` need no --zip. Read docs/data.md for the licences.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

from eval import download

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def fivek(args: argparse.Namespace) -> list[str]:
    ids = (ROOT / "splits" / "fivek_ids.txt").read_text("utf-8").splitlines()
    action = download.check if args.verify else download.fetch
    return download.run_all(action, download.fivek_files(ids), DATA / "fivek")


def magicbrush(args: argparse.Namespace) -> list[str]:
    download.download_magicbrush(DATA / "magicbrush")
    return []


def unsplash(args: argparse.Namespace) -> list[str]:
    folder = DATA / "unsplash"
    if args.zip:
        download.extract_unsplash(args.zip, folder)
    table = folder / "photos.tsv000"
    if not table.is_file():
        sys.exit(f"{table} is missing: pass --zip with the Unsplash Lite zip")
    photos = pd.read_csv(table, sep="\t", quoting=csv.QUOTE_NONE)
    split = json.loads((ROOT / "splits" / "unsplash.json").read_text("utf-8"))
    return download.run_all(download.fetch, download.unsplash_files(split, photos), folder)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the datasets into data/.")
    commands = parser.add_subparsers(required=True)
    fivek_parser = commands.add_parser("fivek")
    fivek_parser.add_argument("--verify", action="store_true", help="download nothing")
    fivek_parser.set_defaults(run=fivek)
    commands.add_parser("magicbrush").set_defaults(run=magicbrush)
    unsplash_parser = commands.add_parser("unsplash")
    unsplash_parser.add_argument("--zip", type=Path, help="the Lite dataset zip to unpack")
    unsplash_parser.set_defaults(run=unsplash)
    args = parser.parse_args()

    problems = args.run(args)
    for problem in problems:
        print(problem)
    if problems:
        sys.exit(f"{len(problems)} file(s) missing or bad")
    print("all files are complete")


if __name__ == "__main__":
    main()

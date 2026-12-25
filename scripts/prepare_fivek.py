"""Turn the downloaded FiveK files into aligned sRGB images under data/fivek/srgb/.

    uv run python scripts/prepare_fivek.py                # every downloaded id not yet converted
    uv run python scripts/prepare_fivek.py --limit 10
    uv run python scripts/prepare_fivek.py --ids a0099-kme_264 a0157-DSC_0011-1

Safe to re-run. Pairs that cannot be read or aligned are listed in srgb/skipped.json.
"""

import argparse
import struct
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import rawpy

from eval import fivek

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "fivek"
OUT = SOURCE / "srgb"
WORKERS = 4  # one 24 MP pair needs over 1 GB


def attempt(image_id: str) -> str | None:
    """Convert one pair; return why it could not be done, or None."""
    cv2.setNumThreads(1)  # the processes are the parallelism
    try:
        fivek.convert_pair(image_id, SOURCE, OUT)
    # struct.error and zlib.error: what tifffile raises on a damaged file
    except (OSError, ValueError, struct.error, zlib.error, rawpy.LibRawError, cv2.error) as error:
        return f"{type(error).__name__}: {error}"
    return None


def downloaded(image_id: str) -> bool:
    return all(
        (SOURCE / folder / f"{image_id}{suffix}").is_file()
        for folder, suffix in (("dng", ".dng"), ("expert_c", ".tif"))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render FiveK to aligned sRGB.")
    parser.add_argument("--ids", nargs="+", help="only these ids (default: all of them)")
    parser.add_argument("--limit", type=int, help="convert at most this many")
    args = parser.parse_args()

    ids = args.ids or (ROOT / "splits" / "fivek_ids.txt").read_text("utf-8").splitlines()
    present = [i for i in ids if downloaded(i)]
    todo = [i for i in present if not fivek.is_done(i, OUT)][: args.limit]
    print(f"{len(ids)} ids: {len(ids) - len(present)} not downloaded, converting {len(todo)}")

    failures = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for number, (image_id, reason) in enumerate(zip(todo, pool.map(attempt, todo)), 1):
            if reason:
                failures[image_id] = reason
                print(f"skipped {image_id}: {reason}", flush=True)
            if number % 25 == 0:
                print(f"{number}/{len(todo)}", flush=True)

    skipped = fivek.update_skipped(OUT / "skipped.json", tried=todo, failures=failures)
    done = sum(fivek.is_done(i, OUT) for i in ids)
    print(f"converted {len(todo) - len(failures)}, skipped {len(failures)} in this run")
    print(f"total: {done} ids ready, {len(skipped)} on the skip list")


if __name__ == "__main__":
    main()

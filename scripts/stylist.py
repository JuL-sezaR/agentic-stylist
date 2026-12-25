"""Run the whole system on one photo and save the run for the trace viewer (app/).

    uv run python scripts/stylist.py --photo p.jpg --ref r1.jpg r2.jpg
    uv run python scripts/stylist.py --photo p.jpg --instruction "make the plate blue"
    uv run python scripts/stylist.py --photo p.jpg --ref r1.jpg --instruction "..."   # both

Writes traces/runs/<name>/{input,result,ref*}.png and trace.json. Needs Ollama.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from agent.router import run_request

ROOT = Path(__file__).resolve().parents[1]


def read_photo(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))


def save_run(folder: Path, photo: np.ndarray, refs: list, result: np.ndarray, trace: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pictures = {"input": photo, "result": result}
    pictures |= {f"ref{number}": ref for number, ref in enumerate(refs, 1)}
    for name, picture in pictures.items():
        Image.fromarray(picture).save(folder / f"{name}.png")
    (folder / "trace.json").write_text(json.dumps(trace, indent=1), "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--ref", type=Path, nargs="+", default=[], help="reference photos")
    parser.add_argument("--instruction", help="what to change, in words")
    parser.add_argument("--name", help="folder under traces/runs, default the photo's name")
    args = parser.parse_args()

    photo, refs = read_photo(args.photo), [read_photo(path) for path in args.ref]
    result, trace = run_request(photo, refs=refs, instruction=args.instruction)
    folder = ROOT / "traces" / "runs" / (args.name or args.photo.stem)
    save_run(folder, photo, refs, result, trace)
    print(f"mode {trace['mode']}; saved to {folder}")
    for part in ("style", "edit"):
        if part in trace:
            print(f"{part}: {trace[part]['stop_reason']}; {trace[part]['note']}")


if __name__ == "__main__":
    main()

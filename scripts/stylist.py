"""Run the whole system on one photo and save the run for the trace viewer (app/).

    uv run python scripts/stylist.py --photo p.jpg --ref r1.jpg r2.jpg
    uv run python scripts/stylist.py --photo p.jpg --instruction "make the plate blue"
    uv run python scripts/stylist.py --photo p.jpg --ref r1.jpg --instruction "..."   # both

Writes traces/runs/<name>/{input,result,ref*}.png and trace.json. Needs Ollama.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

from agent.router import run_request

ROOT = Path(__file__).resolve().parents[1]


def read_photo(path: Path) -> np.ndarray:
    """Load `path` as uint8 sRGB, honoring EXIF orientation, 16-bit greyscale and ICC profiles."""
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        if image.mode in ("I;16", "I;16B", "I;16L", "I"):
            arr = np.asarray(image, dtype=np.float32)
            scaled = np.rint(np.clip(arr / 65535.0 * 255.0, 0.0, 255.0)).astype(np.uint8)
            return np.repeat(scaled[..., None], 3, axis=2)
        icc = image.info.get("icc_profile")
        rgb = image.convert("RGB")
        if icc:
            try:
                rgb = ImageCms.profileToProfile(
                    rgb,
                    ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                    ImageCms.createProfile("sRGB"),
                    outputMode="RGB",
                )
            except (ImageCms.PyCMSError, OSError):
                pass
        return np.array(rgb)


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
            if part == "edit":
                returned = trace[part].get("returned_round", 0)
                rounds = trace[part].get("rounds", [])
                chosen = next((r for r in rounds if r.get("round") == returned), None)
                if chosen is None and rounds:
                    chosen = next(
                        (r for r in reversed(rounds) if (r.get("judge") or {}).get("valid")),
                        None,
                    )
                defects = ((chosen or {}).get("judge") or {}).get("defects") or []
                if defects:
                    print(f"edit defects: {', '.join(defects)}")


if __name__ == "__main__":
    main()

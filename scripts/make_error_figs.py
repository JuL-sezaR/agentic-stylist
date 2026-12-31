"""Render the 8 qualitative error-analysis cases as side-by-side comparison strips for the report.

    uv run python scripts/make_error_figs.py
    uv run python scripts/make_error_figs.py --outputs data/error_figs/outputs

Reads FiveK 512 px sRGB pairs from data/fivek/srgb/ and agent outputs from
results/agent_start_steer/outputs/ (or --outputs). Writes PNGs under data/error_figs/
(git-ignored: FiveK pixels must never be committed to git, see docs/data.md).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "fivek" / "srgb"
DEFAULT_OUTPUTS = ROOT / "results" / "agent_start_steer" / "outputs"
DEFAULT_DEST = ROOT / "data" / "error_figs"

EXTRA_CASES = [
    ("a3570-IMG_6624", "Loop helped most"),
    ("a4715-Duggan_090503_8760", "Loop hurt most (critic misjudgement)"),
    ("a2324-IMG_1266", "Best dev result"),
]

SELECTED_4_IDS = (
    "a4478-_DSC9389",
    "a1509-dvf_034",
    "a4715-Duggan_090503_8760",
    "a3570-IMG_6624",
)


def _load(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


def _crop_thumb(img: np.ndarray, size: tuple[int, int] = (256, 192)) -> np.ndarray:
    pil = Image.fromarray(img)
    pil.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (245, 245, 245))
    offset = ((size[0] - pil.width) // 2, (size[1] - pil.height) // 2)
    canvas.paste(pil, offset)
    return np.array(canvas)


def load_case_list() -> list[tuple[str, str]]:
    """Return the 8 (image_id, tag) pairs: 5 worst dev cases + 3 illustrative cases."""
    worst = pd.read_csv(ROOT / "results" / "error_cases.csv")
    cases: list[tuple[str, str]] = []
    for row in worst.itertuples():
        label = (
            row.team_label
            if isinstance(row.team_label, str) and row.team_label.strip()
            else row.proposed
        )
        cases.append((row.id, f"Worst 10%: {label}"))
    cases.extend(EXTRA_CASES)
    return cases


def render_case(
    image_id: str,
    tag: str,
    *,
    splits: dict,
    metrics: pd.DataFrame,
    outputs_dir: Path,
    dest: Path,
) -> Path:
    """Save one 5-panel strip: Input | Agent | Expert C | Ref 1 | Ref 2."""
    inp = _load(IMAGES / "input" / f"{image_id}.png")
    agent_img = _load(outputs_dir / f"{image_id}.png")
    expert = _load(IMAGES / "expert_c" / f"{image_id}.png")
    ref_ids = splits["references"][image_id][:2]
    refs = [_load(IMAGES / "expert_c" / f"{rid}.png") for rid in ref_ids]

    row = metrics.loc[image_id]
    panels = [
        (inp, "Input"),
        (agent_img, f"Agent (dE00 {row.delta_e00:.2f})"),
        (expert, "Expert C (target)"),
        (refs[0], f"Ref 1 ({ref_ids[0].split('-')[0]})"),
        (refs[1], f"Ref 2 ({ref_ids[1].split('-')[0]})"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 3.1), layout="constrained")
    short_id = image_id.split("-")[0]
    fig.suptitle(f"{short_id} — {tag}", fontsize=11, fontweight="bold")
    for axis, (img, title) in zip(axes, panels, strict=True):
        axis.imshow(_crop_thumb(img))
        axis.set_title(title, fontsize=9)
        axis.axis("off")

    dest.mkdir(parents=True, exist_ok=True)
    out_path = dest / f"{short_id}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def render_contact_sheet(
    cases: list[tuple[str, str]],
    *,
    metrics: pd.DataFrame,
    outputs_dir: Path,
    dest: Path,
    filename: str = "all_8_cases.png",
    fig_height: float | None = None,
) -> Path:
    """Save a multi-row overview figure (Input | Agent | Expert C) for the report PDF."""
    height = fig_height if fig_height is not None else max(4.2, 2.05 * len(cases))
    fig, axes = plt.subplots(len(cases), 3, figsize=(9.5, height), layout="constrained")
    if len(cases) == 1:
        axes = np.asarray([axes])
    col_titles = ["Input", "Agent (agent_start_steer)", "Expert C (target)"]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10, fontweight="bold")

    for r, (image_id, tag) in enumerate(cases):
        short_id = image_id.split("-")[0]
        de00 = metrics.loc[image_id, "delta_e00"]
        imgs = [
            _load(IMAGES / "input" / f"{image_id}.png"),
            _load(outputs_dir / f"{image_id}.png"),
            _load(IMAGES / "expert_c" / f"{image_id}.png"),
        ]
        for c, img in enumerate(imgs):
            axes[r, c].imshow(_crop_thumb(img))
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            for spine in axes[r, c].spines.values():
                spine.set_visible(False)
        axes[r, 0].set_ylabel(f"{short_id}\ndE00={de00:.2f}\n{tag}", fontsize=8, rotation=0,
                              labelpad=85, va="center", ha="right")

    dest.mkdir(parents=True, exist_ok=True)
    out_path = dest / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--outputs",
        type=Path,
        default=DEFAULT_OUTPUTS,
        help="folder containing <id>.png outputs of agent_start_steer",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_DEST, help="output folder (git-ignored)")
    args = parser.parse_args()

    outputs_dir = args.outputs
    if not outputs_dir.is_dir() and (DEFAULT_DEST / "outputs").is_dir():
        outputs_dir = DEFAULT_DEST / "outputs"

    splits = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    metrics = pd.read_csv(ROOT / "results" / "agent_start_steer" / "metrics.csv").set_index("id")
    cases = load_case_list()

    missing = [
        p
        for cid, _ in cases
        for p in (
            IMAGES / "input" / f"{cid}.png",
            IMAGES / "expert_c" / f"{cid}.png",
            outputs_dir / f"{cid}.png",
        )
        if not p.is_file()
    ]
    if missing:
        raise SystemExit(f"{len(missing)} image(s) missing, first: {missing[0]}")

    for image_id, tag in cases:
        saved = render_case(
            image_id, tag, splits=splits, metrics=metrics, outputs_dir=outputs_dir, dest=args.out
        )
        print(f"wrote {saved}")
    sheet = render_contact_sheet(cases, metrics=metrics, outputs_dir=outputs_dir, dest=args.out)
    print(f"wrote {sheet}")
    case_map = dict(cases)
    missing_selected = [cid for cid in SELECTED_4_IDS if cid not in case_map]
    if missing_selected:
        raise ValueError(f"SELECTED_4_IDS missing from case list: {missing_selected}")
    selected = [(cid, case_map[cid]) for cid in SELECTED_4_IDS]
    compact = render_contact_sheet(
        selected,
        metrics=metrics,
        outputs_dir=outputs_dir,
        dest=args.out,
        filename="selected_4_cases.png",
        fig_height=8.2,
    )
    print(f"wrote {compact}")


if __name__ == "__main__":
    main()

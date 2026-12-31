"""Figures of the final report (docs/report/main.tex).

    uv run python scripts/make_report_figs.py

Writes docs/report/figures/report_results.pdf from the committed CSVs. If the FiveK images and the agent's dev
outputs are on this computer, it also writes loop_hurts.png and copies the error cases made by
make_error_figs.py into the same folder; those two stay out of git
because dataset pixels are never committed (docs/data.md).
"""

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGS = ROOT / "results", ROOT / "docs" / "report" / "figures"
ERROR_CASES = ROOT / "data" / "error_figs" / "selected_4_cases.png"
FIVEK = ROOT / "data" / "fivek" / "srgb"
EXAMPLE = "a4715-Duggan_090503_8760"  # the dev photo the loop hurt most (docs/error-analysis.md)
WIDTH = 5.5  # inches, the ICLR text width
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SYSTEMS = [  # name in the CSV, label, colour, marker, line style
    ("b1", "Histogram match (B1)", MUTED, "s", "--"),
    ("b2", "One VLM call (B2)", AQUA, "D", "-"),
    ("b0", "No edit (B0)", INK, None, ":"),
    ("agent_start_steer", "Full agent", BLUE, "o", "-"),
    ("start_only", "First step only", ORANGE, "^", "-"),
]
plt.rcParams |= {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.labelcolor": INK,
    "pdf.fonttype": 42,
}


def references_panel(axis) -> None:
    sweep = pd.read_csv(RESULTS / "exp1_k_sweep_test.csv").query("metric == 'delta_e00'")
    for name, label, colour, marker, style in SYSTEMS:
        rows = sweep[sweep.system == name].sort_values("k")
        spread = [rows["mean"] - rows.ci_low, rows.ci_high - rows["mean"]]
        axis.errorbar(rows.k, rows["mean"], yerr=None if name == "b0" else spread, label=label,
                      color=colour, marker=marker, ls=style, ms=3.2, lw=1.2, elinewidth=0.6)
    axis.set(xticks=[1, 3, 5, 10], xlabel="reference photos $K$", ylim=(7.5, 22),
             ylabel=r"colour error $\Delta E_{00}$ ($\downarrow$)")
    axis.set_title("(a) Error against $K$", loc="left")
    axis.grid(axis="y", color=GRID, lw=0.5)


def loop_panel(axis) -> None:
    agent, start = (
        pd.read_csv(RESULTS / f"{name}-test" / "metrics.csv").set_index("id").delta_e00
        for name in ("agent_start_steer", "start_only")
    )
    change = np.sort((agent - start.reindex(agent.index)).to_numpy())
    better, worse = int((change < 0).sum()), int((change > 0).sum())
    axis.bar(range(len(change)), change, width=1.0, color=np.where(change > 0, ORANGE, BLUE))
    axis.axhline(0, color=MUTED, lw=0.6)
    axis.text(1, 0.25, f"{better} better", color=INK, va="bottom")
    axis.text(len(change) / 2 - 7, -0.3, f"{len(change) - better - worse} unchanged", color=INK,
              va="top", ha="center")
    axis.text(len(change) - 30, 1.55, f"{worse} worse", color=INK, va="bottom", ha="center")
    axis.set(xlabel="100 test photos, sorted", xticks=[],
             ylabel=r"loop's change in $\Delta E_{00}$")
    axis.set_title("(b) What the loop adds, $K{=}5$", loc="left")
    axis.grid(axis="y", color=GRID, lw=0.5)
    axis.set_axisbelow(True)


def critic_panel(axis) -> None:
    view = pd.read_csv(RESULTS / "critic" / "score_view.csv")
    means = view.groupby("result")[["score", "delta_e00"]].mean()
    for name, label, colour, offset, side in [
        ("histogram match", "histogram\nmatch", MUTED, (-5, 0), "right"),
        ("no edit", "no edit", INK, (6, 0), "left"),
        ("expert", "the expert's\nown retouch", BLUE, (6, 2), "left"),
    ]:
        x, y = means.loc[name, "score"], means.loc[name, "delta_e00"]
        axis.plot(x, y, "o", color=colour, ms=5)
        axis.annotate(label, (x, y), offset, textcoords="offset points", ha=side, va="center")
    axis.set(xlim=(-0.82, -0.47), ylim=(-1.5, 19), xlabel=r"critic score $S$ (higher = preferred)",
             ylabel=r"true error $\Delta E_{00}$ ($\downarrow$)")
    axis.set_title("(c) What the critic prefers", loc="left")
    axis.grid(color=GRID, lw=0.5)
    axis.set_axisbelow(True)


def example_row() -> None:
    splits = json.loads((ROOT / "splits" / "fivek.json").read_text("utf-8"))
    refs = splits["references"][EXAMPLE][:3]
    paths = {
        "Input": FIVEK / "input" / f"{EXAMPLE}.png",
        "First step": RESULTS / "start_only" / "outputs" / f"{EXAMPLE}.png",
        "After the loop": RESULTS / "agent_start_steer" / "outputs" / f"{EXAMPLE}.png",
        "Expert C (target)": FIVEK / "expert_c" / f"{EXAMPLE}.png",
    }
    ref_paths = [FIVEK / "expert_c" / f"{name}.png" for name in refs]
    if missing := [path for path in [*paths.values(), *ref_paths] if not path.is_file()]:
        print(f"no example figure, not on this computer: {missing[0].relative_to(ROOT)}")
        return
    error = {
        label: pd.read_csv(RESULTS / run / "metrics.csv").set_index("id").delta_e00[EXAMPLE]
        for label, run in [("Input", "b0"), ("First step", "start_only"),
                           ("After the loop", "agent_start_steer")]
    }
    trace = json.loads((ROOT / "traces" / "agent_start_steer" / f"{EXAMPLE}.json").read_text("utf-8"))
    gap = {
        "First step": trace["start"]["style_distance"],
        "After the loop": trace["rounds"][trace["returned_round"] - 1]["report"]["style_distance"],
    }
    fig = plt.figure(figsize=(WIDTH, 1.2), layout="constrained")
    grid = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 0.34])
    for column, (label, path) in enumerate(paths.items()):
        axis = fig.add_subplot(grid[:, column])
        axis.imshow(Image.open(path))
        axis.set_title(label, fontsize=7.5)
        note = rf"$\Delta E_{{00}}$ {error[label]:.2f}" if label in error else r"$\Delta E_{00}$ 0"
        note += f", gap {gap[label]:.2f}" if label in gap else ""
        axis.set_xlabel(note, fontsize=7.5, labelpad=2)
        axis.set(xticks=[], yticks=[])
        axis.spines[:].set_visible(False)
    for row, path in enumerate(ref_paths):
        axis = fig.add_subplot(grid[row, 4])
        axis.imshow(Image.open(path))
        axis.axis("off")
        if row == 0:
            axis.set_title("Refs", fontsize=7.5)
    fig.savefig(FIGS / "loop_hurts.png", dpi=300)
    print(f"wrote {FIGS / 'loop_hurts.png'}")


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.05), layout="constrained")
    for panel, axis in zip((references_panel, loop_panel, critic_panel), axes, strict=True):
        panel(axis)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=5, frameon=False,
               columnspacing=1.0, handlelength=1.8, handletextpad=0.4)
    fig.savefig(FIGS / "report_results.pdf", metadata={"CreationDate": None})
    print(f"wrote {FIGS / 'report_results.pdf'}")
    example_row()
    if ERROR_CASES.is_file():
        shutil.copy(ERROR_CASES, FIGS)


if __name__ == "__main__":
    main()

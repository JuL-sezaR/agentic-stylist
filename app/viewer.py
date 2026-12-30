"""Gradio trace viewer: inputs, before/after with histograms, one card per round. Reads saved
traces only, so it needs no VLM.

    uv run python app/viewer.py            # then open http://127.0.0.1:7860
"""

import argparse
import functools
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure

from eval.runs import cards, list_runs, load_run

ROOT = Path(__file__).resolve().parents[1]


def histograms(before, after) -> Figure:
    figure = Figure(figsize=(9, 2.6), layout="constrained")
    axes = figure.subplots(1, 3, sharey=True)
    for channel, (axis, colour) in enumerate(zip(axes, ("red", "green", "blue"), strict=True)):
        for image, style, label in ((before, "--", "before"), (after, "-", "after")):
            values = image[..., channel].ravel()
            axis.hist(values, bins=64, range=(0, 256), histtype="step", color=colour,
                      linestyle=style, density=True, label=label)
        axis.set_title(colour)
    axes[0].legend()
    return figure


def show(runs: dict[str, Path], label: str):
    run = load_run(runs[label], ROOT)
    inputs = [(run["input"], "photo")]
    inputs += [(ref, f"reference {number}") for number, ref in enumerate(run["refs"], 1)]
    before_after = (run["input"], run["result"])
    return inputs, before_after, histograms(*before_after), cards(run["trace"])


def build() -> gr.Blocks:
    runs = list_runs(ROOT)  # reads every trace, so only once: restart the viewer to see new runs
    labels = list(runs)
    if not labels:
        raise SystemExit("no saved runs under traces/: run scripts/stylist.py or an experiment")
    with gr.Blocks(title="agentic-stylist traces") as demo:
        choice = gr.Dropdown(labels, value=labels[0], label="run")
        inputs = gr.Gallery(label="inputs", columns=6, height=220)
        slider = gr.ImageSlider(label="before / after", type="numpy")
        plot = gr.Plot(label="histograms")
        rounds = gr.Markdown()
        outputs = [inputs, slider, plot, rounds]
        show_run = functools.partial(show, runs)
        choice.change(show_run, choice, outputs)
        demo.load(show_run, choice, outputs)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Look at saved runs.")
    parser.add_argument("--port", type=int, default=7860)
    port = parser.parse_args().port
    # explicit, because environment variables can change Gradio's defaults
    build().launch(server_name="127.0.0.1", share=False, server_port=port)


if __name__ == "__main__":
    main()

"""The strong cheap control, no VLM: a fixed set of tool calls, picked by the numeric critic."""

from collections.abc import Callable, Sequence

import numpy as np

from eval import critic, metrics
from tools.profile import StyleProfile
from tools.registry import apply_call

KNOBS = ("exposure", "contrast", "temperature", "tint", "saturation", "shadows", "highlights")
ALPHAS = (0.25, 0.5, 0.75, 1.0)
SLIDERS = (
    ("exposure", 0.5), ("exposure", -0.5), ("exposure", 1.0), ("exposure", -1.0),
    ("contrast", 0.3), ("contrast", -0.3), ("temperature", 0.3), ("temperature", -0.3),
    ("saturation", 0.3), ("saturation", -0.3), ("shadows", 0.5), ("highlights", -0.5),
)
GRID = (
    None,  # no edit
    *(
        {"tool": tool, "alpha": alpha}
        for tool in ("hist_match", "moment_match", "ot_transfer")
        for alpha in ALPHAS
    ),
    *(
        {"tool": "param_edit", "alpha": 1.0, **dict.fromkeys(KNOBS, 0.0), knob: value}
        for knob, value in SLIDERS
    ),
)


def best_of_grid(
    image: np.ndarray,
    refs: Sequence[np.ndarray],
    profile: StyleProfile,
    *,
    perceptual: Callable = metrics.lpips,
) -> tuple[np.ndarray, dict]:
    """(best eligible result, trace); the input itself is the first candidate."""
    look = critic.reference_look(refs)
    best, best_call = image.copy(), None
    best_report = critic.report(image, image, look, perceptual=perceptual)
    for call in GRID[1:]:
        result = apply_call(image, call, profile)
        report = critic.report(image, result, look, perceptual=perceptual)
        if report["eligible"] and report["score"] > best_report["score"]:
            best, best_call, best_report = result, call, report
    return best, {"model_calls": 0, "call": best_call, "report": best_report}

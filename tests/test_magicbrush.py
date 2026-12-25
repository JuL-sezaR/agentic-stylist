import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from eval import magicbrush
from eval.magicbrush import mask_from_rgba


def test_the_transparent_part_is_the_mask():
    rgba = np.full((4, 4, 4), 255, np.uint8)
    rgba[:2, :2, 3] = 0

    mask = mask_from_rgba(Image.fromarray(rgba), (8, 8))

    assert mask.dtype == bool and mask[:4, :4].all() and mask.sum() == 16


def test_the_test_turns_need_the_flag():
    with pytest.raises(ValueError, match="--allow-test"):
        magicbrush.turns("test")


def test_run_magicbrush_output_tag_protects_full_results_on_limit():
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_magicbrush.py"
    spec = importlib.util.spec_from_file_location("run_magicbrush", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.output_tag("dev", None) == ""
    assert module.output_tag("dev", 5) == "_limit5"
    assert module.output_tag("test", None) == "_test"
    assert module.output_tag("test", 5) == "_test_limit5"

import numpy as np
import pytest
from pydantic import ValidationError

from tools import segment
from tools.profile import build_style_profile
from tools.region import with_regions
from tools.registry import TOOLS, apply_call

PHOTO = np.random.default_rng(0).integers(0, 256, (32, 32, 3), np.uint8)
LOOK = build_style_profile([PHOTO[::-1] // 2], embed=lambda images: np.ones((len(images), 3)))
NEUTRAL = dict.fromkeys(
    ("exposure", "contrast", "temperature", "tint", "saturation", "shadows", "highlights"), 0.2
)


def test_every_tool_has_its_name_in_its_schema_and_can_be_called(monkeypatch):
    names = {"hist_match", "moment_match", "ot_transfer", "tone_match", "region_match", "param_edit"}
    assert set(TOOLS) == names
    monkeypatch.setattr(segment, "segment", lambda image: np.zeros(image.shape[:2], np.uint8))
    look = with_regions(LOOK, [PHOTO[::-1] // 2])
    for name, (schema, _) in TOOLS.items():
        assert schema.model_fields["tool"].annotation.__args__ == (name,)
        settings = NEUTRAL if name == "param_edit" else {}

        result = apply_call(PHOTO, {"tool": name, "alpha": 0.5, **settings}, look)

        assert result.shape == PHOTO.shape and not np.array_equal(result, PHOTO)


def test_a_bad_call_is_refused():
    with pytest.raises(ValidationError):
        apply_call(PHOTO, {"tool": "hist_match", "alpha": 2}, LOOK)
    with pytest.raises(KeyError):
        apply_call(PHOTO, {"tool": "sharpen", "alpha": 1}, LOOK)

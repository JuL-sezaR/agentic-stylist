"""Every tool the planner can call: its name, schema and function."""

from collections.abc import Mapping

import numpy as np

from tools.color import hist_match, moment_match, ot_transfer, param_edit, tone_match
from tools.profile import StyleProfile
from tools.region import region_match
from tools.schemas import (
    HistMatch,
    MomentMatch,
    OtTransfer,
    ParamEdit,
    RegionMatch,
    ToneMatch,
)

TOOLS = {  # name -> (schema, function)
    "hist_match": (HistMatch, hist_match),
    "moment_match": (MomentMatch, moment_match),
    "ot_transfer": (OtTransfer, ot_transfer),
    "tone_match": (ToneMatch, tone_match),
    "region_match": (RegionMatch, region_match),
    "param_edit": (ParamEdit, param_edit),
}


def apply_call(image: np.ndarray, call: Mapping, profile: StyleProfile) -> np.ndarray:
    """Run one validated tool call; every tool but param_edit also takes the reference profile."""
    schema, function = TOOLS[call["tool"]]
    settings = schema.model_validate(dict(call)).model_dump(exclude={"tool"})
    if schema is ParamEdit:
        return function(image, **settings)
    return function(image, profile, **settings)

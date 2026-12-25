"""The colour tools as the planner sees them: name, one description, parameters and ranges.

The tools validate their own arguments against these models.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Call(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoChange(_Call):
    """Leave the photo as it is."""

    tool: Literal["no_change"]


class HistMatch(_Call):
    """Match the Lab histograms of the photo to the references: copies their tone and colours."""

    tool: Literal["hist_match"]
    alpha: float = Field(ge=0, le=1, description="strength: 0 none, 1 full match")


class MomentMatch(_Call):
    """Match only the mean and spread of each Lab channel to the references: gentler."""

    tool: Literal["moment_match"]
    alpha: float = Field(ge=0, le=1, description="strength: 0 none, 1 full match")


class ToneMatch(_Call):
    """Match only the lightness percentiles to the references': tone moves, colours stay."""

    tool: Literal["tone_match"]
    alpha: float = Field(ge=0, le=1, description="strength: 0 none, 1 full match")


class OtTransfer(_Call):
    """Sliced optimal transport of the photo's colours to the references': matches them jointly."""

    tool: Literal["ot_transfer"]
    alpha: float = Field(ge=0, le=1, description="strength: 0 none, 1 full match")


class RegionMatch(_Call):
    """Match each region (sky, skin, foliage, water, buildings, other) to the same region in the
    references."""

    tool: Literal["region_match"]
    alpha: float = Field(ge=0, le=1, description="strength: 0 none, 1 full match")


class ParamEdit(_Call):
    """Global adjustment with photo-editor sliders; 0 leaves a slider neutral."""

    tool: Literal["param_edit"]
    exposure: float = Field(ge=-2, le=2, description="stops of light, +1 doubles it")
    contrast: float = Field(ge=-1, le=1, description="+ more contrast, - flatter")
    temperature: float = Field(ge=-1, le=1, description="+ warmer (yellow), - cooler (blue)")
    tint: float = Field(ge=-1, le=1, description="+ magenta, - green")
    saturation: float = Field(ge=-1, le=1, description="+ more colour, -1 black and white")
    shadows: float = Field(ge=-1, le=1, description="+ lifts dark areas, - deepens them")
    highlights: float = Field(ge=-1, le=1, description="+ brightens light areas, - recovers them")
    alpha: float = Field(ge=0, le=1, description="strength of the whole adjustment")

from typing import Annotated, Literal

from pydantic import Field

from atomforge_core.model.spec import ModelSpec, Setting, Variant
from atomforge_core.model.weights import LocalWeights

from atomforge_mace.definitions import model_kind

# The foundation models mace_mp() downloads by name in mace-torch 0.3.16
# (mace.calculators.foundations_models.mace_mp_urls).
MACEModel = Literal[
    "small",
    "medium",
    "large",
    "small-0b",
    "medium-0b",
    "small-0b2",
    "medium-0b2",
    "large-0b2",
    "medium-0b3",
    "medium-mpa-0",
    "small-omat-0",
    "medium-omat-0",
    "mace-matpes-pbe-0",
    "mace-matpes-r2scan-0",
    "mh-0",
    "mh-1",
]


class MACE(ModelSpec):
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["mace"] = model_kind
    model: Annotated[MACEModel, Variant] = Field(
        default="medium", description="MACE foundation model, by mace_mp name."
    )
    dispersion: Annotated[bool, Setting] = Field(
        default=False, description="Add the D3(BJ) dispersion correction."
    )
    weights: LocalWeights | None = Field(
        default=None,
        description=(
            "A local MACE model file (a whole model, as written by MACE's "
            "fine-tuning), used instead of the foundation model. `model` then "
            "records the model it was fine-tuned from."
        ),
    )

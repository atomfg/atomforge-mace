from typing import Annotated, Literal

from pydantic import Field, model_validator

from atomforge_core.model.spec import ModelSpec, Setting, Variant
from atomforge_core.model.weights import LocalWeights

from atomforge_mace.definitions import MULTIHEAD_HEADS, model_kind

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

# Every head of every multihead model; MULTIHEAD_HEADS says which model has
# which.
MACEHead = Literal[
    "rgd1_b3lyp",
    "matpes_r2scan",
    "mp_pbe_refit_add",
    "omol",
    "spice_wB97M",
    "oc20_usemppbe",
    "omat_pbe",
]


def _listed(heads) -> str:
    return ", ".join(sorted(heads))


class MACE(ModelSpec):
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["mace"] = model_kind
    model: Annotated[MACEModel, Variant] = Field(
        default="medium", description="MACE foundation model, by mace_mp name."
    )
    head: Annotated[MACEHead | None, Variant] = Field(
        default=None,
        description=(
            "The head of a multihead model (mh-0, mh-1), which sets the level "
            "of theory. Required for these models; other models take none."
        ),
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

    @model_validator(mode="after")
    def check_head(self):
        heads = MULTIHEAD_HEADS.get(self.model)
        if heads is None:
            if self.head is not None:
                raise ValueError(
                    f"{self.model} has a single head and takes no head; "
                    f"got head={self.head!r}"
                )
        elif self.head is None:
            raise ValueError(
                f"{self.model} is a multihead model and needs a head, "
                f"one of: {_listed(heads)}"
            )
        elif self.head not in heads:
            raise ValueError(
                f"{self.head} is not a head of {self.model}; its heads are: "
                f"{_listed(heads)}"
            )
        return self

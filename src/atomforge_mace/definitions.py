from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "mace"

MACESupportedProperties = frozenset({Property.ENERGY, Property.FORCES})

MACEResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32", "f64"], "cuda": ["f32", "f64"]},
)

MACEMetadata = ModelMetadata(
    id=model_kind,
    name="MACE",
    method_family="mlip",
    references=(
        Reference(
            label="GitHub Repository",
            url="https://github.com/ACEsuit/mace",
            kind="repo",
        ),
        Reference(
            label="Paper",
            url="https://openreview.net/forum?id=YPpSngE-ZU",
            kind="paper",
        ),
    ),
)


_MP = "https://github.com/ACEsuit/mace-mp/releases/download"
_FOUNDATIONS = "https://github.com/ACEsuit/mace-foundations/releases/download"

# By model name: checkpoint URL (as in mace-torch 0.3.16), training data and
# level of theory.
_VARIANTS = {
    "small": (
        f"{_MP}/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model",
        ("MPtrj",),
        "PBE/PBE+U",
    ),
    "medium": (
        f"{_MP}/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model",
        ("MPtrj",),
        "PBE/PBE+U",
    ),
    "large": (f"{_MP}/mace_mp_0/MACE_MPtrj_2022.9.model", ("MPtrj",), "PBE/PBE+U"),
    "small-0b": (f"{_MP}/mace_mp_0b/mace_agnesi_small.model", ("MPtrj",), "PBE/PBE+U"),
    "medium-0b": (
        f"{_MP}/mace_mp_0b/mace_agnesi_medium.model",
        ("MPtrj",),
        "PBE/PBE+U",
    ),
    "small-0b2": (
        f"{_MP}/mace_mp_0b2/mace-small-density-agnesi-stress.model",
        ("MPtrj",),
        "PBE/PBE+U",
    ),
    "medium-0b2": (
        f"{_MP}/mace_mp_0b2/mace-medium-density-agnesi-stress.model",
        ("MPtrj",),
        "PBE/PBE+U",
    ),
    "large-0b2": (
        f"{_MP}/mace_mp_0b2/mace-large-density-agnesi-stress.model",
        ("MPtrj",),
        "PBE/PBE+U",
    ),
    "medium-0b3": (
        f"{_MP}/mace_mp_0b3/mace-mp-0b3-medium.model",
        ("MPtrj",),
        "PBE/PBE+U",
    ),
    "medium-mpa-0": (
        f"{_MP}/mace_mpa_0/mace-mpa-0-medium.model",
        ("MPtrj", "sAlex"),
        "PBE/PBE+U",
    ),
    "small-omat-0": (
        f"{_MP}/mace_omat_0/mace-omat-0-small.model",
        ("OMat24",),
        "PBE/PBE+U",
    ),
    "medium-omat-0": (
        f"{_MP}/mace_omat_0/mace-omat-0-medium.model",
        ("OMat24",),
        "PBE/PBE+U",
    ),
    "mace-matpes-pbe-0": (
        f"{_FOUNDATIONS}/mace_matpes_0/MACE-matpes-pbe-omat-ft.model",
        ("OMat24", "MatPES-PBE"),
        "PBE",
    ),
    "mace-matpes-r2scan-0": (
        f"{_FOUNDATIONS}/mace_matpes_0/MACE-matpes-r2scan-omat-ft.model",
        ("OMat24", "MatPES-r2SCAN"),
        "r2SCAN",
    ),
    "mh-0": (f"{_FOUNDATIONS}/mace_mh_1/mace-mh-0.model", (), None),
    "mh-1": (f"{_FOUNDATIONS}/mace_mh_1/mace-mh-1.model", (), None),
}


def checkpoint_url(model: str) -> str:
    return _VARIANTS[model][0]


def mace_variant_info(spec) -> VariantInfo:
    url, training_data, level_of_theory = _VARIANTS[spec.model]
    description = (
        "Multi-head model, evaluated with its default head."
        if spec.model.startswith("mh-")
        else None
    )
    return VariantInfo(
        description=description,
        training_data=training_data,
        level_of_theory=level_of_theory,
        checkpoint=url,
    )

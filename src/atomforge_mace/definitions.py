from atomforge_core.elements import symbol
from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "mace"

# MACECalculator implements all four for every model type the plugin loads
# (mace.calculators.mace, implemented_properties): stress by differentiating
# the energy with respect to strain, and the per-atom energies as the model's
# node energies, which sum to the energy. With dispersion, mace_mp sums it
# with torch-dftd's D3 calculator in an ase SumCalculator, and torch-dftd
# has no per-atom energies (TorchDFTD3Calculator.implemented_properties).
_PROPERTIES = frozenset({Property.ENERGY, Property.FORCES, Property.STRESS})


def mace_supported_properties(spec) -> frozenset[Property]:
    """Depends on a setting, dispersion, against the rule that a per-spec
    declaration depends on variant fields only: dispersion takes the
    per-atom energies away (see the engineering log, MACE review)."""
    if spec.dispersion:
        return _PROPERTIES
    return _PROPERTIES | {Property.ENERGIES}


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


# Every checkpoint covers the same 89 elements, H to Bi and Ac to Pu (their
# atomic number tables, recorded in tests/mace_values.json).
_ELEMENTS = frozenset(symbol(z) for z in (*range(1, 84), *range(89, 95)))


def checkpoint_url(model: str) -> str:
    return _VARIANTS[model][0]


def checkpoint_source(spec) -> str:
    """What the executor passes to mace_mp: the pinned URL, not the name, so
    that a newer mace-torch (the latest profile) cannot map the name to
    another file than the one variant_info records; or the local file."""
    if spec.weights is not None:
        return str(spec.weights.path)
    return checkpoint_url(spec.model)


# The heads of the multihead models, as their checkpoints list them
# (`model.heads`; tests/mace_heads.py records them). mh-1 has no rgd1_b3lyp,
# although its model card lists it.
MULTIHEAD_HEADS = {
    "mh-0": frozenset(
        {
            "rgd1_b3lyp",
            "matpes_r2scan",
            "mp_pbe_refit_add",
            "omol",
            "spice_wB97M",
            "oc20_usemppbe",
            "omat_pbe",
        }
    ),
    "mh-1": frozenset(
        {
            "matpes_r2scan",
            "mp_pbe_refit_add",
            "spice_wB97M",
            "oc20_usemppbe",
            "omol",
            "omat_pbe",
        }
    ),
}

# By head: the data set it was fit to and its level of theory, from the
# MACE-MH-1 paper (arXiv:2510.25380, sec. IV) and model card
# (huggingface.co/mace-foundations/mace-mh-1). Neither describes mh-0
# separately; its heads of the same name are taken to be the same.
_HEAD_INFO = {
    "omat_pbe": (("OMat24",), "PBE/PBE+U"),
    "mp_pbe_refit_add": (("MPtrj",), "PBE/PBE+U"),
    "matpes_r2scan": (("MatPES-r2SCAN",), "r2SCAN"),
    "oc20_usemppbe": (("OC20",), "PBE"),
    "omol": (("OMol25",), "wB97M-V"),
    "spice_wB97M": (("SPICE",), "wB97M-D3(BJ)/def2-TZVP"),
    "rgd1_b3lyp": (("RGD1",), "B3LYP/6-31G*"),
}


def mace_variant_info(spec) -> VariantInfo:
    url, training_data, level_of_theory = _VARIANTS[spec.model]
    description = None
    if spec.head is not None:
        training_data, level_of_theory = _HEAD_INFO[spec.head]
        description = f"Multihead model, evaluated with its {spec.head} head."
    return VariantInfo(
        description=description,
        training_data=training_data,
        level_of_theory=level_of_theory,
        checkpoint=url,
        elements=_ELEMENTS,
    )

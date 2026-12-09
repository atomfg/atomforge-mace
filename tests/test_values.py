"""atomforge's MACE against mace-torch's own, computed outside atomforge by
mace_values.py: the checkpoints the plugin loads, the elements they cover,
and the numbers of a few variants, with and without D3 dispersion.

    uv run pytest tests/test_values.py
    uv run pytest --atomforge-runtime tests/test_values.py
"""

import json
from pathlib import Path

import numpy as np
import pytest
from atomforge_core.elements import KNOWN_SYMBOLS, symbol
from atomforge_core.model.weights import LocalWeights
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_mace.definitions import (
    checkpoint_source,
    checkpoint_url,
    mace_supported_properties,
    mace_variant_info,
)
from atomforge_mace.spec import MACE, MACEModel

VALUES = json.loads((Path(__file__).parent / "mace_values.json").read_text())
CHECKPOINTS = VALUES["checkpoints"]

# Same route, same dtype (the plugin calls mace_mp as the recording did):
# what remains is summation order between runs and machines.
F64 = {
    "energy_per_atom": 1e-10,
    "forces": 1e-9,
    "stress": 1e-10,
    "sum_relative": 1e-12,
}
F32 = {
    "energy_per_atom": 1e-5,
    "forces": 1e-4,
    "stress": 1e-6,
    "sum_relative": 1e-6,
}
TOLERANCES = {"f64": F64, "f32": F32}
DTYPES = {"f64": "float64", "f32": "float32"}


# The checkpoints


def test_the_recorded_checkpoints_are_the_models_the_spec_offers():
    assert set(CHECKPOINTS) == set(MACEModel.__args__)


@pytest.mark.parametrize("model", MACEModel.__args__)
def test_the_plugin_pins_the_url_mace_maps_the_name_to(model):
    assert checkpoint_url(model) == CHECKPOINTS[model]["checkpoint"]


def test_the_executor_loads_the_pinned_checkpoint():
    assert checkpoint_source(MACE(model="medium")) == checkpoint_url("medium")


def test_local_weights_replace_the_checkpoint(tmp_path):
    path = tmp_path / "fine-tuned.model"
    path.write_bytes(b"not a real model")
    spec = MACE(model="medium", weights=LocalWeights(path))

    assert checkpoint_source(spec) == str(spec.weights.path)


@pytest.mark.parametrize("spec", MACE.variants(), ids=lambda spec: spec.variant_name)
def test_each_variant_declares_the_elements_of_its_checkpoint(spec):
    numbers = CHECKPOINTS[spec.model]["atomic_numbers"]
    elements = mace_variant_info(spec).elements

    assert elements == frozenset(symbol(z) for z in numbers)
    assert elements <= KNOWN_SYMBOLS


# The numbers


def cpu(precision: str) -> ExecutionResources:
    return ExecutionResources(accelerator="cpu", precision=precision, strict=True)


def single_point(backend, spec: MACE, structure_name: str, precision: str):
    from atomforge_builtins.task.single_point import SinglePoint

    structure = StructureData(**VALUES["structures"][structure_name])
    properties = {Property.ENERGY, Property.FORCES}
    properties |= mace_supported_properties(spec) & {Property.ENERGIES}
    if all(structure.pbc):
        properties.add(Property.STRESS)
    task = SinglePoint(structure=structure, properties=frozenset(properties))
    return backend.execute(task, model=spec, exec_resources=cpu(precision))


def voigt(stress) -> list[float]:
    s = np.asarray(stress)
    return [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]


def assert_close(result, expected, tolerances):
    n_atoms = len(result.forces)
    deviation = abs(result.energy - expected["energy"]) / n_atoms
    assert deviation <= tolerances["energy_per_atom"]
    np.testing.assert_allclose(
        result.forces, expected["forces"], rtol=0, atol=tolerances["forces"]
    )
    if "energies" in expected:
        np.testing.assert_allclose(
            result.energies,
            expected["energies"],
            rtol=0,
            atol=tolerances["energy_per_atom"],
        )
        # The per-atom energies sum to the energy, to the rounding of the
        # model's dtype: the omol head's are near -7900 eV per atom, where a
        # float32 sum carries 1e-3 eV.
        scale = sum(abs(e) for e in result.energies)
        assert abs(sum(result.energies) - result.energy) <= (
            tolerances["sum_relative"] * scale
        )
    else:
        assert result.energies is None
    if "stress" in expected:
        np.testing.assert_allclose(
            voigt(result.stress),
            expected["stress"],
            rtol=0,
            atol=tolerances["stress"],
        )


def spec_of(entry: dict) -> MACE:
    return MACE(
        model=entry["model"], head=entry["head"], dispersion=entry["dispersion"]
    )


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("precision", ["f64", "f32"])
@pytest.mark.parametrize("structure", list(VALUES["structures"]))
@pytest.mark.parametrize("variant", list(VALUES["values"]))
def test_matches_mace_mp(atomforge_backend, variant, structure, precision):
    entry = VALUES["values"][variant]
    expected = entry[DTYPES[precision]][structure]
    result = single_point(atomforge_backend, spec_of(entry), structure, precision)
    assert_close(result, expected, TOLERANCES[precision])


def test_dispersion_changes_the_energy():
    """The recording itself: D3 adds a binding energy, so the values tests of
    the -d3 variants check that dispersion reaches the model."""
    values = VALUES["values"]
    for plain, with_d3 in [
        ("medium", "medium-d3"),
        ("mh-1-omat_pbe", "mh-1-omat_pbe-d3"),
    ]:
        for structure in VALUES["structures"]:
            e = values[plain]["float64"][structure]["energy"]
            e_d3 = values[with_d3]["float64"][structure]["energy"]
            assert e_d3 < e - 1e-3, (plain, structure)


def test_dispersion_has_no_per_atom_energies():
    """mace_mp with D3 cannot give per-atom energies (the recording failed
    with PropertyNotImplementedError), so a dispersion spec does not declare
    them."""
    for entry in VALUES["values"].values():
        recorded = "energies" in entry["float64"]["H2O"]
        declared = Property.ENERGIES in mace_supported_properties(spec_of(entry))
        assert recorded == declared == (not entry["dispersion"])


# Inputs the model cannot take


@pytest.mark.atomforge_runtime
def test_stress_of_a_structure_not_periodic_in_all_directions_is_refused(
    atomforge_backend,
):
    from atomforge_builtins.task.single_point import SinglePoint

    structure = StructureData(**VALUES["structures"]["Cu111-slab"])
    task = SinglePoint(structure=structure, properties=frozenset({Property.STRESS}))
    with pytest.raises(Exception, match="periodic"):
        atomforge_backend.execute(task, model=MACE(), exec_resources=cpu("f64"))


def test_an_element_outside_the_checkpoint_is_not_declared():
    covered = set(CHECKPOINTS["medium"]["atomic_numbers"])
    outside = next(z for z in range(1, 119) if z not in covered)

    assert symbol(outside) not in mace_variant_info(MACE()).elements

"""Acceptance tests for the heads of the multihead MACE models.

See "MACE multihead models, design" (2026-11-30) in the engineering log.
tests/mace_heads.json holds the heads read from the checkpoints themselves
(written by tests/mace_heads.py). The runtime tests download the multihead
checkpoints:

    uv run pytest tests/test_heads.py
    uv run pytest --atomforge-runtime tests/test_heads.py
"""

import json
import math
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from atomforge_core.model.weights import LocalWeights
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_mace.definitions import checkpoint_url, mace_variant_info
from atomforge_mace.spec import MACE, MACEModel

RECORDED = json.loads(Path(__file__).with_name("mace_heads.json").read_text())
CHECKPOINT_HEADS = {
    model: frozenset(record["heads"]) for model, record in RECORDED["models"].items()
}
MULTIHEAD_MODELS = sorted(CHECKPOINT_HEADS)
SINGLE_HEAD_MODELS = [
    model for model in MACEModel.__args__ if model not in CHECKPOINT_HEADS
]
MULTIHEAD_VARIANTS = [
    (model, head)
    for model in MULTIHEAD_MODELS
    for head in sorted(CHECKPOINT_HEADS[model])
]


def declared_heads() -> dict[str, frozenset[str]]:
    """The heads the spec declares, per model, as its variants list them."""
    heads: dict[str, set[str]] = {}
    for variant in MACE.variants():
        head = getattr(variant, "head", None)
        if head is not None:
            heads.setdefault(variant.model, set()).add(head)
    return {model: frozenset(found) for model, found in heads.items()}


# The spec


def test_a_multihead_model_with_one_of_its_heads_is_a_variant():
    spec = MACE(model="mh-1", head="omat_pbe")

    assert spec.head == "omat_pbe"
    assert spec.variant_name == "mh-1-omat_pbe"


@pytest.mark.parametrize("model", MULTIHEAD_MODELS)
def test_a_multihead_model_needs_a_head(model):
    with pytest.raises(ValidationError, match=model):
        MACE(model=model)


def test_a_head_the_model_does_not_have_is_rejected():
    # rgd1_b3lyp is a head of mh-0, not of mh-1.
    with pytest.raises(ValidationError) as error:
        MACE(model="mh-1", head="rgd1_b3lyp")

    message = str(error.value)
    assert "rgd1_b3lyp" in message
    for head in CHECKPOINT_HEADS["mh-1"]:
        assert head in message, f"the message does not list mh-1's head {head}"


@pytest.mark.parametrize("model", SINGLE_HEAD_MODELS)
def test_a_single_head_model_takes_no_head(model):
    with pytest.raises(ValidationError, match=model):
        MACE(model=model, head="omat_pbe")


def test_a_single_head_model_needs_no_head():
    assert MACE(model="medium").head is None


# The variants


def test_the_declared_heads_are_the_checkpoints_heads():
    assert declared_heads() == CHECKPOINT_HEADS


def test_the_recorded_checkpoints_are_the_plugins():
    for model, record in RECORDED["models"].items():
        assert record["checkpoint"] == checkpoint_url(model), model


def test_one_variant_per_model_and_head():
    pairs = [(v.model, getattr(v, "head", None)) for v in MACE.variants()]

    assert len(pairs) == len(set(pairs))
    assert sorted(pairs, key=str) == sorted(
        [*MULTIHEAD_VARIANTS, *((m, None) for m in SINGLE_HEAD_MODELS)],
        key=str,
    )


# The metadata


@pytest.mark.parametrize(("model", "head"), MULTIHEAD_VARIANTS)
def test_a_multihead_variant_describes_its_head(model, head):
    info = mace_variant_info(MACE(model=model, head=head))

    assert info.level_of_theory is not None
    assert info.training_data
    assert head in info.description


def test_heads_at_different_levels_of_theory_say_so():
    omat = mace_variant_info(MACE(model="mh-1", head="omat_pbe"))
    omol = mace_variant_info(MACE(model="mh-1", head="omol"))

    assert omat.level_of_theory != omol.level_of_theory


def test_single_head_metadata_is_unchanged():
    info = mace_variant_info(MACE(model="medium"))

    assert info.level_of_theory == "PBE/PBE+U"
    assert info.training_data == ("MPtrj",)
    assert info.description is None


# At run time

CPU = ExecutionResources(accelerator="cpu", precision="f64", strict=True)

# A water molecule: every head gives it an energy.
WATER = StructureData(
    numbers=[8, 1, 1],
    positions=[[0.0, 0.0, 0.119], [0.0, 0.763, -0.477], [0.0, -0.763, -0.477]],
    cell=[[0.0] * 3] * 3,
    pbc=[False] * 3,
)


def energy(backend, spec: MACE) -> float:
    from atomforge_builtins.task.single_point import SinglePoint

    task = SinglePoint(structure=WATER, properties=frozenset({Property.ENERGY}))
    return backend.execute(task, model=spec, exec_resources=CPU).energy


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize(("model", "head"), MULTIHEAD_VARIANTS)
def test_every_declared_head_runs(atomforge_backend, model, head):
    assert math.isfinite(energy(atomforge_backend, MACE(model=model, head=head)))


@pytest.mark.atomforge_runtime
def test_the_head_reaches_the_model(atomforge_backend):
    omat = energy(atomforge_backend, MACE(model="mh-1", head="omat_pbe"))
    omol = energy(atomforge_backend, MACE(model="mh-1", head="omol"))

    assert omat != omol


@pytest.mark.atomforge_runtime
def test_a_head_missing_from_local_weights_fails_in_the_executor(
    atomforge_backend, tmp_path
):
    # mh-1's file, declared as mh-0: rgd1_b3lyp passes the host check, but
    # the file has no such head. mace-torch would use the last head instead.
    from test_manifest import _download

    source = _download(checkpoint_url("mh-1"))
    target = tmp_path / source.name
    shutil.copyfile(source, target)
    spec = MACE(model="mh-0", head="rgd1_b3lyp", weights=LocalWeights(target))

    with pytest.raises(RuntimeError) as error:
        energy(atomforge_backend, spec)

    message = str(error.value)
    assert "rgd1_b3lyp" in message
    for head in CHECKPOINT_HEADS["mh-1"]:
        assert head in message, f"the message does not list the file's head {head}"

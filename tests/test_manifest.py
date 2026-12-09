import os
import shutil
import urllib.request
from pathlib import Path

from atomforge_core.model.weights import LocalWeights
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import (
    ModelManifestCase,
    ModelPluginContract,
)

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

from atomforge_mace.definitions import checkpoint_url
from atomforge_mace.manifest import mace_manifest
from atomforge_mace.spec import MACE

RUNTIME_RESOURCES = ExecutionResources(accelerator="cpu", precision="f32")


def mace_spec_factory(model_cls):
    return model_cls(model="medium", dispersion=False)


CHECKPOINT_CACHE = (
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    / "atomforge-mace-tests"
)


def _download(url: str) -> Path:
    target = CHECKPOINT_CACHE / url.rsplit("/", 1)[-1]
    if not target.is_file():
        CHECKPOINT_CACHE.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial")
        urllib.request.urlretrieve(url, partial)
        partial.rename(target)
    return target


def mace_local_weights(spec, directory: Path) -> LocalWeights:
    """The variant's own foundation model, as a local file: what fine-tuning
    with MACE writes, without the fine-tuning."""
    source = _download(checkpoint_url(spec.model))
    target = directory / source.name
    shutil.copyfile(source, target)
    return LocalWeights(target)


class TestMACEManifest(ModelPluginContract):
    manifest_case = ModelManifestCase(
        manifest=mace_manifest,
        entry_point_name="mace",
        entry_point_package="atomforge-mace",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_mace.manifest:mace_manifest",
        model_spec_factory=mace_spec_factory,
        runtime_exec_resources=RUNTIME_RESOURCES,
        local_weights_factory=mace_local_weights,
    )


def test_mace_profile_constraints():
    factory = mace_manifest.environment_factory_cls.load_symbol()()

    tested = factory(MACE(environment_profile="tested"))
    latest = factory(MACE(environment_profile="latest"))

    assert tested.python == "==3.12.*"
    assert frozenset(tested.requirements) == frozenset(
        (
            "mace-torch==0.3.16",
            "torch==2.14.0",
            "numpy==2.5.4",
            "ase==3.29.0",
            "torch-dftd==0.5.3",
            "pymatgen==2026.10.24",
        )
    )
    assert latest.python == "<3.15,>=3.12"
    assert frozenset(latest.requirements) == frozenset(
        (
            "mace-torch>=0.3.16",
            "torch>=2.14.0",
            "ase>=3.29.0",
            "torch-dftd>=0.5.3",
            "pymatgen>=2026.10.24",
        )
    )

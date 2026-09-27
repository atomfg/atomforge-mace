from pathlib import Path
import sys

from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import (
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelManifestCase,
    ModelManifestContract,
    ModelManifestSymbolContract,
    ModelRegistryContract,
    ModelSinglePointRuntimeContract,
    ModelSpecContract,
)

PLUGIN_SRC = Path(__file__).resolve().parents[1] / "src"
PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

if str(PLUGIN_SRC) not in sys.path:
    sys.path.insert(0, str(PLUGIN_SRC))

from atomforge_mace.manifest import mace_manifest  # noqa: E402
from atomforge_mace.spec import MACE  # noqa: E402

RUNTIME_RESOURCES = ExecutionResources(accelerator="cpu", precision="f32")


def mace_spec_factory(model_cls):
    return model_cls(model="medium", dispersion=False)


class TestMACEManifest(
    ModelManifestContract,
    ModelManifestSymbolContract,
    ModelSpecContract,
    ModelRegistryContract,
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelSinglePointRuntimeContract,
):
    manifest_case = ModelManifestCase(
        manifest=mace_manifest,
        entry_point_name="mace",
        entry_point_package="atomforge-mace",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_mace.manifest:mace_manifest",
        model_spec_factory=mace_spec_factory,
        runtime_exec_resources=RUNTIME_RESOURCES,
    )


def mace_latest_spec_factory(model_cls):
    return model_cls(model="medium", dispersion=False, environment_profile="latest")


class TestMACELatestProfile(
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelSinglePointRuntimeContract,
):
    manifest_case = ModelManifestCase(
        manifest=mace_manifest,
        entry_point_name="mace",
        entry_point_package="atomforge-mace",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_mace.manifest:mace_manifest",
        model_spec_factory=mace_latest_spec_factory,
        runtime_exec_resources=RUNTIME_RESOURCES,
    )


def test_mace_profile_constraints():
    factory = mace_manifest.environment_factory_cls.load_symbol()()

    tested = factory(MACE(environment_profile="tested"))
    latest = factory(MACE(environment_profile="latest"))

    assert tested.python == "==3.12.*"
    assert frozenset(tested.requirements) == frozenset(
        ("mace-torch==0.3.16", "torch==2.14.0", "ase==3.29.0")
    )
    assert latest.python == ">=3.12"
    assert frozenset(latest.requirements) == frozenset(
        ("mace-torch>=0.3.16", "torch>=2.14.0", "ase>=3.29.0")
    )

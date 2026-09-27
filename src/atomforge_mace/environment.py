from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import (
    DependencySummary,
    environment_factory_from_callable,
)

tested_requirements = ("mace-torch==0.3.16", "torch==2.14.0", "ase==3.29.0")
latest_requirements = ("mace-torch>=0.3.16", "torch>=2.14.0", "ase>=3.29.0")
environment_profiles = {
    "tested": EnvironmentSpec(
        name="mace", python="==3.12.*", requirements=tested_requirements
    ),
    "latest": EnvironmentSpec(
        name="mace", python=">=3.12", requirements=latest_requirements
    ),
}

MACEEnvironmentFactory = environment_factory_from_callable(
    lambda spec: environment_profiles[spec.environment_profile],
    DependencySummary(
        possible_requirements=tested_requirements + latest_requirements,
        possible_python=("==3.12.*", ">=3.12"),
    ),
)

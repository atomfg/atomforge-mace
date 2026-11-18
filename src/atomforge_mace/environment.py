from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import (
    DependencySummary,
    environment_factory_from_callable,
)

tested_requirements = ("mace-torch==0.3.16", "torch==2.14.0", "ase==3.29.0")
latest_requirements = ("mace-torch>=0.3.16", "torch>=2.14.0", "ase>=3.29.0")
# Capped below 3.15: mace-torch needs h5py, which has no Python 3.15 wheels yet,
# and building it from source needs a system HDF5. Lift the cap once h5py
# publishes 3.15 wheels.
latest_python = ">=3.12,<3.15"
environment_profiles = {
    "tested": EnvironmentSpec(
        name="mace", python="==3.12.*", requirements=tested_requirements
    ),
    "latest": EnvironmentSpec(
        name="mace", python=latest_python, requirements=latest_requirements
    ),
}

MACEEnvironmentFactory = environment_factory_from_callable(
    lambda spec: environment_profiles[spec.environment_profile],
    DependencySummary(
        possible_requirements=tested_requirements + latest_requirements,
        possible_python=("==3.12.*", latest_python),
    ),
)

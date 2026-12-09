from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import (
    DependencySummary,
    environment_factory_from_callable,
)

# torch-dftd provides the D3(BJ) dispersion correction that mace_mp adds with
# dispersion=True; mace-torch does not depend on it. torch-dftd imports
# pymatgen, unbounded: an older pymatgen (2024.5.1, which a resolver can fall
# back to) is built against numpy 1, fails to import under numpy 2, and mace
# then reports torch-dftd as missing. Hence the pymatgen bound.
tested_requirements = (
    "mace-torch==0.3.16",
    "torch==2.14.0",
    "numpy==2.5.4",
    "ase==3.29.0",
    "torch-dftd==0.5.3",
    "pymatgen==2026.10.24",
)
latest_requirements = (
    "mace-torch>=0.3.16",
    "torch>=2.14.0",
    "ase>=3.29.0",
    "torch-dftd>=0.5.3",
    "pymatgen>=2026.10.24",
)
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

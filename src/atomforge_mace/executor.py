from typing import Any

from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData

from atomforge_mace.spec import MACE


class MACEExecutor(ModelExecutor[MACE]):
    def __init__(self, spec: MACE, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        from mace.calculators import mace_mp

        # A local model file replaces the foundation model; atomforge has
        # checked its hash.
        model = spec.model if spec.weights is None else str(spec.weights.path)
        self._calc = mace_mp(
            model=model,
            dispersion=spec.dispersion,
            **self.resource_conversion(resolved_resources),
        )

    def resource_conversion(
        self, resolved_resources: ResolvedResources
    ) -> dict[str, Any]:
        if resolved_resources.precision is not None:
            if resolved_resources.precision == "f64":
                default_dtype = "float64"
            elif resolved_resources.precision == "f32":
                default_dtype = "float32"
        else:
            default_dtype = "float32"

        if resolved_resources.accelerator == "cuda":
            device = "cuda"
        elif resolved_resources.accelerator == "mps":
            device = "mps"
        elif resolved_resources.accelerator == "cpu":
            device = "cpu"
        else:
            device = None

        return {"default_dtype": default_dtype, "device": device}

    def convert_structure(self, structure: StructureData):
        from ase import Atoms

        return Atoms(**structure.to_ase_dict())

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        import numpy as np

        atoms = self.convert_structure(structure)
        atoms.calc = self._calc

        # ModelResult holds a float energy and float64 arrays whatever dtype
        # the model ran in (float32 by default); np.array copies, so the result
        # owns its memory.
        if Property.FORCES in properties:
            forces = np.array(atoms.get_forces(), dtype=np.float64)
        else:
            forces = None

        if Property.ENERGY in properties:
            energy = float(atoms.get_potential_energy())
        else:
            energy = None

        return ModelResult(energy=energy, forces=forces)

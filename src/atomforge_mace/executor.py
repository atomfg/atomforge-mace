from typing import Any

from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData
from atomforge_core.structure_support import UnsupportedStructureError

from atomforge_mace.definitions import checkpoint_source
from atomforge_mace.spec import MACE


class MACEExecutor(ModelExecutor[MACE]):
    def __init__(self, spec: MACE, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        from mace.calculators import mace_mp

        # The pinned checkpoint URL, or a local model file in place of the
        # foundation model (atomforge has checked its hash).
        model = checkpoint_source(spec)
        head = {} if spec.head is None else {"head": spec.head}
        self._calc = mace_mp(
            model=model,
            dispersion=spec.dispersion,
            **head,
            **self.resource_conversion(resolved_resources),
        )
        # mace-torch uses the model's last head, with a warning, when the
        # requested one is missing; a file's heads may differ from those the
        # spec checked.
        if spec.head is not None:
            calc = self._mace_calculator()
            if calc.head != spec.head:
                raise ValueError(
                    f"head {spec.head} is not in the loaded model {model}; "
                    f"its heads are: {', '.join(sorted(calc.available_heads))}"
                )
        # The elements the loaded model covers. For a foundation model the
        # worker has already checked the variant's declared elements; a local
        # file may cover fewer.
        self._atomic_numbers = frozenset(
            int(z) for z in self._mace_calculator().z_table.zs
        )

    def _mace_calculator(self):
        """The MACECalculator, also when mace_mp wraps it with D3 in a
        SumCalculator."""
        from mace.calculators import MACECalculator

        if isinstance(self._calc, MACECalculator):
            return self._calc
        return next(c for c in self._calc.mixer.calcs if isinstance(c, MACECalculator))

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

        if Property.STRESS in properties and not all(structure.pbc):
            raise ValueError(
                "stress needs a structure periodic in all three directions"
            )
        missing = sorted(set(structure.numbers) - self._atomic_numbers)
        if missing:
            raise UnsupportedStructureError(
                f"the loaded model does not cover atomic numbers {missing}"
            )

        atoms = self.convert_structure(structure)
        atoms.calc = self._calc

        # ModelResult holds a float energy and float64 arrays whatever dtype
        # the model ran in (float32 by default); np.array copies, so the result
        # owns its memory. The calculator computes everything in one pass and
        # caches it for the atoms, so each property costs nothing extra.
        energy = forces = stress = energies = None
        if Property.ENERGY in properties:
            energy = float(atoms.get_potential_energy())
        if Property.FORCES in properties:
            forces = np.array(atoms.get_forces(), dtype=np.float64)
        if Property.ENERGIES in properties:
            energies = np.array(atoms.get_potential_energies(), dtype=np.float64)
        if Property.STRESS in properties:
            # ase's sign convention, in eV/Å³, as a 3×3 array.
            stress = np.array(atoms.get_stress(voigt=False), dtype=np.float64)

        return ModelResult(
            energy=energy, forces=forces, stress=stress, energies=energies
        )

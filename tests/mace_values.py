"""Values from mace-torch itself, outside atomforge, for test_values.py.

For every foundation model that mace_mp() knows by name, records the URL that
mace-torch maps the name to (mace.calculators.foundations_models.mace_mp_urls),
the file's sha256 and the atomic numbers the checkpoint covers. For a few
variants, evaluates fixed structures through mace's own route,
mace_mp(model=<name>, ...), in float32 and float64, and writes energy,
per-atom energies, forces and stress (where periodic), with D3 dispersion for
some. Everything goes to mace_values.json, with the structures and versions.

Run with the tested pins, outside the plugin's environment:

    uv run --isolated --no-project --python 3.12 \
        --with mace-torch==0.3.16 --with torch==2.14.0 --with ase==3.29.0 \
        --with torch-dftd==0.5.3 \
        python tests/mace_values.py

It downloads all sixteen checkpoints (about 1 GB) into mace's cache,
~/.cache/mace.
"""

import contextlib
import hashlib
import io
import json
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111, molecule
from ase.calculators.calculator import PropertyNotImplementedError

HERE = Path(__file__).parent

# (model, head, dispersion): the variants whose numbers are recorded. medium
# is the contracts' variant; medium-omat-0 an ASL checkpoint; mh-1 a
# multihead model, at a materials and a molecular head.
VALUE_VARIANTS = [
    ("medium", None, False),
    ("medium-mpa-0", None, False),
    ("medium-omat-0", None, False),
    ("mh-1", "omat_pbe", False),
    ("mh-1", "omol", False),
    ("medium", None, True),
    ("mh-1", "omat_pbe", True),
]


def structures() -> dict[str, Atoms]:
    rng = np.random.default_rng(7)
    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.positions += rng.normal(0, 0.05, si.positions.shape)
    mgo = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    mgo.positions += rng.normal(0, 0.05, mgo.positions.shape)
    mgo.cell[0, 1] = 0.1  # a non-orthogonal cell
    water = molecule("H2O")
    water.pbc = False
    slab = fcc111("Cu", (2, 2, 3), vacuum=6.0)
    slab.pbc = [True, True, False]
    slab.positions += rng.normal(0, 0.05, slab.positions.shape)
    return {"Si-rattled": si, "MgO-rattled": mgo, "H2O": water, "Cu111-slab": slab}


def as_dict(atoms: Atoms) -> dict:
    return {
        "numbers": atoms.numbers.tolist(),
        "positions": atoms.positions.tolist(),
        "cell": atoms.cell.array.tolist(),
        "pbc": atoms.pbc.tolist(),
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextlib.contextmanager
def quiet():
    """mace prints banners to stdout; keep them out of the output."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


def checkpoint(name: str, url: str) -> dict:
    import torch
    from mace.calculators.foundations_models import download_mace_mp_checkpoint

    with quiet():
        path = Path(download_mace_mp_checkpoint(name))
        model = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "checkpoint": url,
        "sha256": sha256(path),
        "atomic_numbers": sorted(int(z) for z in model.atomic_numbers),
    }


def evaluate(model, head, dispersion, dtype, atoms_by_name) -> dict:
    from mace.calculators import mace_mp

    kwargs = {"head": head} if head is not None else {}
    with quiet():
        calc = mace_mp(
            model=model,
            dispersion=dispersion,
            default_dtype=dtype,
            device="cpu",
            **kwargs,
        )
    values = {}
    for name, atoms in atoms_by_name.items():
        atoms = atoms.copy()
        atoms.calc = calc
        with quiet():
            entry = {
                "energy": float(atoms.get_potential_energy()),
                "forces": atoms.get_forces().tolist(),
            }
            try:
                entry["energies"] = atoms.get_potential_energies().tolist()
            except PropertyNotImplementedError as error:  # D3 has none
                entry["energies_error"] = f"{type(error).__name__}: {error}"
            if all(atoms.pbc):
                entry["stress"] = atoms.get_stress(voigt=True).tolist()
        values[name] = entry
    return values


def variant_key(model, head, dispersion) -> str:
    key = model if head is None else f"{model}-{head}"
    return f"{key}-d3" if dispersion else key


def main() -> None:
    from mace.calculators.foundations_models import mace_mp_urls

    atoms_by_name = structures()
    record = {
        "versions": {
            "python": sys.version.split()[0],
            "mace-torch": version("mace-torch"),
            "torch": version("torch"),
            "ase": version("ase"),
            "torch-dftd": version("torch-dftd"),
        },
        "structures": {n: as_dict(a) for n, a in atoms_by_name.items()},
        "checkpoints": {n: checkpoint(n, u) for n, u in mace_mp_urls.items()},
        "values": {},
    }
    for model, head, dispersion in VALUE_VARIANTS:
        key = variant_key(model, head, dispersion)
        record["values"][key] = {
            "model": model,
            "head": head,
            "dispersion": dispersion,
            "float32": evaluate(model, head, dispersion, "float32", atoms_by_name),
            "float64": evaluate(model, head, dispersion, "float64", atoms_by_name),
        }
        print(f"recorded {key}", file=sys.stderr)
    target = HERE / "mace_values.json"
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {target}", file=sys.stderr)


if __name__ == "__main__":
    main()

# atomforge-mace

atomforge model plugin for the [MACE](https://github.com/ACEsuit/mace)
foundation models: MACE-MP-0, MPA-0, OMAT-0, MATPES-0 and the multihead
MACE-MH models. It returns energy, forces, stress and per-atom energies, in
float32 or float64, on the CPU or an NVIDIA GPU, optionally with D3(BJ)
dispersion.

```python
from atomforge_mace import MACE

MACE()                                    # MACE-MP-0 medium
MACE(model="medium-mpa-0")
MACE(model="mh-1", head="omat_pbe")       # a multihead model needs a head
MACE(model="medium", dispersion=True)     # + D3(BJ)
```

## Spec

| Field | Role | Values |
|---|---|---|
| `model` | Variant | a foundation model by its `mace_mp` name (below); default `medium` |
| `head` | Variant | for `mh-0` and `mh-1` only, and required for them: the head, which sets the level of theory |
| `dispersion` | Setting | `False` (default) or `True`: add the D3(BJ) correction (torch-dftd) |
| `weights` | local weights | a MACE model file, e.g. from fine-tuning; `model` then names the model it was fine-tuned from |

The kind is `mace`. The models are those `mace_mp` knows by name in
mace-torch 0.3.16:

| `model` | Training data | Level of theory | Weights licence |
|---|---|---|---|
| `small`, `medium`, `large` | MPtrj | PBE/PBE+U | MIT |
| `small-0b`, `medium-0b` | MPtrj | PBE/PBE+U | MIT |
| `small-0b2`, `medium-0b2`, `large-0b2` | MPtrj | PBE/PBE+U | MIT |
| `medium-0b3` | MPtrj | PBE/PBE+U | MIT |
| `medium-mpa-0` | MPtrj, sAlex | PBE/PBE+U | MIT |
| `small-omat-0`, `medium-omat-0` | OMat24 | PBE/PBE+U | ASL |
| `mace-matpes-pbe-0` | OMat24, MatPES-PBE | PBE | ASL |
| `mace-matpes-r2scan-0` | OMat24, MatPES-r2SCAN | r2SCAN | ASL |
| `mh-0`, `mh-1` | by head (below) | by head | ASL |

The heads of the multihead models, from the
[MACE-MH-1 paper](https://arxiv.org/abs/2510.25380) (sec. IV) and
[model card](https://huggingface.co/mace-foundations/mace-mh-1):

| `head` | Training data | Level of theory | In |
|---|---|---|---|
| `omat_pbe` | OMat24 | PBE/PBE+U | mh-0, mh-1 |
| `mp_pbe_refit_add` | MPtrj | PBE/PBE+U | mh-0, mh-1 |
| `matpes_r2scan` | MatPES-r2SCAN | r2SCAN | mh-0, mh-1 |
| `oc20_usemppbe` | OC20 | PBE | mh-0, mh-1 |
| `omol` | OMol25 | ωB97M-V | mh-0, mh-1 |
| `spice_wB97M` | SPICE | ωB97M-D3(BJ)/def2-TZVP | mh-0, mh-1 |
| `rgd1_b3lyp` | RGD1 | B3LYP/6-31G* | mh-0 |

## Run the tests

```bash
uv run pytest                            # wiring and host tests
uv run pytest --atomforge-environment    # + worker environments resolve
uv run pytest --atomforge-runtime        # + runs the models
```

The runtime tests download the checkpoints of `medium`, `medium-mpa-0`,
`medium-omat-0`, `mh-0` and `mh-1` (about 300 MB) into `~/.cache/mace`.
`tests/mace_values.py` computes the reference numbers in
`tests/mace_values.json` with mace-torch alone, outside atomforge, and
downloads all sixteen checkpoints (about 1 GB).

## Model notes

- **Package.** [`mace-torch`](https://pypi.org/project/mace-torch/) 0.3.16,
  with torch 2.14.0, numpy 2.5.4, ase 3.29.0, torch-dftd 0.5.3 and
  pymatgen 2026.10.24 and Python 3.12 in `tested`. torch-dftd needs pymatgen
  and does not bound it. A resolver can fall back to pymatgen 2024.5.1, which
  is built against numpy 1 and fails to import (mace then reports torch-dftd
  as missing), so `latest` keeps pymatgen at 2026.10.24 or newer.
  `latest` takes the newest of each, on Python below 3.15: mace-torch needs
  h5py, which has no 3.15 wheels yet.
- **Weights.** The plugin passes each model's checkpoint URL (as mace-torch
  0.3.16 maps the name, `foundations_models.mace_mp_urls`) to `mace_mp`
  rather than the name, so a newer mace-torch in `latest` cannot load a
  different file than the one atomforge records as the variant's
  checkpoint. The files are GitHub release assets of
  [mace-mp](https://github.com/ACEsuit/mace-mp/releases) and
  [mace-foundations](https://github.com/ACEsuit/mace-foundations/releases),
  downloaded on first use into `~/.cache/mace`; they are not checked against
  a hash. `tests/mace_values.json` records each file's sha256.
- **Local weights.** A whole model file as MACE's fine-tuning writes it. The
  plugin checks after loading that a requested head is in the file (mace-torch
  would otherwise fall back to the file's last head) and refuses a structure
  with an element the file does not cover.
- **Elements.** Declared per variant from the checkpoint's own atomic number
  table (`tests/mace_values.json`); atomforge refuses other elements before
  the model runs.
- **Periodicity.** Periodic, isolated and mixed boundary conditions all run.
  Stress for a structure that is not periodic in all three directions is an
  error.
- **Charge and spin.** Not read. None of these checkpoints embeds a charge or
  spin, the `omol` heads included, so a charged or non-singlet structure is
  rejected by atomforge.
- **Outputs.** `MACECalculator` returns energy (eV), forces (eV/Å), stress
  (eV/Å³, ase's sign convention; the plugin takes it as a 3×3 array) and the
  per-atom node energies, which sum to the energy.
- **Physics.** Forces and stress are derivatives of the predicted energy with
  respect to positions and strain, so forces are conservative. MACE is
  E(3)-equivariant by construction
  ([Batatia et al. 2022](https://openreview.net/forum?id=YPpSngE-ZU)), so the
  energy is invariant to rotation and translation.
- **Dispersion.** `dispersion=True` makes `mace_mp` add torch-dftd's
  D3(BJ) calculator for PBE (`dispersion_xc="pbe"`, a cutoff of 40 Bohr)
  through an ase `SumCalculator`. The plugin installs
  [`torch-dftd`](https://pypi.org/project/torch-dftd/) for it.
  `tests/test_values.py` checks the result against `mace_mp` with
  dispersion outside atomforge.
- **Precision.** `mace_mp(default_dtype=...)` converts the model to float32
  or float64. mace sets torch's default dtype only inside a context manager
  around each calculation, and changes no other process-wide state.
- **Resources.** CPU and CUDA, each at f32 and f64. CUDA is plain torch in
  mace and is declared before the plugin has run on an NVIDIA GPU. MPS and
  ROCm are not declared (not run).
- **Files outside the environment.** `~/.cache/mace` (the checkpoints). The
  tests keep a copy of the checkpoints they use as local weights in
  `~/.cache/atomforge-mace-tests`.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs the
model's packages, and the model downloads its weights, each under its own
terms.

- Code: mace-torch, MIT
  ([LICENSE](https://github.com/ACEsuit/mace/blob/main/LICENSE.md));
  torch-dftd, MIT
  ([LICENSE](https://github.com/pfnet-research/torch-dftd/blob/master/LICENSE)).
- Weights: by model, as the table above says. MACE-MP-0 (all versions) and
  MPA-0 are MIT. OMAT-0, MATPES-0, MH-0 and MH-1 are under the Academic
  Software License, which does not allow commercial use, according to the
  [mace-foundations](https://github.com/ACEsuit/mace-foundations) table and
  the [MACE-MH-1 model card](https://huggingface.co/mace-foundations/mace-mh-1).
  Using them through atomforge does not change their terms.

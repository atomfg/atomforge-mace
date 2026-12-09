# atomforge-mace: model notes

What the plugin's declarations rest on: the package and its pins, the
weights, outputs, physics, inputs, dispersion, precision, resources and
files outside the environment, with the evidence for each. The
user-facing summary is in the [README](README.md).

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

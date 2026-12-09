# atomforge-mace

atomforge model plugin for the [MACE](https://github.com/ACEsuit/mace)
foundation models: MACE-MP-0, MPA-0, OMAT-0, MATPES-0 and the multihead
MACE-MH models, optionally with D3(BJ) dispersion.

```python
from atomforge_mace import MACE

MACE()                                    # MACE-MP-0 medium
MACE(model="medium-mpa-0")
MACE(model="mh-1", head="omat_pbe")       # a multihead model needs a head
MACE(model="medium", dispersion=True)     # + D3(BJ)
```

Model kind: `mace`.

Properties:

- energy
- forces
- stress
- energies (per atom; not with `dispersion=True`)

Resources:

- cpu: f32, f64
- cuda: f32, f64

## Spec

| Field | Role | Values |
|---|---|---|
| `model` | Variant | a foundation model by its `mace_mp` name (below); default `medium` |
| `head` | Variant | for `mh-0` and `mh-1` only, and required for them: the head, which sets the level of theory |
| `dispersion` | Setting | `False` (default) or `True`: add the D3(BJ) correction (torch-dftd) |
| `weights` | local weights | a MACE model file, e.g. from fine-tuning; `model` then names the model it was fine-tuned from |

The models are those `mace_mp` knows by name in mace-torch 0.3.16:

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

The [model notes](https://github.com/atomfg/atomforge-mace/blob/main/model_notes.md)
give the evidence behind each declaration: the package and its pins, how the
checkpoints are pinned, local weights, elements, outputs and units, physics,
dispersion, precision, resources and files outside the environment.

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

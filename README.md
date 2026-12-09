# atomforge-chgnet

atomforge model plugin for the [CHGNet](https://github.com/CederGroupHub/chgnet)
pretrained interatomic potentials: the MPtrj models v0.3.0 and v0.2.0 and the
r2SCAN transfer-learned model, all bundled with chgnet 0.4.2.

```python
from atomforge_chgnet import CHGNet

CHGNet()                  # v0.3.0
CHGNet(model="r2scan")    # transfer-learned to MP-r2SCAN
```

Model kind: `chgnet`. CHGNet takes fully periodic structures only (H to Pu).

Properties:

- energy
- forces
- stress
- energies (per atom)
- magmoms (magnetic moments, in μB)

Resources:

- cpu: f32
- cuda: f32
- mps: f32

Task override: `atomic_descriptor` returns CHGNet's atom features (64 per
atom) through atomforge-builtins' `AtomicDescriptor` task.

## Spec

| Field | Role | Values |
|---|---|---|
| `model` | Variant | `"0.3.0"` (default), `"0.2.0"` or `"r2scan"`, the names `CHGNet.load` takes |
| `environment_profile` | | `"tested"` (default) or `"latest"` |

| `model` | Training data | Level of theory |
|---|---|---|
| `0.3.0` | MPtrj | PBE/PBE+U |
| `0.2.0` | MPtrj (the model of the CHGNet paper) | PBE/PBE+U |
| `r2scan` | MPtrj, then MP-r2SCAN | r2SCAN |

## Run the tests

```bash
uv run pytest                            # wiring and host tests
uv run pytest --atomforge-environment    # + worker environments resolve
uv run pytest --atomforge-runtime        # + runs the models
```

The models ship inside chgnet, so the tests download nothing beyond the
worker environment. `tests/chgnet_values.py` computes the reference numbers
in `tests/chgnet_values.json` with chgnet alone, outside atomforge.

## Model notes

The [model notes](https://github.com/atomfg/atomforge-chgnet/blob/main/model_notes.md)
give the evidence behind each declaration: the package and its pins, the
bundled checkpoints, elements, boundary conditions, outputs and units,
precision, devices and the task override.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs
chgnet, which bundles the weights, under its own terms.

- Code and weights: chgnet is under a modified BSD licence (Lawrence
  Berkeley National Laboratory's BSD-3-Clause variant, which adds a clause on
  contributed enhancements), according to its
  [LICENSE](https://github.com/CederGroupHub/chgnet/blob/main/LICENSE); PyPI
  lists it as "Modified BSD". The pretrained weights are part of the package.
- Please cite the [CHGNet paper](https://doi.org/10.1038/s42256-023-00716-3),
  and for `r2scan` the
  [cross-functional transferability paper](https://doi.org/10.1038/s41524-025-01796-y).

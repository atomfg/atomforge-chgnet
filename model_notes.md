# atomforge-chgnet: model notes

What the plugin's declarations rest on, with the evidence for each. The
user-facing summary is in the [README](README.md). Code references are to
chgnet 0.4.2.

**Package and pins.** The worker installs `chgnet`, `torch` and `ase`. The
`tested` profile pins chgnet 0.4.2, torch 2.14.0 and ase 3.29.0 on Python
3.12; `latest` takes the same packages with lower bounds on Python
`>=3.12,<3.13`. chgnet 0.4.2 is the latest release and has wheels only up to
CPython 3.12 (it compiles a Cython graph builder), so a newer Python would
build it from source.

**Models.** `CHGNet.load(model_name=...)` (`chgnet/model/model.py`) knows
three checkpoints, all inside the package under `chgnet/pretrained/`:

| `model` | File |
|---|---|
| `0.3.0` | `chgnet_0.3.0_e29f68s314m37.pth.tar` |
| `0.2.0` | `chgnet_0.2.0_e30f77s348m32.pth.tar` |
| `r2scan` | `chgnet_r2scan_transfer_learning_e15f36s161m23.pth.tar` |

`0.3.0` is the default and the current MPtrj model; `0.2.0` is the model of
the CHGNet paper, kept by chgnet for compatibility (it loads with
`mlp_out_bias=True`). `r2scan` starts from v0.3.0 and is transfer-learned on
MP-r2SCAN (`chgnet/pretrained/r2scan/README.md`; Huang et al.,
[npj Comput. Mater. (2025)](https://doi.org/10.1038/s41524-025-01796-y)).
Since the weights ship in the wheel, the chgnet pin fixes them;
`tests/chgnet_values.json` records each file's sha256. Nothing is downloaded
and nothing is written outside the environment.

**Elements.** Each model's atom embedding has 94 rows, one per element from H
to Pu (`atom_embedding.embedding.num_embeddings`, recorded in
`chgnet_values.json`). Am (95) fails inside the model with a matrix shape
error, so the variants declare H to Pu and atomforge rejects other elements
before compute.

**Boundary conditions: periodic only.** The executor (like chgnet's own
`CHGNetCalculator`) converts the structure to a pymatgen `Structure`, which is
periodic in all three directions. A structure without a cell fails with a
singular matrix, and a molecule or slab with a cell would be computed as a
periodic crystal, with images inside the 6 Å atom-graph cutoff. The variants
declare `periodicity={"periodic"}`, so atomforge rejects isolated and mixed
structures before compute.

**Outputs and units.** The model predicts the energy per atom
(`is_intensive=True`); the executor multiplies it by the number of atoms, as
`CHGNetCalculator` does. Forces are in eV/Å. Stress comes out in GPa
(`model.py`, "Convert Stress unit from eV/A^3 to GPa") and is multiplied by
`ase.units.GPa`, giving eV/Å³ with ASE's sign, as `CHGNetCalculator` does with
its default `stress_weight`. Per-atom energies are chgnet's site energies,
which sum to the energy. Magnetic moments are in μB. `tests/test_values.py`
checks every output of every model against `CHGNetCalculator` outside
atomforge, on three periodic structures (rattled Si, rattled MgO in a
non-orthogonal cell, and bcc Fe).

**Tasks.** `predict_graph` accepts only the tasks `e`, `ef`, `em`, `efs` and
`efsm`. The executor asks for `efsm` when magnetic moments come with forces
(there is no `efm`), and drops the extra outputs.

**Physics.** Forces and stress are derivatives of the energy (chgnet's
`compute_force`/`compute_stress` use autograd), so forces are conservative.

**Precision and devices.** CHGNet runs in float32: its weights and graphs are
float32 and it has no float64 path, so every accelerator declares f32 only.
cpu, cuda and mps are passed to chgnet's `determine_device`, which places the
model; mps and cuda have not run in this plugin's tests. chgnet's inference
code sets no process-wide torch state (only its trainer seeds torch).

**Task override.** `atomic_descriptor` returns the atom features of
`CHGNet.predict_structure(..., return_atom_feas=True)`, 64 per atom. The
override imports atomforge-builtins, which the worker environment has with
the task's own distribution, so the plugin does not depend on it.
`tests/test_values.py` checks the features against chgnet's.

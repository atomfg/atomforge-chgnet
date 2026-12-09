"""Values from chgnet itself, outside atomforge, for test_values.py.

For each pretrained model the spec offers, records the bundled checkpoint
(file name and sha256), the atomic numbers its embedding covers, and the
numbers chgnet's own CHGNetCalculator gives for a few periodic structures:
energy, per-atom energies, forces, stress (ASE convention, eV/Å³) and
magnetic moments, and the atom features predict_structure returns (the
plugin's atomic_descriptor). Everything goes to chgnet_values.json, with the structures
and versions.

Run with the tested pins, outside the plugin's environment:

    uv run --isolated --no-project --python 3.12 \
        --with chgnet==0.4.2 --with torch==2.14.0 --with ase==3.29.0 \
        python tests/chgnet_values.py
"""

import hashlib
import json
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk

HERE = Path(__file__).parent

MODELS = ["0.3.0", "0.2.0", "r2scan"]


def structures() -> dict[str, Atoms]:
    rng = np.random.default_rng(11)
    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.positions += rng.normal(0, 0.05, si.positions.shape)
    mgo = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    mgo.positions += rng.normal(0, 0.05, mgo.positions.shape)
    mgo.cell[0, 1] = 0.1  # a non-orthogonal cell
    fe = bulk("Fe", "bcc", a=2.87, cubic=True).repeat((2, 1, 1))
    fe.positions += rng.normal(0, 0.05, fe.positions.shape)
    return {"Si-rattled": si, "MgO-rattled": mgo, "Fe-bcc": fe}


def as_dict(atoms: Atoms) -> dict:
    return {
        "numbers": atoms.numbers.tolist(),
        "positions": atoms.positions.tolist(),
        "cell": atoms.cell.array.tolist(),
        "pbc": atoms.pbc.tolist(),
    }


def checkpoint(name: str, model) -> dict:
    import chgnet

    root = Path(chgnet.__file__).parent / "pretrained" / name
    (path,) = root.glob("*.pth.tar")
    # The embedding has one row per element, Z = 1 .. n.
    n = model.atom_embedding.embedding.num_embeddings
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "atomic_numbers": list(range(1, n + 1)),
    }


def evaluate(model, atoms_by_name) -> dict:
    from chgnet.model import CHGNetCalculator
    from pymatgen.io.ase import AseAtomsAdaptor

    calc = CHGNetCalculator(model=model, use_device="cpu", return_site_energies=True)
    values = {}
    for name, atoms in atoms_by_name.items():
        atoms = atoms.copy()
        atoms.calc = calc
        values[name] = {
            "energy": float(atoms.get_potential_energy()),
            "energies": np.asarray(calc.results["energies"]).tolist(),
            "forces": atoms.get_forces().tolist(),
            "stress": atoms.get_stress(voigt=True).tolist(),
            "magmoms": np.asarray(calc.results["magmoms"]).tolist(),
            "atom_fea": np.asarray(
                model.predict_structure(
                    AseAtomsAdaptor.get_structure(atoms), return_atom_feas=True
                )["atom_fea"]
            ).tolist(),
        }
    return values


def main() -> None:
    from chgnet.model import CHGNet

    warnings.simplefilter("ignore")
    atoms_by_name = structures()
    record = {
        "versions": {
            "python": sys.version.split()[0],
            "chgnet": version("chgnet"),
            "torch": version("torch"),
            "numpy": version("numpy"),
            "ase": version("ase"),
        },
        "structures": {n: as_dict(a) for n, a in atoms_by_name.items()},
        "checkpoints": {},
        "values": {},
    }
    for name in MODELS:
        model = CHGNet.load(model_name=name, use_device="cpu", verbose=False)
        record["checkpoints"][name] = checkpoint(name, model)
        record["values"][name] = evaluate(model, atoms_by_name)
        print(f"recorded {name}", file=sys.stderr)
    target = HERE / "chgnet_values.json"
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {target}", file=sys.stderr)


if __name__ == "__main__":
    main()

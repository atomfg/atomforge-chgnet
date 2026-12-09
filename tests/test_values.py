"""atomforge's CHGNet against chgnet's own, computed outside atomforge by
chgnet_values.py: the checkpoints the plugin loads, the elements they cover,
and the numbers of each pretrained model.

    uv run pytest tests/test_values.py
    uv run pytest --atomforge-runtime tests/test_values.py
"""

import json
from pathlib import Path

import numpy as np
import pytest
from atomforge_core.elements import KNOWN_SYMBOLS, symbol
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_chgnet.definitions import (
    CHECKPOINTS,
    CHGNET_VERSION,
    chgnet_variant_info,
)
from atomforge_chgnet.spec import CHGNet, CHGNetModel

VALUES = json.loads((Path(__file__).parent / "chgnet_values.json").read_text())
RECORDED = VALUES["checkpoints"]

# Same model, same float32 route (CHGNetCalculator and the plugin both call
# predict_graph): what remains is summation order between runs and machines.
# Stress: x86 CI differed from the arm64 recording by 1.1e-6 eV/Å³ (0.2 MPa)
# for 0.2.0 on bcc Fe.
TOLERANCES = {
    "energy_per_atom": 1e-5,
    "forces": 1e-4,
    "stress": 5e-6,
    "magmoms": 1e-4,
    "atom_fea": 1e-4,
}

ALL = frozenset(
    {
        Property.ENERGY,
        Property.FORCES,
        Property.STRESS,
        Property.ENERGIES,
        Property.MAGMOMS,
    }
)


# The checkpoints


def test_the_recorded_checkpoints_are_the_models_the_spec_offers():
    assert set(RECORDED) == set(CHGNetModel.__args__) == set(CHECKPOINTS)


def test_the_recording_used_the_pinned_chgnet():
    assert VALUES["versions"]["chgnet"] == CHGNET_VERSION


@pytest.mark.parametrize("model", CHGNetModel.__args__)
def test_each_variant_names_its_bundled_checkpoint(model):
    info = chgnet_variant_info(CHGNet(model=model))

    assert RECORDED[model]["file"] == CHECKPOINTS[model]
    assert info.checkpoint.startswith(CHECKPOINTS[model])


@pytest.mark.parametrize("model", CHGNetModel.__args__)
def test_each_variant_declares_the_elements_of_its_checkpoint(model):
    numbers = RECORDED[model]["atomic_numbers"]
    elements = chgnet_variant_info(CHGNet(model=model)).elements

    assert elements == frozenset(symbol(z) for z in numbers)
    assert elements <= KNOWN_SYMBOLS


def test_only_fully_periodic_structures_are_declared():
    for spec in CHGNet.variants():
        assert chgnet_variant_info(spec).periodicity == {"periodic"}


# The numbers


def cpu() -> ExecutionResources:
    return ExecutionResources(accelerator="cpu", precision="f32", strict=True)


def structure_of(name: str) -> StructureData:
    return StructureData(**VALUES["structures"][name])


def single_point(backend, spec, structure, properties=ALL):
    from atomforge_builtins.task.single_point import SinglePoint

    task = SinglePoint(structure=structure, properties=frozenset(properties))
    return backend.execute(task, model=spec, exec_resources=cpu())


def voigt(stress) -> list[float]:
    s = np.asarray(stress)
    return [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]


def close(actual, expected, key):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=TOLERANCES[key])


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("structure", list(VALUES["structures"]))
@pytest.mark.parametrize("model", list(VALUES["values"]))
def test_matches_chgnet_calculator(atomforge_backend, model, structure):
    expected = VALUES["values"][model][structure]
    result = single_point(
        atomforge_backend, CHGNet(model=model), structure_of(structure)
    )

    n_atoms = len(result.forces)
    assert abs(result.energy - expected["energy"]) / n_atoms <= 1e-5
    close(result.energies, expected["energies"], "energy_per_atom")
    close(result.forces, expected["forces"], "forces")
    close(voigt(result.stress), expected["stress"], "stress")
    close(result.magmoms, expected["magmoms"], "magmoms")
    # The per-atom energies sum to the energy, to float32 rounding.
    assert abs(sum(result.energies) - result.energy) <= 1e-4


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize(
    "properties",
    [
        {Property.ENERGY, Property.MAGMOMS},
        {Property.FORCES, Property.MAGMOMS},
        {Property.STRESS},
        {Property.ENERGIES},
    ],
    ids=lambda p: "+".join(sorted(x.value for x in p)),
)
def test_any_combination_of_properties_runs(atomforge_backend, properties):
    """chgnet takes only some task strings (e, ef, em, efs, efsm); forces with
    magnetic moments once asked for "efm", which it rejects."""
    expected = VALUES["values"]["0.3.0"]["Fe-bcc"]
    result = single_point(
        atomforge_backend, CHGNet(), structure_of("Fe-bcc"), properties
    )

    if Property.MAGMOMS in properties:
        close(result.magmoms, expected["magmoms"], "magmoms")
    if Property.FORCES in properties:
        close(result.forces, expected["forces"], "forces")
    if Property.STRESS in properties:
        close(voigt(result.stress), expected["stress"], "stress")


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("structure", list(VALUES["structures"]))
def test_atomic_descriptor_is_chgnets_atom_features(atomforge_backend, structure):
    """The task override runs on the worker, where atomforge-builtins comes
    with the task's distribution: the plugin does not depend on it."""
    from atomforge_builtins.task.atomic_descriptor.spec import AtomicDescriptor

    task = AtomicDescriptor(structure=structure_of(structure))
    result = atomforge_backend.execute(task, model=CHGNet(), exec_resources=cpu())

    close(
        result.descriptor, VALUES["values"]["0.3.0"][structure]["atom_fea"], "atom_fea"
    )


# Inputs the model cannot take


def isolated() -> StructureData:
    return StructureData(
        numbers=[8, 1, 1],
        positions=[[0, 0, 0], [0.76, 0.59, 0], [-0.76, 0.59, 0]],
        cell=[[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        pbc=[False, False, False],
    )


def slab() -> StructureData:
    s = structure_of("Si-rattled")
    return s.model_copy(update={"pbc": [True, True, False]})


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("structure", [isolated, slab], ids=["isolated", "slab"])
def test_a_structure_not_periodic_in_all_directions_is_rejected(
    atomforge_backend, structure
):
    with pytest.raises(Exception, match="boundary conditions"):
        single_point(atomforge_backend, CHGNet(), structure(), {Property.ENERGY})


@pytest.mark.atomforge_runtime
def test_an_element_beyond_plutonium_is_rejected(atomforge_backend):
    am = StructureData(
        numbers=[95],
        positions=[[0, 0, 0]],
        cell=[[0, 2.45, 2.45], [2.45, 0, 2.45], [2.45, 2.45, 0]],
        pbc=[True, True, True],
    )
    with pytest.raises(Exception, match="not supported"):
        single_point(atomforge_backend, CHGNet(), am, {Property.ENERGY})

from pathlib import Path

from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import (
    ModelManifestCase,
    ModelPluginContract,
    structures,
)
from packaging.specifiers import SpecifierSet

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

from atomforge_chgnet.manifest import chgnet_manifest
from atomforge_chgnet.spec import CHGNet

RUNTIME_RESOURCES = ExecutionResources(accelerator="cpu", precision="f32")


def chgnet_spec_factory(model_cls):
    return model_cls()


class TestCHGNetManifest(ModelPluginContract):
    manifest_case = ModelManifestCase(
        manifest=chgnet_manifest,
        entry_point_name="chgnet",
        entry_point_package="atomforge-chgnet",
        pyproject_path=PYPROJECT,
        expected_entry_point_target=("atomforge_chgnet.manifest:chgnet_manifest"),
        model_spec_factory=chgnet_spec_factory,
        # CHGNet takes only fully periodic structures.
        runtime_structure=structures.periodic_bulk(),
        runtime_exec_resources=RUNTIME_RESOURCES,
    )


def test_chgnet_profile_constraints():
    factory = chgnet_manifest.environment_factory_cls.load_symbol()()

    tested = factory(CHGNet(environment_profile="tested"))
    latest = factory(CHGNet(environment_profile="latest"))

    assert tested.python == "==3.12.*"
    assert frozenset(tested.requirements) == frozenset(
        ("chgnet==0.4.2", "ase==3.29.0", "torch==2.14.0")
    )
    assert SpecifierSet(latest.python) == SpecifierSet(">=3.12,<3.13")
    assert frozenset(latest.requirements) == frozenset(
        ("chgnet>=0.4.2", "ase>=3.29.0", "torch>=2.14.0")
    )

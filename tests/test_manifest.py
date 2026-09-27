from pathlib import Path
import sys

from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import (
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelManifestCase,
    ModelManifestContract,
    ModelManifestSymbolContract,
    ModelRegistryContract,
    ModelSinglePointRuntimeContract,
    ModelSpecContract,
)

PLUGIN_SRC = Path(__file__).resolve().parents[1] / "src"
PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

if str(PLUGIN_SRC) not in sys.path:
    sys.path.insert(0, str(PLUGIN_SRC))

from atomforge_chgnet.manifest import chgnet_manifest  # noqa: E402
from atomforge_chgnet.spec import CHGNet  # noqa: E402

RUNTIME_RESOURCES = ExecutionResources(accelerator="cpu", precision="f32")


def chgnet_spec_factory(model_cls):
    return model_cls()


class TestCHGNetManifest(
    ModelManifestContract,
    ModelManifestSymbolContract,
    ModelSpecContract,
    ModelRegistryContract,
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelSinglePointRuntimeContract,
):
    manifest_case = ModelManifestCase(
        manifest=chgnet_manifest,
        entry_point_name="chgnet",
        entry_point_package="atomforge-chgnet",
        pyproject_path=PYPROJECT,
        expected_entry_point_target=("atomforge_chgnet.manifest:chgnet_manifest"),
        model_spec_factory=chgnet_spec_factory,
        runtime_exec_resources=RUNTIME_RESOURCES,
    )


def chgnet_latest_spec_factory(model_cls):
    return model_cls(environment_profile="latest")


class TestCHGNetLatestProfile(
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelSinglePointRuntimeContract,
):
    manifest_case = ModelManifestCase(
        manifest=chgnet_manifest,
        entry_point_name="chgnet",
        entry_point_package="atomforge-chgnet",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_chgnet.manifest:chgnet_manifest",
        model_spec_factory=chgnet_latest_spec_factory,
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
    assert latest.python == ">=3.12"
    assert frozenset(latest.requirements) == frozenset(
        ("chgnet>=0.4.2", "ase>=3.29.0", "torch>=2.14.0")
    )

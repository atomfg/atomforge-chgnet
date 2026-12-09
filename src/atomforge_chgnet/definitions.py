from atomforge_core.elements import symbol
from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "chgnet"

CHGNET_VERSION = "0.4.2"

CHGNetSupportedProperties = frozenset(
    {
        Property.ENERGY,
        Property.FORCES,
        Property.ENERGIES,
        Property.MAGMOMS,
        Property.STRESS,
    }
)

# CHGNet runs in float32 on every device (its weights and graphs are float32;
# it has no float64 path).
CHGNetResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda", "mps"],
    precision={"cpu": ["f32"], "cuda": ["f32"], "mps": ["f32"]},
)

CHGNetMetadata = ModelMetadata(
    id=model_kind,
    name="CHGNet",
    method_family="mlip",
    references=(
        Reference(
            label="GitHub Repository",
            url="https://github.com/CederGroupHub/chgnet",
            kind="repo",
        ),
        Reference(
            label="Paper",
            url="https://www.nature.com/articles/s42256-023-00716-3",
            kind="paper",
        ),
        Reference(
            label="Paper (r2SCAN model)",
            url="https://doi.org/10.1038/s41524-025-01796-y",
            kind="paper",
        ),
    ),
)

# The checkpoints chgnet bundles, by the model_name CHGNet.load takes.
CHECKPOINTS = {
    "0.3.0": "chgnet_0.3.0_e29f68s314m37.pth.tar",
    "0.2.0": "chgnet_0.2.0_e30f77s348m32.pth.tar",
    "r2scan": "chgnet_r2scan_transfer_learning_e15f36s161m23.pth.tar",
}

_DESCRIPTIONS = {
    "0.3.0": "CHGNet v0.3.0, the current MPtrj model.",
    "0.2.0": "CHGNet v0.2.0, the earlier MPtrj model, kept for compatibility.",
    "r2scan": "CHGNet v0.3.0 transfer-learned to MP-r2SCAN.",
}

_TRAINING = {
    "0.3.0": (("MPtrj",), "PBE/PBE+U"),
    "0.2.0": (("MPtrj",), "PBE/PBE+U"),
    "r2scan": (("MPtrj", "MP-r2SCAN"), "r2SCAN"),
}

# The atom embedding has one row per element, H to Pu.
ELEMENTS = frozenset(symbol(z) for z in range(1, 95))


def chgnet_variant_info(spec) -> VariantInfo:
    training_data, level_of_theory = _TRAINING[spec.model]
    return VariantInfo(
        description=_DESCRIPTIONS[spec.model],
        training_data=training_data,
        level_of_theory=level_of_theory,
        checkpoint=f"{CHECKPOINTS[spec.model]} (bundled in chgnet {CHGNET_VERSION})",
        elements=ELEMENTS,
        # CHGNet builds a pymatgen Structure, which is periodic in every
        # direction: it cannot take an isolated or a slab geometry.
        periodicity=frozenset({"periodic"}),
    )

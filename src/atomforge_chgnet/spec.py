from typing import Annotated, Literal

from atomforge_core.model.spec import ModelSpec, Variant
from pydantic import Field

from atomforge_chgnet.definitions import model_kind

CHGNetModel = Literal["0.3.0", "0.2.0", "r2scan"]


class CHGNet(ModelSpec):
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["chgnet"] = model_kind
    model: Annotated[CHGNetModel, Variant] = Field(
        default="0.3.0",
        description=(
            "The pretrained model, by the name CHGNet.load takes: '0.3.0' "
            "(MPtrj), '0.2.0' (MPtrj, earlier) or 'r2scan' (MP-r2SCAN)."
        ),
    )

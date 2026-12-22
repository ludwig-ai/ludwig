"""Schema for the ``tabpfn_v2`` combiner, a linear projection that does not use TabPFN."""

from __future__ import annotations

from ludwig.api_annotations import DeveloperAPI
from ludwig.schema import utils as schema_utils
from ludwig.schema.combiners.base import BaseCombinerConfig
from ludwig.schema.combiners.utils import register_combiner_config


@DeveloperAPI
@register_combiner_config("tabpfn_v2")
class TabPFNV2CombinerConfig(BaseCombinerConfig):
    """Linear projection of the concatenated encoder outputs.

    Despite its name, this combiner does not load or run the TabPFN foundation model. The name and the TabPFN-specific
    parameters are kept only so that existing configs remain valid. Prefer ``concat`` or ``ft_transformer``.
    """

    type: str = schema_utils.ProtectedString(
        "tabpfn_v2",
        description=(
            "Linear projection of the concatenated encoder outputs. Despite its name it does not run TabPFN; it is "
            "kept for backward compatibility."
        ),
    )

    output_size: int = schema_utils.PositiveInteger(
        default=128,
        description="Output width of the linear projection.",
    )

    tabpfn_hidden_size: int = schema_utils.PositiveInteger(
        default=512,
        description="Has no effect. Accepted for backward compatibility.",
    )

    n_estimators: int = schema_utils.PositiveInteger(
        default=4,
        description="Has no effect. Accepted for backward compatibility.",
    )

    device: str = schema_utils.StringOptions(
        options=["auto", "cpu", "cuda"],
        default="auto",
        allow_none=False,
        description="Has no effect. Accepted for backward compatibility.",
    )

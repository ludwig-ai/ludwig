"""``tabpfn_v2`` combiner: a learnable linear projection, NOT the TabPFN foundation model.

The name is historical. The combiner concatenates the per-feature encoder outputs and applies one linear layer. It
never loads, calls or fine-tunes TabPFN: TabPFN's public API is scikit-learn style (``fit`` / ``predict`` on numpy
arrays) and cannot be placed in the gradient path of an ECD model.

The config name is kept so that existing configs and saved models keep working. New configs should use ``concat``
(which also offers a stack of fully connected layers) or an attention combiner such as ``ft_transformer``.
"""

from __future__ import annotations

import logging

import torch

from ludwig.api_annotations import DeveloperAPI
from ludwig.combiners.combiners import Combiner, register_combiner
from ludwig.schema.combiners.tabpfn_v2 import TabPFNV2CombinerConfig

logger = logging.getLogger(__name__)


@register_combiner(TabPFNV2CombinerConfig)
@DeveloperAPI
class TabPFNV2Combiner(Combiner):
    """Concatenates the encoder outputs and projects them linearly to ``output_size``.

    Despite its name it does not use TabPFN; selecting it logs a warning that says so. ``tabpfn_hidden_size``,
    ``n_estimators`` and ``device`` are accepted for backward compatibility and have no effect.

    Args:
        input_features: Input features of the model, as passed to every combiner.
        config: Combiner config. Only ``output_size`` is used.

    Example:
        >>> combiner = TabPFNV2Combiner(config=TabPFNV2CombinerConfig(output_size=8))
        >>> combiner({"a": {"encoder_output": torch.ones(4, 3)}})["combiner_output"].shape
        torch.Size([4, 8])
    """

    def __init__(
        self,
        input_features: dict | None = None,
        config: TabPFNV2CombinerConfig | None = None,
        **kwargs,
    ) -> None:
        super().__init__(input_features)
        if config is None:
            config = TabPFNV2CombinerConfig()
        self.config = config
        self.name = "TabPFNV2Combiner"

        logger.warning(
            "The `tabpfn_v2` combiner does not run TabPFN: it is a single linear projection of the concatenated "
            "encoder outputs, and `tabpfn_hidden_size`, `n_estimators` and `device` have no effect. Do not expect "
            "TabPFN's accuracy from it. Consider the `concat` or `ft_transformer` combiner instead."
        )

        self.output_size = config.output_size
        # Models can only be saved, loaded and optimized when their sizes are known, so the lazy layer is just for
        # combiners created without input features, e.g. for schema inspection.
        if input_features:
            self.projection = torch.nn.Linear(self.concatenated_shape[-1], config.output_size)
        else:
            self.projection = torch.nn.LazyLinear(config.output_size)

    @property
    def output_shape(self) -> torch.Size:
        return torch.Size([self.output_size])

    def forward(self, inputs: dict[str, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        encoder_outputs = [feat["encoder_output"] for feat in inputs.values()]
        if not encoder_outputs:
            raise RuntimeError("TabPFNV2Combiner received no input features.")
        hidden = torch.cat(encoder_outputs, dim=-1)
        return {"combiner_output": self.projection(hidden)}

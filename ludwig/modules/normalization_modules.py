import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, BatchNorm2d, LayerNorm, Module
from torch.nn.modules.batchnorm import _BatchNorm

from ludwig.utils.torch_utils import LudwigModule


def _normalize_with_running_statistics(batch_norm: _BatchNorm, inputs: torch.Tensor) -> torch.Tensor:
    """Normalizes `inputs` with the running statistics of `batch_norm`, as in eval mode, without updating them.

    The weight and the bias still take part, so they get gradients: distributed data parallel training needs gradients
    of all parameters in each step.
    """
    num_features = inputs.shape[1]
    running_mean = batch_norm.running_mean
    running_var = batch_norm.running_var
    if running_mean is None:  # track_running_stats=False: only the weight and the bias can be applied
        running_mean = inputs.new_zeros(num_features)
        running_var = inputs.new_ones(num_features)
    return F.batch_norm(
        inputs, running_mean, running_var, batch_norm.weight, batch_norm.bias, training=False, eps=batch_norm.eps
    )


class _AnyBatchMixin:
    """Normalizes a batch that has one value per channel with the running statistics in training.

    The variance of such a batch is not defined, so PyTorch raises an error for it in training
    (https://github.com/pytorch/pytorch/issues/4534). This is a batch of one example of shape [1, C], but not of
    shape [1, C, L] or [1, C, H, W] with more than one position.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training and input.numel() == input.shape[1]:
            return _normalize_with_running_statistics(self, input)
        return super().forward(input)


class BatchNorm1dForAnyBatch(_AnyBatchMixin, BatchNorm1d):
    """BatchNorm1d that also works in training for a batch of one example.

    Example:
        >>> BatchNorm1dForAnyBatch(4).train()(torch.ones(1, 4)).shape
        torch.Size([1, 4])
    """


class BatchNorm2dForAnyBatch(_AnyBatchMixin, BatchNorm2d):
    """BatchNorm2d that also works in training for a batch of one example of one pixel.

    Example:
        >>> BatchNorm2dForAnyBatch(4).train()(torch.ones(1, 4, 1, 1)).shape
        torch.Size([1, 4, 1, 1])
    """


# implementation adapted from https://github.com/dreamquark-ai/tabnet
class GhostBatchNormalization(LudwigModule):
    def __init__(
        self, num_features: int, momentum: float = 0.05, epsilon: float = 1e-3, virtual_batch_size: int | None = 128
    ):
        super().__init__()
        self.num_features = num_features
        self.virtual_batch_size = virtual_batch_size
        self.bn = BatchNorm1dForAnyBatch(num_features, momentum=momentum, eps=epsilon)

    def forward(self, inputs):
        if self.training and self.virtual_batch_size:
            splits = inputs.chunk(int(np.ceil(inputs.shape[0] / self.virtual_batch_size)), 0)
            return torch.cat([self.bn(split) for split in splits], 0)
        return self.bn(inputs)

    @property
    def moving_mean(self) -> torch.Tensor:
        return self.bn.running_mean

    @property
    def moving_variance(self) -> torch.Tensor:
        return self.bn.running_var

    @property
    def output_shape(self) -> torch.Size:
        return torch.Size([self.num_features])

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.num_features])


norm_registry = {
    "batch_1d": BatchNorm1dForAnyBatch,
    "batch_2d": BatchNorm2dForAnyBatch,
    "layer": LayerNorm,
    "ghost": GhostBatchNormalization,
}


def create_norm_layer(norm: str, input_rank: int, num_features: int, **norm_params) -> Module:
    if norm == "batch":
        # We use a different batch norm depending on the input_rank.
        # TODO(travis): consider moving this behind a general BatchNorm interface to avoid this kludge.
        if input_rank not in {2, 3}:
            raise ValueError(f"`input_rank` parameter expected to be either 2 or 3, but found {input_rank}.")
        norm = f"{norm}_{input_rank - 1}d"

    norm_cls = norm_registry.get(norm)
    if norm_cls is None:
        raise ValueError(
            f"Unsupported value for `norm` param: {norm}. Supported values are: {list(norm_registry.keys())}"
        )

    return norm_cls(num_features, **norm_params)

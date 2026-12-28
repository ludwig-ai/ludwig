# Copyright (c) 2023 Predibase, Inc., 2019 Uber Technologies, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import math

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch.nn import HuberLoss as _HuberLoss
from torch.nn import L1Loss
from torch.nn import MSELoss as _MSELoss
from torchmetrics.functional import mean_absolute_percentage_error

import ludwig.utils.loss_utils as utils
from ludwig.constants import IGNORE_INDEX_TOKEN_ID, LOGITS
from ludwig.modules.loss_implementations.corn import corn_loss
from ludwig.schema.features.loss.loss import (
    BaseLossConfig,
    BWCEWLossConfig,
    CORNLossConfig,
    DeepSADLossConfig,
    DeepSVDDLossConfig,
    DiceLossConfig,
    DROCCLossConfig,
    Entmax15LossConfig,
    EntropicOpenSetLossConfig,
    FocalLossConfig,
    HuberLossConfig,
    LovaszSoftmaxLossConfig,
    MAELossConfig,
    MAPELossConfig,
    MSELossConfig,
    NextTokenSoftmaxCrossEntropyLossConfig,
    NTXentLossConfig,
    ObjectosphereLossConfig,
    PolyLossConfig,
    RMSELossConfig,
    RMSPELossConfig,
    SequenceSoftmaxCrossEntropyLossConfig,
    SigmoidCrossEntropyLossConfig,
    SoftmaxCrossEntropyLossConfig,
    SparsemaxLossConfig,
)
from ludwig.utils import strings_utils
from ludwig.utils.entmax.losses import Entmax15Loss as _Entmax15Loss
from ludwig.utils.entmax.losses import SparsemaxLoss as _SparsemaxLoss
from ludwig.utils.registry import Registry

# used for Laplace smoothing for candidate samplers
EPSILON = 1.0e-10

loss_impl_registry = Registry[type[nn.Module]]()


def register_loss(config_cls: type[BaseLossConfig]):
    def wrap(cls: type[nn.Module]):
        loss_impl_registry[config_cls] = cls
        return cls

    return wrap


def create_loss(config: BaseLossConfig) -> nn.Module:
    return loss_impl_registry[type(config)](config)


class LossMixin:
    """What every loss has besides ``forward``."""

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor | int:
        """Returns the total weight of what the loss of a batch is the mean of: by default, its number of examples.

        Evaluation weighs the loss of each batch with it, so that the loss of a dataset does not depend on the batch size.

        Args:
            preds: The input of the loss.
            target: The targets of the batch.

        Example:
            >>> MSELoss(MSELossConfig()).get_weight(torch.zeros(4), torch.zeros(4))
            4
        """
        return target.shape[0] if target.ndim else 1


class LogitsInputsMixin(LossMixin):
    @classmethod
    def get_loss_inputs(cls):
        """Maps loss to the desired predicted input type."""
        return LOGITS


@register_loss(MSELossConfig)
class MSELoss(_MSELoss, LogitsInputsMixin):
    """Mean squared error."""

    def __init__(self, config: MSELossConfig):
        super().__init__()


@register_loss(MAELossConfig)
class MAELoss(L1Loss, LogitsInputsMixin):
    """Mean absolute error."""

    def __init__(self, config: MAELossConfig):
        super().__init__()


@register_loss(MAPELossConfig)
class MAPELoss(nn.Module, LogitsInputsMixin):
    """Mean absolute error."""

    def __init__(self, config: MAPELossConfig):
        super().__init__()

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        return mean_absolute_percentage_error(preds, target)


@register_loss(RMSELossConfig)
class RMSELoss(nn.Module, LogitsInputsMixin):
    """Root mean square error."""

    def __init__(self, config: RMSELossConfig):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        return torch.sqrt(self.mse(preds, target))


@register_loss(RMSPELossConfig)
class RMSPELoss(nn.Module, LogitsInputsMixin):
    """Root mean square percentage error."""

    def __init__(self, config: RMSPELossConfig):
        super().__init__()

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        loss = utils.rmspe_loss(target, preds)
        return loss


class CrossEntropyOptions(nn.Module):
    """Cross entropy with the options of the softmax losses for noisy labels and similar classes.

    Args:
        config: Config of a softmax loss.

    Example:
        >>> options = CrossEntropyOptions(SoftmaxCrossEntropyLossConfig(confidence_penalty=0.1))
        >>> loss = options(torch.randn(8, 3), torch.randint(0, 3, (8,)))
    """

    def __init__(self, config: SoftmaxCrossEntropyLossConfig | SequenceSoftmaxCrossEntropyLossConfig):
        super().__init__()
        self.robust_lambda = config.robust_lambda
        self.confidence_penalty = config.confidence_penalty
        target_distributions = None
        if config.class_similarities is not None and config.class_similarities_temperature > 0:
            similarities = torch.tensor(config.class_similarities, dtype=torch.float32)
            target_distributions = torch.softmax(similarities / config.class_similarities_temperature, dim=-1)
        # Not persistent, so that models that were trained when the similarities were ignored can still be loaded.
        self.register_buffer("target_distributions", target_distributions, persistent=False)

    @property
    def is_used(self) -> bool:
        """Whether any of the options differs from plain cross entropy."""
        return self.robust_lambda > 0 or self.confidence_penalty > 0 or self.target_distributions is not None

    def forward(self, preds: Tensor, target: Tensor, weight: Tensor | None = None) -> Tensor:
        """
        Params:
            preds: Float tensor [N, C] of class logits.
            target: Integer tensor [N] of class indices, or float tensor [N, C] of class probabilities.
            weight: Optional float tensor [C] of class weights.
        """
        if self.target_distributions is not None:
            target_distributions = self.target_distributions.to(preds.dtype)
            is_class_index = target.dim() == 1
            target = target_distributions[target] if is_class_index else target.to(preds.dtype) @ target_distributions
        loss = F.cross_entropy(preds, target, weight=weight)
        num_classes = preds.size(-1)
        if self.robust_lambda > 0:
            loss = (1 - self.robust_lambda) * loss + self.robust_lambda / num_classes
        if self.confidence_penalty > 0:
            probabilities = torch.softmax(preds.float(), dim=-1)
            loss = loss + self.confidence_penalty * utils.mean_confidence_penalty(probabilities, num_classes)
        return loss


def get_padding_id(config: BaseLossConfig) -> int:
    """Returns the id that pads the target sequences of a loss that compares tokens.

    Models saved before the loss config had the padding id pad with the one of Ludwig's own vocabularies.

    Example:
        >>> get_padding_id(SparsemaxLossConfig(padding_id=0))
        0
    """
    padding_id = getattr(config, "padding_id", None)
    return strings_utils.SpecialSymbol.PADDING.value if padding_id is None else padding_id


def is_target_token(target: Tensor, padding_id: int) -> Tensor:
    """Returns which tokens of target sequences count: neither padding nor masked.

    LLMs mark the tokens that are not part of the targets with ``IGNORE_INDEX_TOKEN_ID``, which is their padding id.
    Other models pad the targets with the padding id of their vocabulary.

    Args:
        target: Integer tensor [B, S].
        padding_id: The id that pads the sequences.

    Example:
        >>> is_target_token(torch.tensor([[5, 7, 2, 2]]), padding_id=2)
        tensor([[ True,  True, False, False]])
    """
    return (target != padding_id) & (target != IGNORE_INDEX_TOKEN_ID)


def is_first_occurrence(target: Tensor) -> Tensor:
    """Returns which elements of each sequence are not a repetition of an earlier element.

    Args:
        target: Integer tensor [B, S].

    Example:
        >>> is_first_occurrence(torch.tensor([[5, 7, 5]]))
        tensor([[ True,  True, False]])
    """
    sorted_target, positions = torch.sort(target, dim=1, stable=True)
    is_first = torch.ones_like(target, dtype=torch.bool)
    is_first[:, 1:] = sorted_target[:, 1:] != sorted_target[:, :-1]
    return torch.zeros_like(is_first).scatter(1, positions, is_first)


@register_loss(BWCEWLossConfig)
class BWCEWLoss(nn.Module, LogitsInputsMixin):
    """Binary weighted cross entropy loss."""

    def __init__(self, config: BWCEWLossConfig):
        super().__init__()
        if config.positive_class_weight:
            self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.Tensor([config.positive_class_weight]))
        else:
            self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=config.positive_class_weight)
        self.robust_lambda = config.robust_lambda
        self.confidence_penalty = config.confidence_penalty

    def forward(self, preds: torch.Tensor, target: torch.Tensor):
        train_loss = self.loss_fn(preds, target.float())
        # robust lambda
        if self.robust_lambda > 0:
            train_loss = (1 - self.robust_lambda) * train_loss + self.robust_lambda / 2

        train_mean_loss = torch.mean(train_loss)

        # confidence penalty
        if self.confidence_penalty > 0:
            probabilities = torch.sigmoid(preds)
            probabilities = torch.stack([1 - probabilities, probabilities], dim=-1)
            mean_penalty = utils.mean_confidence_penalty(probabilities, 2)
            train_mean_loss += self.confidence_penalty * mean_penalty

        return train_mean_loss


@register_loss(SoftmaxCrossEntropyLossConfig)
class SoftmaxCrossEntropyLoss(nn.Module, LogitsInputsMixin):
    def __init__(self, config: SoftmaxCrossEntropyLossConfig):
        """
        Params:
            config: Loss configuration, including optional class weights.
        """
        super().__init__()
        if config.class_weights:
            self.loss_fn = nn.CrossEntropyLoss(weight=torch.Tensor(config.class_weights))
        else:
            self.loss_fn = nn.CrossEntropyLoss()
        self.options = CrossEntropyOptions(config)

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """
        Params:
            preds: Tensor of shape [batch x num_classes]
                          or shape [batch x num_classes x H x W]
            target: Tensor of shape [batch], where each element is integral
                between 0 and num_classes.
                           or shape [batch x H x W], where each element is integral
                between 0 and num_classes.
        """
        if len(target.shape) == 1 or len(target.shape) == 3:
            # Assumes we are providing the target as a single class, rather than a distribution
            # The target shape can be a 3D tensor [batch x H x W], for image segmentation
            target = target.long()
        if not self.options.is_used:
            return self.loss_fn(preds, target)
        if len(target.shape) == 3:
            preds, target = preds.movedim(1, -1).flatten(0, -2), target.flatten()
        return self.options(preds, target, self.loss_fn.weight)

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor | int:
        """With class weights, the loss is the mean weighted by the class of each target, unless the targets are
        distributions."""
        if self.loss_fn.weight is None or target.is_floating_point():
            return super().get_weight(preds, target)
        return self.loss_fn.weight.to(target.device)[target.long()].sum()


@register_loss(SequenceSoftmaxCrossEntropyLossConfig)
class SequenceSoftmaxCrossEntropyLoss(nn.Module, LogitsInputsMixin):
    def __init__(self, config: SequenceSoftmaxCrossEntropyLossConfig):
        """
        Params:
            config: Loss configuration, including optional class weights.
        """
        super().__init__()
        weight = torch.Tensor(config.class_weights) if config.class_weights else None
        self.loss_fn = nn.CrossEntropyLoss(weight=weight)
        self.options = CrossEntropyOptions(config)
        self.unique = config.unique
        self.padding_id = get_padding_id(config)

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """
        Params:
            preds: Tensor of shape [batch x sequence_length x vocab_size]
            target: Tensor of shape [batch x sequence_length], where each element is integral between 0 and vocab_size.
        """
        preds, target = preds.reshape(-1, preds.size(-1)), self.mask_target(target).reshape(-1)
        is_target = target != IGNORE_INDEX_TOKEN_ID
        if self.options.is_used and is_target.any():
            return self.options(preds[is_target], target[is_target], self.loss_fn.weight)
        return F.cross_entropy(preds, target, weight=self.loss_fn.weight, ignore_index=IGNORE_INDEX_TOKEN_ID)

    def mask_target(self, target: Tensor) -> Tensor:
        """Returns the target with `IGNORE_INDEX_TOKEN_ID` in place of the tokens that do not count."""
        target = target.long()
        target = target.masked_fill(~is_target_token(target, self.padding_id), IGNORE_INDEX_TOKEN_ID)
        if self.unique and target.dim() == 2:
            target = target.masked_fill(~is_first_occurrence(target), IGNORE_INDEX_TOKEN_ID)
        return target

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        """Returns the number of tokens that the loss is the mean of, or the sum of their class weights."""
        target = self.mask_target(target)
        is_target = target != IGNORE_INDEX_TOKEN_ID
        if self.loss_fn.weight is None:
            return is_target.sum()
        return self.loss_fn.weight.to(target.device)[target[is_target]].sum()


class TokenLoss(nn.Module, LogitsInputsMixin):
    """Base class of losses that compare classes, of whole examples or of each token of a sequence."""

    def __init__(self, config: SparsemaxLossConfig | Entmax15LossConfig):
        super().__init__()
        self.padding_id = get_padding_id(config)

    def is_target(self, target: Tensor) -> Tensor:
        """Returns which elements count: all classes of examples, but not the padding of sequences."""
        if target.dim() == 1:
            return torch.ones_like(target, dtype=torch.bool)
        return is_target_token(target, self.padding_id)

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        return self.is_target(target).sum()

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """
        Params:
            preds:  Float tensor [B, C] of class logits, or [B, S, C] for sequences.
            target: Integer tensor [B] of class indices, or [B, S] for sequences.
        """
        is_target = self.is_target(target)
        if not is_target.any():
            return preds.sum() * 0.0
        return self.loss_fn(preds[is_target], target[is_target].long())


@register_loss(NextTokenSoftmaxCrossEntropyLossConfig)
class NextTokenSoftmaxCrossEntropyLoss(SequenceSoftmaxCrossEntropyLoss):
    # Compares the logits of each position with the target of the next one. Other losses need targets that are shifted
    # already if they are used for next token predictions.
    shifts_targets = True

    def __init__(self, config: SequenceSoftmaxCrossEntropyLossConfig):
        super().__init__(config)
        # Only LLMs predict the next token, and they mask the tokens that are not part of the targets.
        self.padding_id = IGNORE_INDEX_TOKEN_ID

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """
        Params:
            preds: Tensor of shape [batch x sequence_length x vocab_size]
            target: Tensor of shape [batch x sequence_length], where each element is integral between 0 and vocab_size.

        Reference implementation:
        https://github.com/huggingface/transformers/blob/v4.29.1/src/transformers/models/bert/modeling_bert.py#LL1253C1-L1260C1 # noqa
        """
        # The logits at position i are for the token at position i + 1. There is no target for those of the last one.
        return super().forward(preds[:, :-1, :], target[:, 1:])

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        return super().get_weight(preds, target[:, 1:])


@register_loss(SigmoidCrossEntropyLossConfig)
class SigmoidCrossEntropyLoss(nn.Module, LogitsInputsMixin):
    def __init__(self, config: SigmoidCrossEntropyLossConfig):
        """
        Params:
            config: Loss configuration, including optional class weights.
        """
        super().__init__()
        if config.class_weights:
            self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.Tensor(config.class_weights))
        else:
            self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        if preds.ndim != 2:
            raise RuntimeError("SigmoidCrossEntropyLoss currently only supported for 2D tensors.")

        return self.loss_fn(preds.type(torch.float32), target.type(torch.float32))


@register_loss(HuberLossConfig)
class HuberLoss(_HuberLoss, LogitsInputsMixin):
    """Huber loss."""

    def __init__(self, config: HuberLossConfig):
        super().__init__(delta=config.delta)


@register_loss(CORNLossConfig)
class CORNLoss(nn.Module, LogitsInputsMixin):
    """CORN loss."""

    def __init__(self, config: CORNLossConfig):
        super().__init__()

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        num_classes = preds.shape[1]
        return corn_loss(preds, target, num_classes=num_classes)


class AnomalyScoreInputsMixin(LossMixin):
    """Mixin for anomaly detection losses: consume anomaly_score tensor (not logits)."""

    @classmethod
    def get_loss_inputs(cls):
        from ludwig.constants import ANOMALY_SCORE

        return ANOMALY_SCORE


def is_not_anomaly(target: Tensor) -> Tensor:
    """Returns which examples can be normal: those that are not labeled as anomalies."""
    return target != 1


def _mean_or_zero(values: Tensor) -> Tensor:
    """Returns the mean, or 0 with a gradient if there are no values."""
    return values.mean() if values.numel() else values.sum()


@register_loss(DeepSVDDLossConfig)
class DeepSVDDLoss(nn.Module, AnomalyScoreInputsMixin):
    """Deep SVDD loss, for the examples that are not labeled as anomalies.

    Hard-boundary: L = mean(||z - c||^2)
    Soft-boundary (nu > 0): L = R + (1/nu) * mean(max(0, dist_sq - R)), where R is the (1 - nu)-th quantile of dist_sq.
    This is the value of R for which L is the lowest.

    Reference: Ruff et al., ICML 2018.
    """

    def __init__(self, config: DeepSVDDLossConfig):
        super().__init__()
        self.nu = config.nu

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        dist_sq = preds[is_not_anomaly(target)].float()
        if self.nu == 0 or not dist_sq.numel():
            return _mean_or_zero(dist_sq)
        # At most the share nu of the examples is outside of R. An interpolated quantile is not optimal and would push some
        # examples away from the center. R has a gradient. Otherwise, a batch of one, which is not outside, had none.
        num_inside = len(dist_sq) - math.floor(self.nu * len(dist_sq) + 1e-6)
        R = dist_sq.kthvalue(max(num_inside, 1)).values
        return R + (1.0 / self.nu) * torch.mean(torch.clamp(dist_sq - R, min=0.0))

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        return is_not_anomaly(target).sum()


@register_loss(DeepSADLossConfig)
class DeepSADLoss(nn.Module, AnomalyScoreInputsMixin):
    """Deep SAD loss (semi-supervised).

    Normal/unlabeled (target != 1): L_i = ||z - c||^2
    Labeled anomalies (target == 1): L_i = eta / (||z - c||^2 + eps)

    Reference: Ruff et al., ICLR 2020.
    """

    EPSILON = 1e-6

    def __init__(self, config: DeepSADLossConfig):
        super().__init__()
        self.eta = config.eta

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        dist_sq = preds
        target = target.float()
        is_anomaly = (target == 1).float()
        normal_loss = dist_sq * (1.0 - is_anomaly)
        anomaly_loss = self.eta / (dist_sq + self.EPSILON) * is_anomaly
        return torch.mean(normal_loss + anomaly_loss)


@register_loss(DROCCLossConfig)
class DROCCLoss(nn.Module, AnomalyScoreInputsMixin):
    """DROCC loss: adversarial regularisation to prevent hypersphere collapse.

    This is the part that pulls the examples to the center, except for labeled anomalies. It is also what evaluation
    reports. The part that pushes perturbed examples away needs the layers of the model, see ``AnomalyOutputFeature``.

    Reference: Goyal et al., ICML 2020.
    """

    def __init__(self, config: DROCCLossConfig):
        super().__init__()

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        return _mean_or_zero(preds[is_not_anomaly(target)])

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        return is_not_anomaly(target).sum()


def _as_two_classes(logits: Tensor) -> Tensor:
    """Turns the single logit of binary outputs into the logits of both classes, which have the same probabilities."""
    return torch.stack([torch.zeros_like(logits), logits], dim=-1) if logits.dim() == 1 else logits


def _is_known(logits: Tensor, target: Tensor, background_class: int | None) -> Tensor:
    """Returns which examples are of a known class, and not of the background class."""
    if background_class is None:
        return torch.ones_like(target, dtype=torch.bool)
    if background_class >= logits.shape[-1]:
        raise ValueError(
            f"The `background_class` of the loss is {background_class}, but the output feature only has the classes 0 to "
            f"{logits.shape[-1] - 1}. Look up the index of the class in `str2idx` in training_set_metadata.json."
        )
    return target != background_class


def _get_negative_entropy(logits: Tensor) -> Tensor:
    """Returns sum(p * log(p)) for each example, which is the lowest if all classes have the same probability."""
    log_probabilities = torch.log_softmax(logits, dim=-1)
    return (log_probabilities.exp() * log_probabilities).sum(dim=-1)


@register_loss(EntropicOpenSetLossConfig)
class EntropicOpenSetLoss(nn.Module, LogitsInputsMixin):
    """Entropic Open-Set Loss from Dhamija et al., NeurIPS 2018.

    For known-class samples (target != background_class):
        L = CrossEntropy(logits, target)

    For unknown/background samples (target == background_class):
        L = sum_i( p_i * log(p_i) )   # negative entropy → maximise entropy

    The loss is the mean over all examples. Without a background_class it is the standard cross-entropy.

    Reference: https://arxiv.org/abs/1811.04110
    """

    def __init__(self, config: EntropicOpenSetLossConfig):
        super().__init__()
        self.background_class = config.background_class

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        logits, target = _as_two_classes(preds[LOGITS] if isinstance(preds, dict) else preds), target.long()

        is_known = _is_known(logits, target, self.background_class)
        return torch.where(
            is_known, F.cross_entropy(logits, target, reduction="none"), _get_negative_entropy(logits)
        ).mean()


@register_loss(ObjectosphereLossConfig)
class ObjectosphereLoss(nn.Module, LogitsInputsMixin):
    """Objectosphere Loss from Dhamija et al., NeurIPS 2018.

    For known-class samples:
        L = CrossEntropy(logits, target) + hinge(||logits|| - xi)

    For unknown/background samples:
        L = NegEntropy(logits) + zeta * ||logits||^2

    The hinge term for known samples is max(0, xi - ||z||)^2, pushing logit
    norms above xi. The magnitude term for unknowns pulls norms toward zero,
    so out-of-distribution inputs produce near-uniform, low-magnitude outputs
    that are easy to detect with a simple norm threshold at inference time.

    The loss is the mean over all examples. Without a background_class it is CE + known-class hinge only.

    Reference: https://arxiv.org/abs/1811.04110
    """

    def __init__(self, config: ObjectosphereLossConfig):
        super().__init__()
        self.background_class = config.background_class
        self.xi = config.xi
        self.zeta = config.zeta

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        logits, target = _as_two_classes(preds[LOGITS] if isinstance(preds, dict) else preds), target.long()

        is_known = _is_known(logits, target, self.background_class)
        magnitude = logits.norm(dim=-1)
        known_loss = F.cross_entropy(logits, target, reduction="none") + (self.xi - magnitude).clamp(min=0).square()
        unknown_loss = _get_negative_entropy(logits) + self.zeta * magnitude.square()
        return torch.where(is_known, known_loss, unknown_loss).mean()


@register_loss(FocalLossConfig)
class FocalLoss(nn.Module, LogitsInputsMixin):
    """Focal Loss for classification with class imbalance.

    Applies a modulating factor ``(1 - p_t)^gamma`` to the standard
    cross-entropy loss so that easy examples contribute less to the gradient
    and training is focused on hard, misclassified examples.

    Formula::

        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Supports both binary (scalar logits) and multi-class (logit vectors) inputs.
    For binary inputs, ``alpha_t`` balances positive/negative classes.
    For multi-class inputs, the modulating factor is applied without per-class alpha.

    Reference:
        Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
        https://arxiv.org/abs/1708.02002
    """

    def __init__(self, config: FocalLossConfig):
        super().__init__()
        self.alpha = config.alpha
        self.gamma = config.gamma

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """
        Params:
            preds:  [batch] logits (binary) or [batch x num_classes] logits (multi-class).
            target: [batch] integer class labels (0/1 for binary).
        """
        if preds.ndim == 1:
            # Binary case: compute per-element BCE then reweight with alpha
            bce = F.binary_cross_entropy_with_logits(preds, target.float(), reduction="none")
            p_t = torch.exp(-bce)
            alpha_t = self.alpha * target.float() + (1 - self.alpha) * (1 - target.float())
            focal = alpha_t * (1 - p_t) ** self.gamma * bce
            return focal.mean()
        else:
            # Multi-class case: alpha not applied (symmetric across classes)
            ce = F.cross_entropy(preds, target.long(), reduction="none")
            p_t = torch.exp(-ce)
            focal = (1 - p_t) ** self.gamma * ce
            return focal.mean()


@register_loss(DiceLossConfig)
class DiceLoss(nn.Module, LogitsInputsMixin):
    """Dice Loss for image segmentation.

    Computes one minus the Dice coefficient between predicted soft masks and
    one-hot ground-truth masks.  A ``smooth`` term prevents division by zero
    when both prediction and target are empty.

    Formula::

        Dice = 1 - (2 * sum(p * t) + smooth) / (sum(p) + sum(t) + smooth)

    Inputs are expected as class logits of shape ``[B, C, H, W]`` and integer
    targets of shape ``[B, H, W]``.

    Reference:
        Milletari et al., "V-Net: Fully Convolutional Neural Networks for
        Volumetric Medical Image Segmentation", 3DV 2016.
        https://arxiv.org/abs/1606.04797
    """

    def __init__(self, config: DiceLossConfig):
        super().__init__()
        self.smooth = config.smooth

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """
        Params:
            preds:  Float tensor [B, C, H, W] of class logits.
            target: Long tensor  [B, H, W]    of integer class indices.
        """
        num_classes = preds.shape[1]
        probs = F.softmax(preds, dim=1)  # [B, C, H, W]
        # One-hot encode target: [B, H, W] -> [B, C, H, W]
        target_one_hot = F.one_hot(target.long(), num_classes=num_classes)  # [B, H, W, C]
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()  # [B, C, H, W]
        # Flatten spatial dims for dot-product computation
        probs_flat = probs.contiguous().view(probs.shape[0], num_classes, -1)  # [B, C, N]
        target_flat = target_one_hot.contiguous().view(target_one_hot.shape[0], num_classes, -1)
        intersection = (probs_flat * target_flat).sum(dim=2)  # [B, C]
        union = probs_flat.sum(dim=2) + target_flat.sum(dim=2)  # [B, C]
        dice_coeff = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice_coeff.mean()


@register_loss(LovaszSoftmaxLossConfig)
class LovaszSoftmaxLoss(nn.Module, LogitsInputsMixin):
    """Lovasz-Softmax Loss for multi-class semantic segmentation.

    Uses the Lovasz extension of submodular functions to construct a convex
    surrogate for the per-class intersection-over-union (IoU) loss.  Unlike
    the Dice loss, it directly targets the mIoU metric used in segmentation
    benchmarks.

    Inputs are expected as class logits of shape ``[B, C, H, W]`` and integer
    targets of shape ``[B, H, W]``. The loss is the mean over the images of the
    mean over the classes that are in each image, so that it does not depend on
    which images are batched together.

    Reference:
        Berman et al., "The Lovasz-Softmax Loss: A Tractable Surrogate for
        the Optimization of the Intersection-Over-Union Measure in Neural
        Networks", CVPR 2018.
        https://arxiv.org/abs/1705.08790
    """

    def __init__(self, config: LovaszSoftmaxLossConfig):
        super().__init__()

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """
        Params:
            preds:  Float tensor [B, C, H, W] of class logits.
            target: Long tensor  [B, H, W]    of integer class indices.
        """
        num_classes = preds.shape[1]
        probas = F.softmax(preds, dim=1).movedim(1, -1).flatten(1, 2)  # [B, H * W, C]
        labels = target.flatten(1)  # [B, H * W]
        losses = [self._lovasz_softmax_flat(probas[i], labels[i], num_classes) for i in range(len(probas))]
        return torch.stack(losses).mean() if losses else preds.sum() * 0.0

    @staticmethod
    def _lovasz_grad(gt_sorted: Tensor) -> Tensor:
        """Compute the Lovasz extension coefficients from a sorted ground-truth vector."""
        p = len(gt_sorted)
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.float().cumsum(0)
        union = gts + (1 - gt_sorted).float().cumsum(0)
        jaccard = 1.0 - intersection / union
        if p > 1:
            jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
        return jaccard

    def _lovasz_softmax_flat(self, probas: Tensor, labels: Tensor, num_classes: int) -> Tensor:
        """Compute the Lovasz-Softmax loss on pixel-flattened tensors."""
        losses = []
        for c in range(num_classes):
            fg = (labels == c).float()  # foreground indicator for class c
            if fg.sum() == 0:
                continue  # the IoU of a class that is not in the image is not defined
            class_pred = probas[:, c]
            errors = (fg - class_pred).abs()
            errors_sorted, perm = torch.sort(errors, descending=True)
            gt_sorted = fg[perm]
            grad = self._lovasz_grad(gt_sorted)
            losses.append(torch.dot(errors_sorted, grad))
        return torch.stack(losses).mean() if losses else probas.sum() * 0.0


@register_loss(NTXentLossConfig)
class NTXentLoss(nn.Module, LogitsInputsMixin):
    """NT-Xent (Normalized Temperature-scaled Cross Entropy) contrastive loss.

    The SimCLR objective.  Given a batch of ``N`` vector representations, the
    loss is computed assuming that consecutive pairs ``(2i, 2i+1)`` are positive
    pairs (augmented views of the same example) and all other ``2(N-1)``
    examples in the batch are negatives.

    Formula (for pair (i, j) with temperature tau)::

        L_i = -log(
            exp(sim(z_i, z_j) / tau) /
            sum_{k != i} exp(sim(z_i, z_k) / tau)
        )

    where sim denotes cosine similarity and tau is the temperature.

    Reference:
        Chen et al., "A Simple Framework for Contrastive Learning of Visual
        Representations" (SimCLR), ICML 2020.
        https://arxiv.org/abs/2002.05709
    """

    def __init__(self, config: NTXentLossConfig):
        super().__init__()
        self.temperature = config.temperature

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """
        Params:
            preds:  Float tensor [B, D] of vector embeddings (logits output).
            target: Unused; required for interface compatibility.
        """
        preds = preds[: self.get_weight(preds, target)]  # a last row without its pair does not count
        if not len(preds):
            return preds.sum() * 0.0
        z = F.normalize(preds, dim=1)  # [B, D]
        sim = torch.mm(z, z.T) / self.temperature  # [B, B]
        # Mask out self-similarities
        sim.fill_diagonal_(float("-inf"))
        # Positive-pair labels: pair (i, j) where j = i XOR 1
        # (even i -> i+1, odd i -> i-1) -- standard SimCLR pairing.
        labels = torch.arange(len(z), device=z.device) ^ 1
        return F.cross_entropy(sim, labels)

    def get_weight(self, preds: Tensor, target: Tensor) -> int:
        """Returns the number of rows that have their pair, which the loss is the mean of."""
        return len(preds) // 2 * 2


@register_loss(PolyLossConfig)
class PolyLoss(nn.Module, LogitsInputsMixin):
    """PolyLoss for multi-class classification.

    Extends cross-entropy with a first-order polynomial correction term
    ``epsilon * (1 - p_t)`` that upweights hard examples where the model
    places low probability on the correct class.

    Formula::

        PolyLoss = CE(p_t) + epsilon * (1 - p_t)

    where ``p_t`` is the predicted softmax probability of the ground-truth class.

    Reference:
        Leng et al., "PolyLoss: A Polynomial Expansion Perspective of
        Classification Loss Functions", ICLR 2022.
        https://arxiv.org/abs/2204.12511
    """

    def __init__(self, config: PolyLossConfig):
        super().__init__()
        self.epsilon = config.epsilon
        self.ce_fn = nn.CrossEntropyLoss(reduction="none")

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """
        Params:
            preds:  Float tensor [B, C] of class logits.
            target: Long tensor  [B]    of integer class indices.
        """
        target = target.long()
        ce = self.ce_fn(preds, target)  # [B]
        probs = F.softmax(preds, dim=-1)  # [B, C]
        p_t = probs.gather(dim=1, index=target.unsqueeze(1)).squeeze(1)  # [B]
        poly = ce + self.epsilon * (1.0 - p_t)
        return poly.mean()


@register_loss(SparsemaxLossConfig)
class SparsemaxLoss(TokenLoss):
    """Sparsemax Loss: a sparse alternative to softmax cross-entropy.

    The natural loss companion to the sparsemax activation, derived as the
    Fenchel conjugate of the sparsemax Omega function.  Assigns zero gradient
    to classes outside the sparsemax support, producing exact sparsity in the
    probability simplex.

    Reference:
        Martins & Astudillo, "From Softmax to Sparsemax: A Sparse Model of
        Attention and Multi-Label Classification", ICML 2016.
        https://arxiv.org/abs/1602.02068
    """

    def __init__(self, config: SparsemaxLossConfig):
        super().__init__(config)
        self.loss_fn = _SparsemaxLoss()


@register_loss(Entmax15LossConfig)
class Entmax15Loss(TokenLoss):
    """Entmax-1.5 Loss: a semi-sparse alternative to softmax cross-entropy.

    The Fenchel-conjugate loss of the alpha=1.5 entmax activation.  Produces
    moderately sparse probability distributions that lie between softmax
    (dense) and sparsemax (maximally sparse).

    Reference:
        Peters et al., "Sparse Sequence-to-Sequence Models", ACL 2019.
        https://arxiv.org/abs/1905.05702
    """

    def __init__(self, config: Entmax15LossConfig):
        super().__init__(config)
        self.loss_fn = _Entmax15Loss()

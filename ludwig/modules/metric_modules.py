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
import logging
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn, Tensor, tensor
from torchmetrics import MeanAbsoluteError, MeanAbsolutePercentageError, MeanSquaredError, Metric
from torchmetrics import MeanMetric as _MeanMetric
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryPrecision,
    BinaryRecall,
    BinarySpecificity,
    MulticlassAccuracy,
    MulticlassAUROC,
)
from torchmetrics.functional.regression.r2 import _r2_score_compute, _r2_score_update
from torchmetrics.metric import jit_distributed_available
from torchmetrics.text import BLEUScore, CharErrorRate, WordErrorRate
from torchmetrics.text.perplexity import Perplexity
from torchmetrics.text.rouge import ROUGEScore
from torchmetrics.utilities.data import dim_zero_cat

from ludwig.constants import (  # RESPONSE,
    ACCURACY,
    ACCURACY_MICRO,
    ANOMALY,
    ANOMALY_AUROC,
    ANOMALY_SCORE,
    BINARY,
    BINARY_WEIGHTED_CROSS_ENTROPY,
    CATEGORY,
    CATEGORY_DISTRIBUTION,
    CORN,
    DEEP_SVDD,
    F1_MAX,
    HITS_AT_K,
    HUBER,
    IGNORE_INDEX_TOKEN_ID,
    IMAGE,
    JACCARD,
    LOGITS,
    LOSS,
    MAXIMIZE,
    MEAN_ABSOLUTE_ERROR,
    MEAN_ABSOLUTE_PERCENTAGE_ERROR,
    MEAN_ABSOLUTE_SCALED_ERROR,
    MEAN_SQUARED_ERROR,
    MINIMIZE,
    NEXT_TOKEN_PERPLEXITY,
    NUMBER,
    PERPLEXITY,
    PRECISION,
    PREDICTIONS,
    PROBABILITIES,
    R2,
    RECALL,
    ROC_AUC,
    ROOT_MEAN_SQUARED_ERROR,
    ROOT_MEAN_SQUARED_PERCENTAGE_ERROR,
    SEQUENCE,
    SEQUENCE_ACCURACY,
    SET,
    SPECIFICITY,
    SYMMETRIC_MEAN_ABSOLUTE_PERCENTAGE_ERROR,
    TEXT,
    TIMESERIES,
    TOKEN_ACCURACY,
    VECTOR,
)
from ludwig.distributed import get_current_dist_strategy
from ludwig.modules.loss_modules import (
    BWCEWLoss,
    CORNLoss,
    create_loss,
    DROCCLoss,
    HuberLoss,
    is_not_anomaly,
    loss_impl_registry,
    NextTokenSoftmaxCrossEntropyLoss,
    SequenceSoftmaxCrossEntropyLoss,
    SigmoidCrossEntropyLoss,
    SoftmaxCrossEntropyLoss,
    TokenLoss,
)
from ludwig.modules.metric_registry import (
    get_metric_feature_type_registry,
    get_metric_objective,
    get_metric_registry,
    register_metric,
)
from ludwig.schema.features.loss.loss import (
    BaseLossConfig,
    BWCEWLossConfig,
    CORNLossConfig,
    DeepSVDDLossConfig,
    get_loss_feature_registry,
    HuberLossConfig,
    NextTokenSoftmaxCrossEntropyLossConfig,
    SequenceSoftmaxCrossEntropyLossConfig,
    SigmoidCrossEntropyLossConfig,
    SoftmaxCrossEntropyLossConfig,
)
from ludwig.utils.loss_utils import squared_percentage_errors
from ludwig.utils.metric_utils import masked_correct_predictions
from ludwig.utils.torch_utils import sequence_length_2D

logger = logging.getLogger(__name__)


def concatenate_list_state(state: Tensor | list[Tensor]) -> Tensor:
    """Returns the values of a list state in one tensor.

    The state is a list of the values of each batch, or a tensor once the workers synchronized it.

    Example:
        >>> concatenate_list_state([torch.tensor([1, 2]), torch.tensor([3])])
        tensor([1, 2, 3])
    """
    return dim_zero_cat(state) if len(state) else torch.empty(0)


class LudwigMetric(Metric, ABC):
    # Whether the metric compares the prediction of each position with the target of the next one by itself.
    shifts_targets = False
    # Whether this is the value of a loss function. Models report the loss they are trained with as `loss`, and no other.
    is_loss = False

    @classmethod
    def can_report(cls, feature: "OutputFeature") -> bool:  # noqa: F821
        return not cls.is_loss

    @contextmanager
    def sync_context(
        self,
        dist_sync_fn: Callable | None = None,
        process_group: Any | None = None,
        should_sync: bool = True,
        should_unsync: bool = True,
        distributed_available: Callable | None = jit_distributed_available,
    ) -> Generator:
        """Cross-process metric-state synchronisation, hooked into torchmetrics' compute() flow.

        ## How torchmetrics calls this

        torchmetrics wraps every ``Metric.compute()`` call in a ``sync_context()`` (see
        ``torchmetrics/metric.py::wrapped_func``).  That means **this method is invoked
        automatically whenever ``compute()`` is called** — you do NOT need to call it
        explicitly from ``get_metrics()`` or any other site.

        ⚠️  Do NOT wrap ``compute()`` in a manual ``sync_context()`` call from the outside.
        If the distributed fallback is active (see below), ``_is_synced`` will be set to
        ``True`` by the first (inner) call and torchmetrics will raise::

            TorchMetricsUserError: The Metric has already been synced.

        when ``compute()`` then tries to call ``sync_context()`` again.  This was the exact
        bug encountered when ``base_feature.get_metrics()`` was briefly changed to wrap
        ``metric_fn.compute()`` in ``with metric_fn.sync_context()``.

        ## Why we override the base-class implementation

        Ludwig registers a *distributed strategy* (``LocalStrategy`` or
        ``AccelerateStrategy``) via ``init_dist_strategy()``.  The base-class
        ``sync_context()`` is unaware of Ludwig's strategy abstraction, so we override it
        to ask the active strategy for a gather function.

        * **AccelerateStrategy** — ``gather_all_tensors_fn()`` returns
          ``torchmetrics.utilities.distributed.gather_all_tensors``, enabling proper
          all-gather across ranks.
        * **LocalStrategy** — ``gather_all_tensors_fn()`` returns ``None`` and
          ``is_available`` returns ``False``.  This disables sync, which is correct for
          single-process training.

        ## The Ray TorchTrainer special case (the hard part)

        ``eval_fn`` (``ludwig/backend/ray.py``) runs *inside a Ray TorchTrainer worker*.
        TorchTrainer always calls ``torch.distributed.init_process_group()`` before
        entering the worker function, so ``torch.distributed.is_initialized()`` is
        ``True`` inside every ``eval_fn`` invocation, even though Ludwig has registered
        ``LocalStrategy`` (not ``AccelerateStrategy``) for that function.

        If we blindly used ``LocalStrategy.gather_all_tensors_fn() == None``, every worker
        would compute metrics **only on its own data shard** and report independent (wrong)
        values.  Only rank-0's results are written to the checkpoint, so with N workers
        you'd get metrics computed on ~1/N of the dataset.

        The fallback below detects this situation: when the registered strategy provides no
        gather function **but** ``torch.distributed`` is already initialised, we fall back
        to torchmetrics' native ``gather_all_tensors``.  This all-gathers the accumulator
        state tensors across all workers before ``compute()`` runs, so the final metric
        value reflects the **full** dataset.

        ## Summary of the selection logic

        1. Ask the registered Ludwig strategy for a gather function.
        2. If the strategy provides one → use it.  (AccelerateStrategy path.)
        3. If the strategy provides ``None`` **and** ``torch.distributed`` is initialised
           → fall back to ``gather_all_tensors``.  (Ray TorchTrainer / eval_fn path.)
        4. If the strategy provides ``None`` **and** ``torch.distributed`` is NOT
           initialised → sync is a no-op.  (Single-process local training path.)
        """
        dist_strategy = get_current_dist_strategy()
        gather_fn = dist_strategy.gather_all_tensors_fn()
        dist_available = dist_strategy.is_available

        if gather_fn is None:
            # LocalStrategy (and similar no-op strategies) return None for
            # gather_all_tensors_fn.  When torch.distributed is initialized (e.g. inside a
            # Ray TorchTrainer worker) we can use torchmetrics' built-in all-gather so that
            # metric accumulator state is aggregated across all shards before compute().
            import torch.distributed as _dist

            if _dist.is_available() and _dist.is_initialized():
                from torchmetrics.utilities.distributed import gather_all_tensors

                gather_fn = gather_all_tensors
                # Pass a callable (not a bool) so torchmetrics evaluates liveness at call
                # time rather than capturing the value at context-manager entry.
                dist_available = _dist.is_initialized

        self.sync(
            dist_sync_fn=gather_fn,
            process_group=process_group,
            should_sync=should_sync,
            distributed_available=dist_available,
        )

        yield

        self.unsync(should_unsync=self._is_synced and should_unsync)

    def empty_list_state(self, name: str) -> Tensor | None:
        """Returns what a list state holds after the synchronization of a worker that has not seen any examples.

        Every worker has to contribute tensors of the same type and number of dimensions to the synchronization.
        torchmetrics fills an empty list state with a one-dimensional tensor of the metric's floating point type, which
        only fits states of such tensors. Metrics that keep other tensors in a list state return an empty one of the
        right type and shape here.

        Args:
            name: The name of the list state.

        Returns:
            An empty tensor, or None for the default of torchmetrics.

        Example:
            >>> CategoryAUROCMetric(num_classes=3).empty_list_state("preds").shape
            torch.Size([0, 3])
        """
        return None

    def _sync_dist(self, *args, **kwargs) -> None:
        for name in self._reductions:
            state = getattr(self, name)
            if isinstance(state, list) and not state and (empty_state := self.empty_list_state(name)) is not None:
                setattr(self, name, [empty_state.to(self.device)])
        super()._sync_dist(*args, **kwargs)


@register_metric(ROOT_MEAN_SQUARED_ERROR, [NUMBER, TIMESERIES], MINIMIZE, PREDICTIONS)
class RMSEMetric(MeanSquaredError, LudwigMetric):
    """Root mean squared error metric."""

    def __init__(self, **kwargs):
        super().__init__(squared=False)


@register_metric(PRECISION, [BINARY], MAXIMIZE, PROBABILITIES)
class PrecisionMetric(BinaryPrecision, LudwigMetric):
    """Precision metric."""

    def __init__(self, **kwargs):
        super().__init__()


@register_metric(RECALL, [BINARY], MAXIMIZE, PROBABILITIES)
class RecallMetric(BinaryRecall, LudwigMetric):
    """Recall metric."""

    def __init__(self, **kwargs):
        super().__init__()


@register_metric(ROC_AUC, [BINARY], MAXIMIZE, PROBABILITIES)
class BinaryAUROCMetric(BinaryAUROC, LudwigMetric):
    """Area under the receiver operating curve."""

    def __init__(self, **kwargs):
        super().__init__()

    def update(self, preds: Tensor, target: Tensor) -> None:
        super().update(preds, target.type(torch.int8))

    def empty_list_state(self, name: str) -> Tensor | None:
        return torch.empty(0, dtype=torch.int8) if name == "target" else None

    def compute(self) -> Tensor:
        if not len(concatenate_list_state(self.target)):
            return torch.tensor(float("nan"))
        return super().compute()


@register_metric(ROC_AUC, [CATEGORY, CATEGORY_DISTRIBUTION], MAXIMIZE, PROBABILITIES)
class CategoryAUROCMetric(MulticlassAUROC, LudwigMetric):
    """Area under the receiver operating curve."""

    def __init__(self, num_classes: int, **kwargs):
        super().__init__(num_classes=num_classes)

    def update(self, preds: Tensor, target: Tensor) -> None:
        if len(target.shape) > 1:
            target = torch.argmax(target, dim=1)
        # The type of the stored targets has to be the same in all workers, whatever type the data has.
        super().update(preds, target.long())

    def empty_list_state(self, name: str) -> Tensor | None:
        if name == "preds":
            return torch.empty(0, self.num_classes)
        return torch.empty(0, dtype=torch.long) if name == "target" else None

    def compute(self) -> Tensor:
        if not len(concatenate_list_state(self.target)):
            return torch.tensor(float("nan"))
        return super().compute()


@register_metric(SPECIFICITY, [BINARY], MAXIMIZE, PROBABILITIES)
class SpecificityMetric(BinarySpecificity, LudwigMetric):
    """Specificity metric."""

    def __init__(self, **kwargs):
        super().__init__()


class MeanMetric(LudwigMetric):
    """Abstract class for computing mean of metrics."""

    def __init__(self, **kwargs):
        super().__init__()
        self.avg = _MeanMetric()

    def update(self, preds: Tensor, target: Tensor) -> None:
        value = torch.as_tensor(self.get_current_value(preds, target))
        # Values of the examples, instead of their mean, count once each.
        weight = torch.as_tensor(1 if value.ndim else self.get_weight(preds, target), dtype=torch.float32)
        # The mean over nothing is not a number, but does not count either.
        self.avg.update(torch.where(weight.to(value.device) == 0, 0.0, value), weight.to(value.device))

    def compute(self) -> Tensor:
        return self.avg.compute()

    def reset(self):
        super().reset()
        self.avg.reset()

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor | int:
        """Returns how many values `get_current_value` averages, so that batches count according to their size.

        Args:
            preds: Predictions of a batch.
            target: Targets of a batch.

        Returns:
            By default, the number of examples.

        Example:
            >>> metric.get_weight(preds, target=torch.zeros(4))
            4
        """
        return target.shape[0] if target.ndim else 1

    @abstractmethod
    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        raise NotImplementedError()


def _count_targets(target: Tensor, padding_id: int | None = None) -> Tensor:
    """Counts the tokens of sequences that have a target: LLMs mask the others, other models pad them."""
    is_ignored = target == IGNORE_INDEX_TOKEN_ID
    if padding_id is not None and not is_ignored.any():
        is_ignored = target == padding_id
    return (~is_ignored).sum()


@register_metric(ROOT_MEAN_SQUARED_PERCENTAGE_ERROR, [NUMBER], MINIMIZE, PREDICTIONS)
class RMSPEMetric(LudwigMetric):
    """Root mean squared percentage error of all examples.

    The root is taken once, of the mean over all examples: the mean of the roots of the batches would depend on the batch
    size. Since the value is not a mean over batches, this is not a `MeanMetric`, so that the combined loss of a model
    trained with this loss is the value of this metric too.

    Example:
        >>> from ludwig.distributed import init_dist_strategy
        >>> _ = init_dist_strategy("local")
        >>> metric = RMSPEMetric()
        >>> metric.update(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]))
        >>> metric.update(torch.tensor([4.0, 15.0]), torch.tensor([4.0, 5.0]))
        >>> metric.compute()
        tensor(1.)
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.add_state("sum_squared_percentage_errors", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        errors = squared_percentage_errors(target, preds)
        self.sum_squared_percentage_errors += errors.sum()
        self.total += errors.numel()

    def compute(self) -> Tensor:
        # Without examples, the mean is not a number, as for the other metrics.
        return (self.sum_squared_percentage_errors / self.total).sqrt()


@register_metric(R2, [NUMBER, VECTOR, TIMESERIES], MAXIMIZE, PREDICTIONS)
class R2Score(LudwigMetric):
    """Custom R-squared metric implementation that modifies torchmetrics R-squared implementation to return Nan
    when there is only sample. This is because R-squared is only defined for two or more samples.

    Custom implementation uses code from torchmetrics v0.9.2's implementation of R2: https://github.com/Lightning-
    AI/metrics/blob/master/src/torchmetrics/regression/r2.py
    """

    def __init__(
        self, num_outputs: int = 1, adjusted: int = 0, multioutput: str = "uniform_average", **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        self.num_outputs = num_outputs

        if adjusted < 0 or not isinstance(adjusted, int):
            raise ValueError("`adjusted` parameter should be an integer larger or equal to 0.")
        self.adjusted = adjusted

        allowed_multioutput = ("raw_values", "uniform_average", "variance_weighted")
        if multioutput not in allowed_multioutput:
            raise ValueError(
                f"Invalid input to argument `multioutput`. Choose one of the following: {allowed_multioutput}"
            )
        self.multioutput = multioutput

        self.add_state("sum_squared_error", default=torch.zeros(self.num_outputs), dist_reduce_fx="sum")
        self.add_state("sum_error", default=torch.zeros(self.num_outputs), dist_reduce_fx="sum")
        self.add_state("residual", default=torch.zeros(self.num_outputs), dist_reduce_fx="sum")
        self.add_state("total", default=tensor(0), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Update state with predictions and targets.

        Args:
            preds: Predictions from model
            target: Ground truth values
        """
        sum_squared_error, sum_error, residual, n_obs = _r2_score_update(preds, target)

        self.sum_squared_error += sum_squared_error
        self.sum_error += sum_error
        self.residual += residual
        self.total += n_obs

    def compute(self) -> Tensor:
        """Computes r2 score over the metric states."""

        # self.total maps to the number of observations in preds/target computed during update()
        if self.total <= 1:
            logger.warning(
                """R-squared (r2) is not defined for one sample. It needs at least two samples. Returning NaN."""
            )
            return torch.tensor(float("nan"))

        return _r2_score_compute(
            self.sum_squared_error, self.sum_error, self.residual, self.total, self.adjusted, self.multioutput
        )


@register_metric(LOSS, [], MINIMIZE, LOGITS)
class LossMetric(MeanMetric, ABC):
    is_loss = True

    def __init__(self):
        super().__init__()

    @abstractmethod
    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        raise NotImplementedError()


@register_metric(BINARY_WEIGHTED_CROSS_ENTROPY, [BINARY], MINIMIZE, LOGITS)
class BWCEWLMetric(LossMetric):
    """Binary Weighted Cross Entropy Weighted Logits Score Metric."""

    def __init__(self, config: BWCEWLossConfig, **kwargs):
        super().__init__()
        self.loss_function = BWCEWLoss(config)

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        return self.loss_function(preds, target)


@register_metric("softmax_cross_entropy", [CATEGORY, CATEGORY_DISTRIBUTION, IMAGE], MINIMIZE, LOGITS)
class SoftmaxCrossEntropyMetric(LossMetric):
    def __init__(self, config: SoftmaxCrossEntropyLossConfig, **kwargs):
        super().__init__()
        self.softmax_cross_entropy_function = SoftmaxCrossEntropyLoss(config)

    def get_current_value(self, preds: Tensor, target: Tensor):
        return self.softmax_cross_entropy_function(preds, target)


@register_metric("sequence_softmax_cross_entropy", [SEQUENCE, TEXT], MINIMIZE, LOGITS)
class SequenceSoftmaxCrossEntropyMetric(LossMetric):
    def __init__(self, config: SequenceSoftmaxCrossEntropyLossConfig, **kwargs):
        super().__init__()
        self.sequence_softmax_cross_entropy_function = SequenceSoftmaxCrossEntropyLoss(config)

    def get_current_value(self, preds: Tensor, target: Tensor):
        return self.sequence_softmax_cross_entropy_function(preds, target)

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        return self.sequence_softmax_cross_entropy_function.count_targets(target)


@register_metric("next_token_softmax_cross_entropy", [SEQUENCE, TEXT], MINIMIZE, LOGITS)
class NextTokenSoftmaxCrossEntropyMetric(LossMetric):
    shifts_targets = True

    def __init__(self, config: SequenceSoftmaxCrossEntropyLossConfig, **kwargs):
        super().__init__()
        self.next_token_softmax_cross_entropy_function = NextTokenSoftmaxCrossEntropyLoss(config)

    def get_current_value(self, preds: Tensor, target: Tensor):
        return self.next_token_softmax_cross_entropy_function(preds, target)

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        return self.next_token_softmax_cross_entropy_function.count_targets(target[:, 1:])


@register_metric("sigmoid_cross_entropy", [SET], MINIMIZE, LOGITS)
class SigmoidCrossEntropyMetric(LossMetric):
    def __init__(self, config: SigmoidCrossEntropyLossConfig, **kwargs):
        super().__init__()
        self.sigmoid_cross_entropy_function = SigmoidCrossEntropyLoss(config)

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        return self.sigmoid_cross_entropy_function(preds, target)


@register_metric(TOKEN_ACCURACY, [SEQUENCE, TEXT], MAXIMIZE, PREDICTIONS)
class TokenAccuracyMetric(MeanMetric):
    def __init__(self, **kwargs):
        super().__init__()

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        target = target.type(preds.dtype)
        is_ignored = target == IGNORE_INDEX_TOKEN_ID
        if is_ignored.any():
            # LLMs mask what is not part of the target, on any side. For them, the padding id of the other models is a
            # token like any other.
            return (preds == target)[~is_ignored].float().mean()
        target_sequence_length = sequence_length_2D(target)
        masked_correct_preds = masked_correct_predictions(target, preds, target_sequence_length)
        return torch.mean(masked_correct_preds)

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        if (target == IGNORE_INDEX_TOKEN_ID).any():
            return _count_targets(target)
        return sequence_length_2D(target).sum()


@register_metric(SEQUENCE_ACCURACY, [SEQUENCE, TEXT], MAXIMIZE, PREDICTIONS)
class SequenceAccuracyMetric(MeanMetric):
    def __init__(self, **kwargs):
        super().__init__()

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        is_ignored = target == IGNORE_INDEX_TOKEN_ID
        is_correct = torch.all((preds == target) | is_ignored, dim=1)
        # A sequence without any target, because the prompt filled the whole input, is neither right nor wrong.
        return is_correct[~is_ignored.all(dim=1)].float().mean()

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        return (target != IGNORE_INDEX_TOKEN_ID).any(dim=1).sum()


def _exp_of_loss(loss: Tensor) -> Tensor:
    """Returns the perplexity of a mean cross-entropy loss.

    Float32 overflows to infinity from a loss of 89, which a confidently wrong model can reach. The result is on the CPU
    because MPS devices do not support float64.
    """
    return loss.detach().cpu().double().exp()


@register_metric(PERPLEXITY, [SEQUENCE, TEXT], MINIMIZE, LOGITS)
class PerplexityMetric(Perplexity, LudwigMetric):
    def __init__(self, **kwargs):
        super().__init__(ignore_index=IGNORE_INDEX_TOKEN_ID)

    def update(self, preds: Tensor, target: Tensor) -> None:
        # torchmetrics takes the log of a softmax, which is minus infinity when the probability rounds to 0.
        target = target.long().flatten()
        self.total_log_probs += nn.functional.cross_entropy(
            preds.flatten(0, 1).float(), target, ignore_index=IGNORE_INDEX_TOKEN_ID, reduction="sum"
        )
        self.count += (target != IGNORE_INDEX_TOKEN_ID).sum()

    def compute(self) -> Tensor:
        return _exp_of_loss(self.total_log_probs / self.count)


@register_metric(NEXT_TOKEN_PERPLEXITY, [SEQUENCE, TEXT], MINIMIZE, LOGITS)
class NextTokenPerplexityMetric(MeanMetric):
    shifts_targets = True

    def __init__(self, **kwargs):
        super().__init__()
        self.next_token_softmax_cross_entropy_function = NextTokenSoftmaxCrossEntropyLoss(
            NextTokenSoftmaxCrossEntropyLossConfig()
        )

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        # We can't use torchmetrics perplexity because it calculates normal cross-entropy
        # loss as opposed to shifted cross entropy loss.
        return self.next_token_softmax_cross_entropy_function(preds.float(), target)

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        return _count_targets(target[:, 1:])

    def compute(self) -> Tensor:
        # The mean of the perplexities of the batches would be dominated by the worst batch.
        return _exp_of_loss(super().compute())


# @register_metric("bleu", [TEXT], MAXIMIZE, RESPONSE)
# https://github.com/ludwig-ai/ludwig/issues/3953
class BLEUScoreMetric(BLEUScore, LudwigMetric):
    def __init__(self, **kwargs):
        super().__init__()


# @register_metric("rouge", [TEXT], MAXIMIZE, RESPONSE)
# https://github.com/ludwig-ai/ludwig/issues/3953
class ROUGEScoreMetric(ROUGEScore, LudwigMetric):
    def __init__(self, **kwargs):
        super().__init__()


# @register_metric("word_error_rate", [TEXT], MINIMIZE, RESPONSE)
# https://github.com/ludwig-ai/ludwig/issues/3953
class WordErrorRateMetric(WordErrorRate, LudwigMetric):
    def __init__(self, **kwargs):
        super().__init__()


# @register_metric("char_error_rate", [TEXT], MINIMIZE, RESPONSE)
# https://github.com/ludwig-ai/ludwig/issues/3953
class CharErrorRateMetric(CharErrorRate, LudwigMetric):
    def __init__(self, **kwargs):
        super().__init__()


@register_metric(ACCURACY, [BINARY], MAXIMIZE, PREDICTIONS)
class Accuracy(BinaryAccuracy, LudwigMetric):
    """R-squared metric."""

    def __init__(self, **kwargs):
        super().__init__()


@register_metric(ACCURACY, [CATEGORY, CATEGORY_DISTRIBUTION], MAXIMIZE, PREDICTIONS)
class CategoryAccuracy(MulticlassAccuracy, LudwigMetric):
    def __init__(self, num_classes: int, **kwargs):
        super().__init__(num_classes=num_classes)

    def update(self, preds: Tensor, target: Tensor) -> None:
        if len(target.shape) > 1:
            target = torch.argmax(target, dim=1)
        super().update(preds, target.type(torch.long))


@register_metric(ACCURACY_MICRO, [CATEGORY, CATEGORY_DISTRIBUTION], MAXIMIZE, PREDICTIONS)
class CategoryAccuracyMicro(MulticlassAccuracy, LudwigMetric):
    def __init__(self, num_classes: int, **kwargs):
        super().__init__(num_classes=num_classes, average="micro")

    def update(self, preds: Tensor, target: Tensor) -> None:
        if len(target.shape) > 1:
            target = torch.argmax(target, dim=1)
        super().update(preds, target.type(torch.long))


@register_metric(HITS_AT_K, [CATEGORY, CATEGORY_DISTRIBUTION], MAXIMIZE, LOGITS)
class HitsAtKMetric(MulticlassAccuracy, LudwigMetric):
    """Fraction of the examples whose target is among the `top_k` classes with the highest logits."""

    def __init__(self, num_classes: int, top_k: int, **kwargs):
        # By default, torchmetrics averages over the classes instead of the examples.
        super().__init__(num_classes=num_classes, top_k=top_k, average="micro", **kwargs)

    def update(self, preds: Tensor, target: Tensor) -> None:
        if len(target.shape) > 1:
            target = torch.argmax(target, dim=1)
        super().update(preds, target.type(torch.long))

    @classmethod
    def can_report(cls, feature: "OutputFeature") -> bool:  # noqa: F821
        return feature.num_classes > feature.top_k


@register_metric(MEAN_ABSOLUTE_ERROR, [NUMBER, VECTOR, TIMESERIES], MINIMIZE, PREDICTIONS)
class MAEMetric(MeanAbsoluteError, LudwigMetric):
    def __init__(self, **kwargs):
        super().__init__()

    def update(self, preds: Tensor, target: Tensor) -> None:
        super().update(preds.detach(), target)


@register_metric(MEAN_SQUARED_ERROR, [NUMBER, VECTOR, TIMESERIES], MINIMIZE, PREDICTIONS)
class MSEMetric(MeanSquaredError, LudwigMetric):
    def __init__(self, **kwargs):
        super().__init__()

    def update(self, preds: Tensor, target: Tensor) -> None:
        super().update(preds, target)


@register_metric(MEAN_ABSOLUTE_PERCENTAGE_ERROR, [NUMBER, VECTOR, TIMESERIES], MINIMIZE, PREDICTIONS)
class MAPEMetric(MeanAbsolutePercentageError, LudwigMetric):
    def __init__(self, **kwargs):
        super().__init__()

    def update(self, preds: Tensor, target: Tensor) -> None:
        super().update(preds, target)


@register_metric(MEAN_ABSOLUTE_SCALED_ERROR, [TIMESERIES], MINIMIZE, PREDICTIONS)
class MASEMetric(MeanMetric):
    """Mean Absolute Scaled Error — scale-free metric that normalizes by the in-sample naive baseline.

    For a forecast horizon, MASE = MAE(forecast) / MAE(naive_within_batch).
    The naive baseline is computed as mean(|y_t - y_{t-1}|) over the target sequence.
    When the target is a flat vector (horizon-only, no history), falls back to MAE / mean(|target|+eps).
    """

    def __init__(self, **kwargs):
        super().__init__()

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        # preds, target: [batch, horizon]
        mae = torch.mean(torch.abs(preds - target), dim=-1)  # [batch]
        if target.shape[-1] > 1:
            naive_scale = torch.mean(torch.abs(target[..., 1:] - target[..., :-1]), dim=-1) + 1e-8
        else:
            naive_scale = torch.mean(torch.abs(target), dim=-1) + 1e-8
        return torch.mean(mae / naive_scale)


@register_metric(SYMMETRIC_MEAN_ABSOLUTE_PERCENTAGE_ERROR, [TIMESERIES], MINIMIZE, PREDICTIONS)
class SMAPEMetric(MeanMetric):
    """Symmetric Mean Absolute Percentage Error."""

    def __init__(self, **kwargs):
        super().__init__()

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        denom = torch.abs(target) + torch.abs(preds) + 1e-8
        return torch.mean(200.0 * torch.abs(preds - target) / denom)


@register_metric(JACCARD, [SET], MAXIMIZE, PROBABILITIES)
class JaccardMetric(MeanMetric):
    def __init__(self, threshold: float = 0.5, **kwargs):
        super().__init__()
        self.threshold = threshold

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        # notation: b is batch size and nc is number of unique elements in the set
        # preds: shape [b, nc] probabilities for each class
        # target: shape [b, nc] bit-mapped set representation
        preds = torch.greater_equal(preds, self.threshold)  # now bit-mapped set
        target = target.type(torch.bool)

        intersection = torch.sum(torch.logical_and(target, preds).type(torch.float32), dim=-1)
        union = torch.sum(torch.logical_or(target, preds).type(torch.float32), dim=-1)

        return intersection / union  # shape [b]


@register_metric(HUBER, [NUMBER, VECTOR, TIMESERIES], MINIMIZE, PREDICTIONS)
class HuberMetric(LossMetric):
    def __init__(
        self,
        config: HuberLossConfig,
        **kwargs,
    ):
        super().__init__()
        self.loss_function = HuberLoss(config=config)

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        return self.loss_function(preds, target)


@register_metric(CORN, [CATEGORY], MINIMIZE, LOGITS)
class CORNMetric(LossMetric):
    def __init__(
        self,
        config: CORNLossConfig,
        **kwargs,
    ):
        super().__init__()
        self.loss_function = CORNLoss(config=config)

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        return self.loss_function(preds, target)


def get_metric_cls(metric_name: str) -> type[LudwigMetric]:
    return get_metric_registry()[metric_name]


def get_improved_fn(metric: str) -> Callable:
    if get_metric_objective(metric) == MINIMIZE:
        return lambda x, y: x < y
    else:
        return lambda x, y: x > y


def get_initial_validation_value(metric: str) -> float:
    # Use finite floats instead of inf/-inf so that training_progress.json
    # is valid JSON (RFC 8259). sys.float_info.max (~1.8e308) is larger than
    # any real metric value, so comparison semantics are identical.
    if get_metric_objective(metric) == MINIMIZE:
        return sys.float_info.max
    else:
        return -sys.float_info.max


def get_best_function(metric: str) -> Callable:
    if get_metric_objective(metric) == MINIMIZE:
        return min
    else:
        return max


def _select_labeled(scores: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
    """Removes the examples of which it is unknown whether they are anomalies, which have the label -1."""
    return scores[labels >= 0], labels[labels >= 0]


def _replace_nan_by_inf(loss: Tensor) -> Tensor:
    """Tells the loss of a model that diverged from the one of a dataset without normal examples, which is NaN."""
    return torch.nan_to_num(loss, nan=float("inf"), posinf=float("inf"))


class _AnomalyScoresMetric(LudwigMetric):
    """Base class of metrics that need the scores of all examples at once."""

    def __init__(self, **kwargs):
        super().__init__()
        self.add_state("scores", default=[], dist_reduce_fx="cat")
        self.add_state("labels", default=[], dist_reduce_fx="cat")

    def update(self, preds: Tensor, target: Tensor) -> None:
        self.scores.append(preds.detach().float())
        self.labels.append(target.detach().float())

    def compute(self) -> Tensor:
        # After a synchronization between processes, the states are tensors instead of lists.
        if not len(self.scores):
            return torch.tensor(float("nan"))
        return self.compute_from_scores(dim_zero_cat(self.scores), dim_zero_cat(self.labels))

    @abstractmethod
    def compute_from_scores(self, scores: Tensor, labels: Tensor) -> Tensor:
        raise NotImplementedError()


@register_metric(ANOMALY_AUROC, [ANOMALY], MAXIMIZE, ANOMALY_SCORE)
class AnomalyAUROCMetric(_AnomalyScoresMetric):
    """AUROC for anomaly detection output features.

    Computes area under the ROC curve between anomaly scores (higher = more anomalous) and binary ground-truth labels
    (1=anomaly, 0=normal). The primary threshold-independent metric for anomaly detection quality. Requires labeled
    validation/test data.
    """

    def compute_from_scores(self, scores: Tensor, labels: Tensor) -> Tensor:
        scores, labels = _select_labeled(scores, labels)
        if labels.unique().numel() < 2 or scores.isnan().any():
            return torch.tensor(float("nan"))
        # Only the order of the scores matters. The function of torchmetrics turns values above 1 into probabilities with a
        # sigmoid first, after which all large scores are the same.
        _, group, group_sizes = scores.cpu().unique(return_inverse=True, return_counts=True)
        ranks = (group_sizes.cumsum(0) - (group_sizes - 1) / 2).double()[group]  # equal scores share their mean rank
        is_anomaly = labels.cpu() == 1
        num_anomalies, num_normal = is_anomaly.sum().double(), (~is_anomaly).sum().double()
        num_ordered_pairs = ranks[is_anomaly].sum() - num_anomalies * (num_anomalies + 1) / 2
        return (num_ordered_pairs / (num_anomalies * num_normal)).float()


@register_metric(F1_MAX, [ANOMALY], MAXIMIZE, ANOMALY_SCORE)
class F1MaxMetric(_AnomalyScoresMetric):
    """Maximum F1 score over all anomaly score thresholds.

    Sweeps all unique threshold values and returns the best achievable F1, providing a threshold-independent estimate of
    classification performance.
    """

    def compute_from_scores(self, scores: Tensor, labels: Tensor) -> Tensor:
        scores, labels = _select_labeled(scores, labels)
        if labels.unique().numel() < 2 or scores.isnan().any():
            return torch.tensor(float("nan"))
        # Going through the examples from the highest score to the lowest one gives the counts for each threshold.
        order = scores.argsort(descending=True)
        sorted_scores, true_positives = scores[order], labels[order].cumsum(0)
        num_predicted = torch.arange(1, len(scores) + 1, device=scores.device)
        f1_scores = 2 * true_positives / (num_predicted + labels.sum())
        # Examples with the same score are on the same side of any threshold, so only the last one of them counts.
        is_threshold = torch.ones_like(labels, dtype=torch.bool)
        is_threshold[:-1] = sorted_scores[1:] != sorted_scores[:-1]
        return f1_scores[is_threshold].max()


@register_metric(DEEP_SVDD, [ANOMALY], MINIMIZE, ANOMALY_SCORE)
class DeepSVDDMetric(_AnomalyScoresMetric):
    """The Deep SVDD loss of all examples. With a soft boundary, it is not the mean of the losses of the batches."""

    is_loss = True

    def __init__(self, config: DeepSVDDLossConfig, **kwargs):
        super().__init__()
        self.loss_function = create_loss(config)

    def compute_from_scores(self, scores: Tensor, labels: Tensor) -> Tensor:
        if not is_not_anomaly(labels).any():
            return torch.tensor(float("nan"))  # 0 would be the best possible loss
        return _replace_nan_by_inf(self.loss_function(scores, labels))


class TrainingLossMetric(LossMetric):
    """Reports the value of the loss function that the output feature is trained with."""

    def __init__(self, config: BaseLossConfig, **kwargs):
        super().__init__()
        self.loss_function = create_loss(config)

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        loss = self.loss_function(preds, target)
        return _replace_nan_by_inf(loss) if isinstance(self.loss_function, DROCCLoss) else loss

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor | int:
        if isinstance(self.loss_function, TokenLoss):
            return self.loss_function.is_target(target).sum()
        if isinstance(self.loss_function, DROCCLoss):
            return is_not_anomaly(target).sum()
        return super().get_weight(preds, target)


def _register_metrics_of_losses() -> None:
    """Registers a metric for each loss that has no own one, because evaluation reports the loss as well."""
    for feature_type, loss_configs in get_loss_feature_registry().items():
        for loss_type, config_cls in loss_configs.items():
            if loss_type in get_metric_feature_type_registry().get(feature_type, {}):
                continue
            metric_cls = get_metric_registry().get(loss_type, TrainingLossMetric)
            loss_input = loss_impl_registry[config_cls].get_loss_inputs()
            register_metric(loss_type, feature_type, MINIMIZE, loss_input)(metric_cls)


_register_metrics_of_losses()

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
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn, Tensor, tensor
from torchmetrics import MeanAbsoluteError, MeanAbsolutePercentageError, MeanSquaredError, Metric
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
    CATEGORY,
    CATEGORY_DISTRIBUTION,
    DEEP_SVDD,
    F1_MAX,
    HITS_AT_K,
    IGNORE_INDEX_TOKEN_ID,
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
    SOFTMAX_CROSS_ENTROPY,
    SPECIFICITY,
    SYMMETRIC_MEAN_ABSOLUTE_PERCENTAGE_ERROR,
    TEXT,
    TIMESERIES,
    TOKEN_ACCURACY,
    VECTOR,
)
from ludwig.distributed import get_current_dist_strategy
from ludwig.modules.loss_modules import (
    create_loss,
    DROCCLoss,
    is_not_anomaly,
    is_target_token,
    loss_impl_registry,
    NextTokenSoftmaxCrossEntropyLoss,
)
from ludwig.modules.metric_registry import (
    get_metric_feature_type_registry,
    get_metric_objective,
    get_metric_registry,
    metric_objective_registry,
    register_metric,
)
from ludwig.schema.features.loss.loss import (
    BaseLossConfig,
    DeepSVDDLossConfig,
    get_loss_feature_registry,
    NextTokenSoftmaxCrossEntropyLossConfig,
)
from ludwig.utils.loss_utils import squared_percentage_errors
from ludwig.utils.strings_utils import SpecialSymbol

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
    """Precision metric.

    Args:
        threshold: The probability from which the prediction is positive, the threshold of the output feature.
    """

    def __init__(self, threshold: float = 0.5, **kwargs):
        super().__init__(threshold=threshold)


@register_metric(RECALL, [BINARY], MAXIMIZE, PROBABILITIES)
class RecallMetric(BinaryRecall, LudwigMetric):
    """Recall metric.

    Args:
        threshold: The probability from which the prediction is positive, the threshold of the output feature.
    """

    def __init__(self, threshold: float = 0.5, **kwargs):
        super().__init__(threshold=threshold)


@register_metric(ROC_AUC, [BINARY], MAXIMIZE, PROBABILITIES)
class BinaryAUROCMetric(BinaryAUROC, LudwigMetric):
    """Area under the receiver operating curve. It is not defined if the targets are all of the same class.

    Example:
        >>> from ludwig.distributed import init_dist_strategy
        >>> _ = init_dist_strategy("local")
        >>> metric = BinaryAUROCMetric()
        >>> metric.update(torch.tensor([0.2, 0.7]), torch.tensor([1, 1]))
        >>> metric.compute()
        tensor(nan)
    """

    def __init__(self, **kwargs):
        super().__init__()

    def update(self, preds: Tensor, target: Tensor) -> None:
        super().update(preds, target.type(torch.int8))

    def empty_list_state(self, name: str) -> Tensor | None:
        return torch.empty(0, dtype=torch.int8) if name == "target" else None

    def compute(self) -> Tensor:
        target = concatenate_list_state(self.target)
        if not len(target) or (target == target[0]).all():
            return torch.tensor(float("nan"))
        return super().compute()


@register_metric(ROC_AUC, [CATEGORY, CATEGORY_DISTRIBUTION], MAXIMIZE, PROBABILITIES)
class CategoryAUROCMetric(MulticlassAUROC, LudwigMetric):
    """Mean of the areas under the receiver operating curves of the classes, one class against the others.

    The area of a class is not defined if none of the targets, or all of them, are of that class. Those classes do not
    count, and the metric is not defined if no class is left.

    Example:
        >>> from ludwig.distributed import init_dist_strategy
        >>> _ = init_dist_strategy("local")
        >>> metric = CategoryAUROCMetric(num_classes=3)
        >>> metric.update(torch.tensor([[0.8, 0.1, 0.1], [0.4, 0.5, 0.1]]), torch.tensor([0, 1]))
        >>> metric.compute()
        tensor(1.)
    """

    def __init__(self, num_classes: int, **kwargs):
        super().__init__(num_classes=num_classes, average="none")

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
        target = concatenate_list_state(self.target)
        examples_per_class = torch.bincount(target.long(), minlength=self.num_classes)
        is_defined = (examples_per_class > 0) & (examples_per_class < len(target))
        if not is_defined.any():
            return torch.tensor(float("nan"))
        with warnings.catch_warnings():
            # torchmetrics warns about the classes that are left out here.
            warnings.filterwarnings("ignore", message="No (positive|negative) samples in targets")
            areas = super().compute()
        return areas[is_defined].mean()


@register_metric(SPECIFICITY, [BINARY], MAXIMIZE, PROBABILITIES)
class SpecificityMetric(BinarySpecificity, LudwigMetric):
    """Specificity metric.

    Args:
        threshold: The probability from which the prediction is positive, the threshold of the output feature.
    """

    def __init__(self, threshold: float = 0.5, **kwargs):
        super().__init__(threshold=threshold)


class MeanMetric(LudwigMetric):
    """Abstract class for computing mean of metrics."""

    def __init__(self, **kwargs):
        super().__init__()
        self.add_state("weighted_sum", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("total_weight", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        value = torch.as_tensor(self.get_current_value(preds, target)).detach().double()
        # Values of the examples, instead of their mean, count once each.
        weight = torch.as_tensor(1 if value.ndim else self.get_weight(preds, target), dtype=torch.float64)
        weight = weight.to(value.device).expand_as(value)
        # The mean over nothing is not a number, but does not count either. Any other value that is not a number, like
        # the loss of a model that diverged, makes the mean not a number.
        self.weighted_sum += torch.where(weight == 0, 0.0, value * weight).sum()
        self.total_weight += weight.sum()

    def compute(self) -> Tensor:
        return (self.weighted_sum / self.total_weight).float()

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor | int:
        """Returns how many values `get_current_value` averages, so that batches count according to their size.

        Args:
            preds: Predictions of a batch.
            target: Targets of a batch.

        Returns:
            By default, the number of examples.

        Example:
            >>> JaccardMetric().get_weight(torch.zeros(4, 3), torch.zeros(4, 3))
            4
        """
        return target.shape[0] if target.ndim else 1

    @abstractmethod
    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        raise NotImplementedError()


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

        # The variance is the small difference of two large sums if the targets are far from 0, as years or prices are.
        zeros = torch.zeros(self.num_outputs, dtype=torch.float64)
        self.add_state("sum_squared_error", default=zeros, dist_reduce_fx="sum")
        self.add_state("sum_error", default=zeros.clone(), dist_reduce_fx="sum")
        self.add_state("residual", default=zeros.clone(), dist_reduce_fx="sum")
        self.add_state("total", default=tensor(0), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Update state with predictions and targets.

        Args:
            preds: Predictions from model
            target: Ground truth values
        """
        sum_squared_error, sum_error, residual, n_obs = _r2_score_update(preds.double(), target.double())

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
        ).float()


@register_metric(LOSS, [], MINIMIZE, LOGITS)
class LossMetric(MeanMetric):
    """Reports the value of a loss function: the loss that an output feature is trained with is its `loss`.

    Args:
        config: The config of the loss.

    Example:
        >>> from ludwig.schema.features.loss.loss import MSELossConfig
        >>> from ludwig.distributed import init_dist_strategy
        >>> _ = init_dist_strategy("local")
        >>> metric = LossMetric(MSELossConfig())
        >>> metric.update(torch.tensor([1.0, 3.0]), torch.tensor([1.0, 1.0]))
        >>> metric.compute()
        tensor(2.)
    """

    is_loss = True

    def __init__(self, config: BaseLossConfig | None = None, **kwargs):
        super().__init__()
        # Subclasses that compute the loss themselves, like custom metrics of custom losses, may pass no config.
        self.loss_function = create_loss(config) if config is not None else None

    @property
    def shifts_targets(self) -> bool:
        return getattr(self.loss_function, "shifts_targets", False)

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        if self.loss_function is None:
            raise NotImplementedError(
                f"{type(self).__name__} was created without a loss config, so it has to compute the loss itself in "
                "get_current_value."
            )
        loss = self.loss_function(preds, target)
        return _replace_nan_by_inf(loss) if isinstance(self.loss_function, DROCCLoss) else loss

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor | int:
        # Custom losses that do not tell what they average are means over the examples, like most losses.
        get_loss_weight = getattr(self.loss_function, "get_weight", None)
        return get_loss_weight(preds, target) if get_loss_weight is not None else super().get_weight(preds, target)


class _TokenMetric(LudwigMetric):
    """Base class of metrics that compare target sequences token by token.

    Args:
        padding_id: The id that pads the target sequences. Tokens with this id, or masked ones, do not count.
    """

    def __init__(self, padding_id: int = SpecialSymbol.PADDING.value, **kwargs):
        super().__init__()
        self.padding_id = padding_id

    def is_target(self, target: Tensor) -> Tensor:
        return is_target_token(target, self.padding_id)


@register_metric(TOKEN_ACCURACY, [SEQUENCE, TEXT], MAXIMIZE, PREDICTIONS)
class TokenAccuracyMetric(_TokenMetric, MeanMetric):
    """The share of target tokens that are predicted right.

    Example:
        >>> from ludwig.distributed import init_dist_strategy
        >>> _ = init_dist_strategy("local")
        >>> metric = TokenAccuracyMetric(padding_id=2)
        >>> metric.update(torch.tensor([[5, 6, 2]]), torch.tensor([[5, 7, 2]]))
        >>> metric.compute()
        tensor(0.5000)
    """

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        return (preds == target)[self.is_target(target)].float().mean()

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        return self.is_target(target).sum()


@register_metric(SEQUENCE_ACCURACY, [SEQUENCE, TEXT], MAXIMIZE, PREDICTIONS)
class SequenceAccuracyMetric(_TokenMetric, MeanMetric):
    """The share of target sequences of which all tokens are predicted right.

    Example:
        >>> from ludwig.distributed import init_dist_strategy
        >>> _ = init_dist_strategy("local")
        >>> metric = SequenceAccuracyMetric(padding_id=2)
        >>> metric.update(torch.tensor([[5, 6, 9], [5, 7, 9]]), torch.tensor([[5, 7, 2], [5, 7, 2]]))
        >>> metric.compute()
        tensor(0.5000)
    """

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        is_target = self.is_target(target)
        is_correct = torch.all((preds == target) | ~is_target, dim=1)
        # A sequence without any target, because the prompt filled the whole input, is neither right nor wrong.
        return is_correct[is_target.any(dim=1)].float().mean()

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        return self.is_target(target).any(dim=1).sum()


def _exp_of_loss(loss: Tensor) -> Tensor:
    """Returns the perplexity of a mean cross-entropy loss.

    Float32 overflows to infinity from a loss of 89, which a confidently wrong model can reach. The result is on the CPU
    because MPS devices do not support float64.
    """
    return loss.detach().cpu().double().exp()


@register_metric(PERPLEXITY, [SEQUENCE, TEXT], MINIMIZE, LOGITS)
class PerplexityMetric(_TokenMetric, Perplexity):
    def update(self, preds: Tensor, target: Tensor) -> None:
        # torchmetrics takes the log of a softmax, which is minus infinity when the probability rounds to 0.
        target = target.long().flatten()
        target = target.masked_fill(~self.is_target(target), IGNORE_INDEX_TOKEN_ID)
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

    @classmethod
    def can_report(cls, feature: "OutputFeature") -> bool:  # noqa: F821
        return getattr(feature, "predicts_next_token", False)

    def get_current_value(self, preds: Tensor, target: Tensor) -> Tensor:
        # We can't use torchmetrics perplexity because it calculates normal cross-entropy
        # loss as opposed to shifted cross entropy loss.
        return self.next_token_softmax_cross_entropy_function(preds.float(), target)

    def get_weight(self, preds: Tensor, target: Tensor) -> Tensor:
        return self.next_token_softmax_cross_entropy_function.get_weight(preds, target)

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
    """Share of the examples of which the prediction is right."""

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
class MASEMetric(LudwigMetric):
    """Mean Absolute Scaled Error: the mean absolute error, relative to the one of a naive forecast.

    The naive forecast of each step is the target of the step before. The scale is the mean absolute error of the naive
    forecast over all examples, so that examples with flat targets do not make it explode. With a horizon of one step,
    the scale is the mean absolute target instead.

    Example:
        >>> from ludwig.distributed import init_dist_strategy
        >>> _ = init_dist_strategy("local")
        >>> metric = MASEMetric()
        >>> target = torch.tensor([[1.0, 2.0, 3.0], [5.0, 5.0, 6.0]])  # naive errors of 1 and 0.5 per step
        >>> metric.update(target + torch.tensor([0.0, 0.0, 1.0]), target)  # errors of 1/3 per step
        >>> metric.compute()
        tensor(0.4444)
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.add_state("sum_absolute_errors", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("sum_scales", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        # preds, target: [batch, horizon]
        preds, target = preds.double(), target.double()
        self.sum_absolute_errors += torch.mean(torch.abs(preds - target), dim=-1).sum()
        if target.shape[-1] > 1:
            self.sum_scales += torch.mean(torch.abs(target[..., 1:] - target[..., :-1]), dim=-1).sum()
        else:
            self.sum_scales += torch.mean(torch.abs(target), dim=-1).sum()

    def compute(self) -> Tensor:
        return (self.sum_absolute_errors / self.sum_scales).float()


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

        # Predicting an empty set when the target set is empty is right.
        return torch.where(union == 0, 1.0, intersection / union)  # shape [b]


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


def get_best_metric_value(metric: str, values: list[float]) -> float:
    """Returns the best of the values that a metric had during training.

    Args:
        metric: Name of the metric. Higher is better for names that are not registered, such as the rewards that the
            preference trainers report.
        values: Values of the metric, at least one.

    Example:
        >>> get_best_metric_value("perplexity", [34.5, 1.4, 1.1])
        1.1
        >>> get_best_metric_value("accuracy", [0.5, 0.9, 0.8])
        0.9
    """
    best_function = get_best_function(metric) if metric in metric_objective_registry else max
    return best_function(values)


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


def _register_metrics_of_losses() -> None:
    """Registers a metric for each loss that has no own one, because evaluation reports the loss as well."""
    for feature_type, loss_configs in get_loss_feature_registry().items():
        for loss_type, config_cls in loss_configs.items():
            if loss_type in get_metric_feature_type_registry().get(feature_type, {}):
                continue
            metric_cls = get_metric_registry().get(loss_type, LossMetric)
            loss_input = loss_impl_registry[config_cls].get_loss_inputs()
            register_metric(loss_type, feature_type, MINIMIZE, loss_input)(metric_cls)
    # Category distribution features are configured with the losses of category features. Of those, softmax cross
    # entropy is the one that compares distributions.
    register_metric(SOFTMAX_CROSS_ENTROPY, CATEGORY_DISTRIBUTION, MINIMIZE, LOGITS)(LossMetric)


_register_metrics_of_losses()

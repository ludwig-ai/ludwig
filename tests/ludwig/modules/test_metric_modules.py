"""Tests for Ludwig metric modules.

Distributed sync architecture
------------------------------
Ludwig's ``LudwigMetric.sync_context()`` overrides the torchmetrics base-class
implementation.  Understanding the call flow is critical to avoiding subtle bugs:

1. torchmetrics wraps every ``Metric.compute()`` call in ``sync_context()`` internally
   (see ``torchmetrics/metric.py::wrapped_func``).  This means sync happens automatically
   whenever ``compute()`` is called.

2. Ludwig's override asks the registered distributed strategy for a gather function:
   - ``AccelerateStrategy`` → returns ``torchmetrics.utilities.distributed.gather_all_tensors``
   - ``LocalStrategy``      → returns ``None`` (no-op when torch.distributed is absent)

3. **Ray TorchTrainer special case** (``eval_fn`` in ``ludwig/backend/ray.py``):
   TorchTrainer always initialises ``torch.distributed`` before entering the worker
   function.  Even though ``LocalStrategy`` is registered there, ``torch.distributed`` is
   available.  The override detects this and falls back to ``gather_all_tensors`` so that
   accumulator state is all-gathered across workers before ``compute()`` runs, giving
   metrics computed over the **full** dataset rather than one worker's shard.

Common pitfall
--------------
Do NOT wrap ``metric_fn.compute()`` in an explicit ``sync_context()`` from the outside
(e.g. from ``get_metrics()``).  torchmetrics calls ``sync_context()`` internally inside
``compute()``.  A manual outer call sets ``_is_synced = True``; when ``compute()`` then
calls ``sync_context()`` again it raises::

    TorchMetricsUserError: The Metric has already been synced.

See ``test_double_sync_raises`` below for a regression test that pins this behaviour.
"""

import math
from unittest.mock import patch

import pytest
import torch
import torch.distributed
from sklearn.metrics import r2_score, roc_auc_score
from torchmetrics.utilities.exceptions import TorchMetricsUserError

from ludwig.constants import IGNORE_INDEX_TOKEN_ID, LOGITS, PROBABILITIES
from ludwig.distributed import init_dist_strategy
from ludwig.modules import metric_modules
from ludwig.modules.metric_modules import RMSEMetric
from ludwig.modules.metric_registry import get_metric_tensor_input, metric_objective_registry
from ludwig.schema.features.loss.loss import (
    BWCEWLossConfig,
    SigmoidCrossEntropyLossConfig,
    SoftmaxCrossEntropyLossConfig,
)

# Required for local testing.
init_dist_strategy("local")


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(6).float()])
def test_rmse_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.RMSEMetric()
    with metric.sync_context():
        metric.update(preds, target)
        assert output == metric.compute()


@pytest.mark.parametrize("preds", [torch.tensor([0.2, 0.3, 0.8, 0.1])])
@pytest.mark.parametrize("target", [torch.tensor([0, 0, 1, 1])])
@pytest.mark.parametrize("output", [torch.tensor(0.5)])
def test_roc_auc_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.BinaryAUROCMetric(task="binary")
    with metric.sync_context():
        metric.update(preds, target)
        assert output == metric.compute()


@pytest.mark.parametrize("preds", [torch.tensor([0.2, 0.3, 0.8, 0.1, 0.8])])
@pytest.mark.parametrize("target", [torch.tensor([0, 0, 1, 1, 0])])
@pytest.mark.parametrize("output", [torch.tensor(0.6667).float()])
def test_specificity_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.SpecificityMetric()
    with metric.sync_context():
        metric.update(preds, target)
        assert torch.isclose(output, metric.compute(), rtol=0.0001)


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(0.7527).float()])
def test_rmspe_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.RMSPEMetric()
    with metric.sync_context():
        metric.update(preds, target)
        assert torch.isclose(output, metric.compute(), rtol=0.0001)


@pytest.mark.parametrize("batch_size", [1, 3, 4])
def test_rmspe_does_not_depend_on_the_batch_size(batch_size):
    target = torch.tensor([1.0, 2.0, 4.0, 5.0])
    preds = torch.tensor([1.0, 2.0, 4.0, 15.0])  # the only error is 200 %

    metric = metric_modules.RMSPEMetric()
    for start in range(0, 4, batch_size):
        metric.update(preds[start : start + batch_size], target[start : start + batch_size])

    assert metric.compute().item() == pytest.approx(1.0)  # sqrt(2**2 / 4)


@pytest.mark.parametrize(
    "preds,target,num_outputs,output",
    [
        (torch.arange(3), torch.arange(3, 6), 1, torch.tensor(-12.5)),
        (torch.arange(6).reshape(3, 2), torch.arange(6, 12).reshape(3, 2), 2, torch.tensor(-12.5)),
    ],
)
def test_r2_score(preds: torch.Tensor, target: torch.Tensor, num_outputs: int, output: torch.Tensor):
    metric = metric_modules.R2Score(num_outputs=num_outputs)
    with metric.sync_context():
        metric.update(preds, target)
        assert metric.compute() == output


def test_r2_score_of_large_targets():
    generator = torch.Generator().manual_seed(0)
    target = 43_000 + 30 * torch.randn(10_000, generator=generator)  # e.g. dates of a spreadsheet
    preds = target + 15 * torch.randn(10_000, generator=generator)

    metric = metric_modules.R2Score()
    for preds_batch, target_batch in zip(preds.split(128), target.split(128)):
        metric.update(preds_batch, target_batch)

    assert metric.compute().item() == pytest.approx(r2_score(target.numpy(), preds.numpy()), abs=1e-4)


def test_r2_score_single_sample():
    metric = metric_modules.R2Score(num_outputs=1)
    with metric.sync_context():
        metric.update(preds=torch.tensor([0.8]), target=torch.arange(1))
        assert torch.isnan(metric.compute())


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(-21.4655).float()])
def test_bwcewl_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.LossMetric(BWCEWLossConfig())
    with metric.sync_context():
        metric.update(preds, target)
        assert torch.isclose(output, metric.compute(), rtol=0.0001)


@pytest.mark.parametrize("preds", [torch.tensor([[0.5, 0.5], [0.2, 0.8], [0.6, 0.4]])])
@pytest.mark.parametrize("target", [torch.tensor([1, 1, 0])])
@pytest.mark.parametrize("output", [torch.tensor(0.5763)])
def test_softmax_cross_entropy_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.LossMetric(SoftmaxCrossEntropyLossConfig())
    with metric.sync_context():
        metric.update(preds, target)
        assert torch.isclose(output, metric.compute(), rtol=0.0001)


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(-21.4655).float()])
def test_sigmoid_cross_entropy_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.LossMetric(SigmoidCrossEntropyLossConfig())
    with metric.sync_context():
        metric.update(preds, target)
        assert torch.isclose(output, metric.compute(), rtol=0.0001)


@pytest.mark.parametrize(
    "preds,target,output",
    [
        (
            torch.tensor([[0, 1], [3, 2], [4, 5]]),
            torch.tensor([[0, 1], [1, 2], [4, 5]]),
            torch.tensor(0.8),
        ),
        (
            torch.tensor([[0, 1, 2], [1, 3, 4], [3, 4, 5]]),
            torch.tensor([[0, 1, 2], [1, 1, 4], [3, 4, 5]]),
            torch.tensor(0.8750),
        ),
        (
            torch.tensor([[1, 5, 1, 5, 1, 5, 12, 12, 12], [10, 1, 5, 1, 5, 12, 12, 12, 12]]),
            torch.tensor([[1, 9, 5, 7, 5, 9, 13, 6, 0], [1, 9, 7, 13, 4, 7, 7, 7, 0]]),
            torch.tensor(0.05555555),
        ),
    ],
)
def test_token_accuracy_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.TokenAccuracyMetric()
    with metric.sync_context():
        metric.update(preds, target)
        assert torch.allclose(metric.compute(), output)


@pytest.mark.parametrize("name, shift", [("perplexity", 0), ("next_token_perplexity", 1)])
def test_perplexity_is_exp_of_cross_entropy(name: str, shift: int):
    torch.manual_seed(0)
    logits = 5 * torch.randn(4, 9, 50)
    target = torch.randint(1, 50, (4, 9))
    # The output feature passes each metric the tensor it was registered with.
    predictions = {LOGITS: logits, PROBABILITIES: torch.softmax(logits, -1)}
    metric = metric_modules.get_metric_cls(name)()
    metric.update(predictions[get_metric_tensor_input(name)], target)
    cross_entropy = torch.nn.functional.cross_entropy(logits[:, : 9 - shift].flatten(0, 1), target[:, shift:].flatten())
    assert metric.compute().item() == pytest.approx(cross_entropy.exp().item(), rel=1e-3)


@pytest.mark.parametrize("name, shift", [("perplexity", 0), ("next_token_perplexity", 1)])
def test_perplexity_of_several_batches_is_exp_of_mean_loss(name: str, shift: int):
    torch.manual_seed(0)
    metric = metric_modules.get_metric_cls(name)()
    losses = []
    for scale in (1, 5, 10):
        logits = scale * torch.randn(4, 9, 50)
        target = torch.randint(1, 50, (4, 9))
        metric.update(logits, target)
        losses.append(
            torch.nn.functional.cross_entropy(logits[:, : 9 - shift].flatten(0, 1), target[:, shift:].flatten())
        )
    assert metric.compute().item() == pytest.approx(torch.stack(losses).mean().exp().item(), rel=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("name", ["perplexity", "next_token_perplexity"])
def test_perplexity_of_confident_mistakes_is_finite(name: str, dtype: torch.dtype):
    logits = torch.zeros(1, 4, 50, dtype=dtype)
    logits[..., 0] = 120
    metric = metric_modules.get_metric_cls(name)()
    metric.update(logits, torch.ones(1, 4, dtype=torch.long))
    assert metric.compute().item() == pytest.approx(math.exp(120), rel=1e-3)


def test_perplexity_ignores_masked_targets():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 10)
    target = torch.randint(1, 10, (2, 6))
    target[:, 4:] = IGNORE_INDEX_TOKEN_ID
    metric = metric_modules.get_metric_cls("perplexity")(padding_id=IGNORE_INDEX_TOKEN_ID)
    metric.update(logits, target)
    expected = torch.nn.functional.cross_entropy(logits[:, :4].flatten(0, 1), target[:, :4].flatten()).exp()
    assert metric.compute().item() == pytest.approx(expected.item(), rel=1e-3)


def test_sequence_accuracy_metric():
    target = torch.tensor(
        [
            [1, 6, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 6, 5, 4, 0],
            [1, 6, 5, 4, 0],
            [1, 6, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 6, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 6, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
        ]
    )
    preds = torch.tensor(
        [
            [1, 6, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 6, 5, 4, 0],
            [1, 6, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 6, 5, 4, 0],
            [1, 6, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 6, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 6, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
            [1, 4, 5, 4, 0],
        ]
    )
    metric = metric_modules.SequenceAccuracyMetric()
    with metric.sync_context():
        metric.update(preds, target)
        assert torch.isclose(metric.compute(), torch.tensor(0.8438), rtol=0.0001)


@pytest.mark.parametrize("preds", [torch.arange(6)])
@pytest.mark.parametrize("target", [torch.tensor([0, 1, 2, 1, 4, 5]).float()])
@pytest.mark.parametrize("output", [torch.tensor(0.7500).float()])
@pytest.mark.parametrize("one_hot", [False, True])
def test_category_accuracy(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor, one_hot: bool):
    if one_hot:
        target = torch.nn.functional.one_hot(target.long(), num_classes=6).float()
    metric = metric_modules.CategoryAccuracy(num_classes=6)
    with metric.sync_context():
        metric.update(preds, target)
        assert torch.isclose(output, metric.compute(), rtol=0.0001)


@pytest.mark.parametrize("preds", [torch.arange(6)])
@pytest.mark.parametrize("target", [torch.tensor([0, 1, 2, 1, 4, 5]).float()])
@pytest.mark.parametrize("output", [torch.tensor(0.8333).float()])
@pytest.mark.parametrize("one_hot", [False, True])
def test_category_accuracy_micro(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor, one_hot: bool):
    if one_hot:
        target = torch.nn.functional.one_hot(target.long(), num_classes=6).float()
    metric = metric_modules.CategoryAccuracyMicro(num_classes=6)
    with metric.sync_context():
        metric.update(preds, target)
        assert torch.isclose(output, metric.compute(), rtol=0.0001)


@pytest.mark.parametrize(
    "preds,target,output,k",
    [
        (
            torch.tensor([[0.1, 0.9, 0], [0.3, 0.1, 0.6], [0.2, 0.5, 0.3]]),
            torch.tensor([0, 1, 2]),
            torch.tensor(0.6667).float(),
            2,
        )
    ],
)
def test_hits_at_k_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor, k: int):
    metric = metric_modules.HitsAtKMetric(num_classes=3, top_k=k)
    with metric.sync_context():
        metric.update(preds, target)
        assert torch.isclose(output, metric.compute(), rtol=0.0001)


def test_hits_at_k_counts_each_example_once():
    """The rare class 3 is never among the top 3, which concerns 1 of 10 examples."""
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]] * 10)
    target = torch.tensor([0] * 9 + [3])

    hits_at_k = metric_modules.HitsAtKMetric(num_classes=4, top_k=3)
    hits_at_k.update(logits, target)
    accuracy = metric_modules.CategoryAccuracyMicro(num_classes=4)
    accuracy.update(logits.argmax(dim=-1), target)

    assert hits_at_k.compute().item() == pytest.approx(0.9)
    assert hits_at_k.compute() >= accuracy.compute()


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(6).float()])
def test_mae_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.MAEMetric()
    with metric.sync_context():
        metric.update(preds, target)
        assert output == metric.compute()


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(36).float()])
def test_mse_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.MSEMetric()
    with metric.sync_context():
        metric.update(preds, target)
        assert output == metric.compute()


@pytest.mark.parametrize("preds", [torch.arange(6).reshape(3, 2).float()])
@pytest.mark.parametrize("target", [torch.arange(6, 12).reshape(3, 2).float()])
@pytest.mark.parametrize("output", [torch.tensor(0.7365440726280212)])
def test_mape_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.MAPEMetric()
    with metric.sync_context():
        metric.update(preds, target)
        assert output.item() == metric.compute().item()


@pytest.mark.parametrize("preds", [torch.tensor([[0, 1], [1, 1]])])
@pytest.mark.parametrize("target", [torch.tensor([[1, 0], [1, 1]])])
@pytest.mark.parametrize("output", [torch.tensor(0.5)])
def test_jaccard_metric(preds: torch.Tensor, target: torch.Tensor, output: torch.Tensor):
    metric = metric_modules.JaccardMetric()
    with metric.sync_context():
        metric.update(preds, target)
        assert output == metric.compute()


def test_char_error_rate():
    metric = metric_modules.CharErrorRateMetric()
    with metric.sync_context():
        metric.update(
            ["this is the prediction", "there is an other sample"], ["this is the reference", "there is another one"]
        )
        assert torch.isclose(torch.tensor(0.3415), metric.compute(), rtol=0.5)


# ---------------------------------------------------------------------------
# Distributed sync_context behaviour
# ---------------------------------------------------------------------------


class TestSyncContextDispatch:
    """Unit tests for the gather-function selection logic in LudwigMetric.sync_context().

    These tests validate the three dispatch paths described in the module docstring
    without requiring a real multi-process distributed environment.  The mock helpers
    simulate the two dimensions that control dispatch:

    * Whether the registered Ludwig strategy provides a gather function.
    * Whether torch.distributed is initialised.
    """

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_metric() -> RMSEMetric:
        """Fresh RMSEMetric with LocalStrategy registered (mirrors eval_fn setup)."""
        init_dist_strategy("local")
        return RMSEMetric()

    @staticmethod
    def _passthrough_gather(tensor, **kwargs):
        """Simulate gather_all_tensors on a single process: return a one-element list."""
        return [tensor]

    # ------------------------------------------------------------------
    # Path 1: LocalStrategy + no torch.distributed → sync is a no-op
    # ------------------------------------------------------------------

    def test_local_strategy_no_distributed_is_noop(self):
        """With LocalStrategy and no torch.distributed, compute() works without error."""
        metric = self._make_metric()
        preds = torch.arange(6).reshape(3, 2).float()
        target = torch.arange(6, 12).reshape(3, 2).float()
        metric.update(preds, target)
        # No distributed → sync_context is a no-op → compute() must succeed
        result = metric.compute()
        assert result == torch.tensor(6).float()

    def test_local_strategy_no_distributed_gather_fn_is_none(self):
        """With LocalStrategy and no torch.distributed, sync() receives dist_sync_fn=None."""
        metric = self._make_metric()
        with patch.object(metric, "sync") as mock_sync, patch.object(metric, "unsync"):
            with metric.sync_context():
                pass
        mock_sync.assert_called_once()
        kwargs = mock_sync.call_args[1]
        assert kwargs["dist_sync_fn"] is None, (
            "Expected no gather function when LocalStrategy is active and torch.distributed is not initialised."
        )

    # ------------------------------------------------------------------
    # Path 2: LocalStrategy + torch.distributed initialised → fallback
    # ------------------------------------------------------------------

    def test_distributed_fallback_selected_when_torch_dist_initialized(self):
        """When LocalStrategy is active but torch.distributed is initialised, sync_context should fall back to
        torchmetrics' gather_all_tensors (not None).

        This is the Ray TorchTrainer / eval_fn scenario: TorchTrainer always calls
        torch.distributed.init_process_group() before eval_fn runs, so torch.distributed.is_initialized() is True even
        though Ludwig registered LocalStrategy for the eval pass.
        """
        from torchmetrics.utilities.distributed import gather_all_tensors

        metric = self._make_metric()
        with (
            patch.object(torch.distributed, "is_available", return_value=True),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(metric, "sync") as mock_sync,
            patch.object(metric, "unsync"),
        ):
            with metric.sync_context():
                pass

        mock_sync.assert_called_once()
        kwargs = mock_sync.call_args[1]
        assert kwargs["dist_sync_fn"] is gather_all_tensors, (
            "Expected gather_all_tensors as the fallback gather function when "
            "LocalStrategy is active but torch.distributed is initialised."
        )

    def test_distributed_fallback_compute_produces_correct_result(self):
        """End-to-end: with the fallback active, compute() returns the correct value.

        We mock gather_all_tensors to be a single-process passthrough so we can exercise
        the full sync → compute path without a real distributed environment.
        """
        metric = self._make_metric()
        preds = torch.arange(6).reshape(3, 2).float()
        target = torch.arange(6, 12).reshape(3, 2).float()
        metric.update(preds, target)

        with (
            patch.object(torch.distributed, "is_available", return_value=True),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch(
                "torchmetrics.utilities.distributed.gather_all_tensors",
                side_effect=self._passthrough_gather,
            ),
        ):
            result = metric.compute()

        assert result == torch.tensor(6).float()

    # ------------------------------------------------------------------
    # Path 3: AccelerateStrategy → strategy's gather fn takes precedence
    # ------------------------------------------------------------------

    def test_accelerate_strategy_gather_fn_used_not_fallback(self):
        """When AccelerateStrategy is active its gather function is used directly, even if torch.distributed is
        also initialised."""
        from torchmetrics.utilities.distributed import gather_all_tensors

        init_dist_strategy("accelerate")
        metric = RMSEMetric()

        # Mock AccelerateStrategy.gather_all_tensors_fn to return a sentinel so we can
        # distinguish it from the torch.distributed fallback path.
        sentinel_gather = object()
        with (
            patch(
                "ludwig.distributed.accelerate.AccelerateStrategy.gather_all_tensors_fn",
                return_value=sentinel_gather,
            ),
            patch.object(torch.distributed, "is_available", return_value=True),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(metric, "sync") as mock_sync,
            patch.object(metric, "unsync"),
        ):
            with metric.sync_context():
                pass

        kwargs = mock_sync.call_args[1]
        assert kwargs["dist_sync_fn"] is sentinel_gather, (
            "Expected the strategy's gather function, not the torch.distributed fallback."
        )
        assert kwargs["dist_sync_fn"] is not gather_all_tensors

        # Restore LocalStrategy for subsequent tests.
        init_dist_strategy("local")


# ---------------------------------------------------------------------------
# Regression: double-sync raises TorchMetricsUserError
# ---------------------------------------------------------------------------


class TestDoubleSyncRegression:
    """Regression tests for the double-sync bug.

    torchmetrics calls sync_context() internally inside compute().  If an outer call to
    sync_context() is added (e.g. from get_metrics()), the metric ends up synced twice
    when torch.distributed is active, raising TorchMetricsUserError.

    This is a canary: if these tests start *passing* without the error, something has
    changed in torchmetrics' internals that removes the auto-sync inside compute() and we
    need to revisit the sync strategy.
    """

    @staticmethod
    def _passthrough_gather(tensor, **kwargs):
        return [tensor]

    def test_double_sync_raises_when_distributed_active(self):
        """Wrapping compute() in a manual sync_context() must raise when distributed is active.

        This documents WHY get_metrics() must NOT call sync_context() explicitly.
        """
        init_dist_strategy("local")
        metric = RMSEMetric()
        preds = torch.arange(6).reshape(3, 2).float()
        target = torch.arange(6, 12).reshape(3, 2).float()
        metric.update(preds, target)

        with (
            patch.object(torch.distributed, "is_available", return_value=True),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch(
                "torchmetrics.utilities.distributed.gather_all_tensors",
                side_effect=self._passthrough_gather,
            ),
        ):
            with pytest.raises(TorchMetricsUserError, match="already been synced"):
                # This is the BAD pattern: do not do this in production code.
                with metric.sync_context():  # outer sync → sets _is_synced = True
                    metric.compute()  # torchmetrics calls sync_context() again → ERROR

    def test_no_double_sync_without_explicit_outer_call(self):
        """Calling compute() directly (no outer sync_context) must NOT raise, even when distributed is active.

        This is the correct usage pattern.
        """
        init_dist_strategy("local")
        metric = RMSEMetric()
        preds = torch.arange(6).reshape(3, 2).float()
        target = torch.arange(6, 12).reshape(3, 2).float()
        metric.update(preds, target)

        with (
            patch.object(torch.distributed, "is_available", return_value=True),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch(
                "torchmetrics.utilities.distributed.gather_all_tensors",
                side_effect=self._passthrough_gather,
            ),
        ):
            # Correct pattern: just call compute() — sync happens automatically inside.
            result = metric.compute()

        assert result == torch.tensor(6).float()


def test_token_metrics_skip_masked_targets():
    """LLMs mask targets with -100 on any side, and use the ids 0 and 2 for real tokens."""
    target = torch.tensor([[-100, 0, 2], [5, 6, -100], [-100, -100, -100]])
    preds = torch.tensor([[7, 0, 2], [5, 9, 9], [1, 1, 1]])

    token_accuracy = metric_modules.TokenAccuracyMetric(padding_id=IGNORE_INDEX_TOKEN_ID)
    token_accuracy.update(preds, target)
    sequence_accuracy = metric_modules.SequenceAccuracyMetric(padding_id=IGNORE_INDEX_TOKEN_ID)
    sequence_accuracy.update(preds, target)

    assert token_accuracy.compute() == 0.75
    assert sequence_accuracy.compute() == 0.5  # the last sequence has no target at all


@pytest.mark.parametrize("batch_size", [1, 2, 5])
def test_token_metrics_do_not_depend_on_the_batch_size(batch_size):
    torch.manual_seed(0)
    logits = torch.randn(5, 6, 8)
    target = torch.randint(0, 8, (5, 6))
    for row, num_ignored in enumerate([5, 1, 0, 3, 6]):  # the last row has no target
        target[row, :num_ignored] = -100
    preds = logits.argmax(dim=-1)
    is_target = target != -100
    has_next_target = is_target[:, 1:]
    next_loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), target[:, 1:].flatten())
    assert has_next_target.any()

    token_accuracy = metric_modules.TokenAccuracyMetric(padding_id=IGNORE_INDEX_TOKEN_ID)
    sequence_accuracy = metric_modules.SequenceAccuracyMetric(padding_id=IGNORE_INDEX_TOKEN_ID)
    next_token_perplexity = metric_modules.NextTokenPerplexityMetric()
    for start in range(0, 5, batch_size):
        batch = slice(start, start + batch_size)
        token_accuracy.update(preds[batch], target[batch])
        sequence_accuracy.update(preds[batch], target[batch])
        next_token_perplexity.update(logits[batch], target[batch])

    is_right = (preds == target) | ~is_target
    assert torch.isclose(token_accuracy.compute(), (preds == target)[is_target].float().mean())
    assert torch.isclose(sequence_accuracy.compute(), is_right[:4].all(dim=1).float().mean())
    assert next_token_perplexity.compute().item() == pytest.approx(next_loss.exp().item(), rel=1e-5)


def test_jaccard_counts_each_example_once():
    metric = metric_modules.JaccardMetric()
    metric.update(torch.ones(8, 3), torch.ones(8, 3))
    metric.update(torch.ones(2, 3), torch.zeros(2, 3))
    assert metric.compute().item() == pytest.approx(0.8)


def test_anomaly_metrics_ignore_unlabeled_examples():
    scores, labels = torch.tensor([5.0, 4.0, 3.0, 2.0, 2.0, 1.0]), torch.tensor([-1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    # From a threshold of 4, 3, 2 and 1 on, the F1 scores are 2/3, 1/2, 2/3 and 4/7.
    for metric, expected in [(metric_modules.F1MaxMetric(), 2 / 3), (metric_modules.AnomalyAUROCMetric(), 4.5 / 6)]:
        metric.update(scores[:3], labels[:3])
        metric.update(scores[3:], labels[3:])
        assert metric.compute().item() == pytest.approx(expected)


@pytest.mark.parametrize("metric_cls", [metric_modules.F1MaxMetric, metric_modules.AnomalyAUROCMetric])
def test_anomaly_metrics_after_a_synchronization_between_processes(metric_cls):
    """Torchmetrics replaces the lists of a metric with tensors then."""
    metric = metric_cls()
    metric.update(torch.tensor([0.1, 0.9]), torch.tensor([0.0, 1.0]))
    metric.scores, metric.labels = torch.cat(metric.scores), torch.cat(metric.labels)
    assert metric.compute().item() == 1


@pytest.mark.parametrize("metric_cls", [metric_modules.F1MaxMetric, metric_modules.AnomalyAUROCMetric])
def test_anomaly_metrics_of_undefined_scores(metric_cls):
    metric = metric_cls()
    metric.update(torch.full((4,), torch.nan), torch.tensor([0, 0, 1, 1]))
    assert metric.compute().isnan()


def test_anomaly_auroc_of_large_scores():
    """Scores are squared distances, which have no upper limit."""
    scores = torch.tensor([50.0, 60.0, 60.0, 70.0, 900.0, 1e6])
    labels = torch.tensor([0, 0, 1, 0, 1, 1])
    metric = metric_modules.AnomalyAUROCMetric()
    metric.update(scores[:3], labels[:3])
    metric.update(scores[3:], labels[3:])
    assert metric.compute().item() == pytest.approx(roc_auc_score(labels, scores))


_METRICS_WITH_LIST_STATES = {
    "binary_roc_auc": (lambda: metric_modules.BinaryAUROCMetric(), torch.tensor([0.2, 0.9, 0.4]), [0, 1, 1]),
    "category_roc_auc": (
        lambda: metric_modules.CategoryAUROCMetric(num_classes=3),
        torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.5, 0.1, 0.4]]),
        [0, 1, 2, 2],
    ),
    "anomaly_auroc": (lambda: metric_modules.AnomalyAUROCMetric(), torch.tensor([0.2, 0.9, 0.4]), [0, 1, 1]),
}


def _compute_with_a_worker_without_examples(rank: int, metric_name: str, port: int, values) -> None:
    torch.distributed.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        from ludwig.distributed import init_dist_strategy

        init_dist_strategy("local")
        create_metric, preds, target = _METRICS_WITH_LIST_STATES[metric_name]
        metric = create_metric()
        if rank == 0:
            # Batches hold the targets in the smallest integer type that fits them.
            metric.update(preds, torch.tensor(target, dtype=torch.int8))
        values[rank] = metric.compute().item()
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("metric_name", sorted(_METRICS_WITH_LIST_STATES))
def test_metrics_synchronize_with_a_worker_without_examples(metric_name):
    """A Ray worker gets no examples if there are fewer than workers, but takes part in the synchronization."""
    import socket

    import torch.multiprocessing as mp

    with socket.socket() as free_socket:
        free_socket.bind(("127.0.0.1", 0))
        port = free_socket.getsockname()[1]
    # A spawned manager, since forking this multi-threaded process may deadlock the child.
    values = mp.get_context("spawn").Manager().dict()
    mp.spawn(_compute_with_a_worker_without_examples, args=(metric_name, port, values), nprocs=2)

    create_metric, preds, target = _METRICS_WITH_LIST_STATES[metric_name]
    expected_metric = create_metric()
    expected_metric.update(preds, torch.tensor(target))
    assert values[0] == values[1] == pytest.approx(expected_metric.compute().item())


@pytest.mark.filterwarnings("ignore:The ``compute`` method of metric")
@pytest.mark.parametrize("metric_name", sorted(_METRICS_WITH_LIST_STATES))
def test_metrics_of_no_examples_are_not_a_number(metric_name):
    """Workers evaluate no examples at all if there are fewer than workers, which have to split them equally."""
    create_metric, _, _ = _METRICS_WITH_LIST_STATES[metric_name]
    assert create_metric().compute().isnan()


def test_binary_auroc_is_not_defined_for_a_single_class():
    metric = metric_modules.BinaryAUROCMetric()
    metric.update(torch.tensor([0.2, 0.9]), torch.tensor([0, 0]))
    assert metric.compute().isnan()


def test_category_auroc_is_the_mean_over_the_classes_that_it_is_defined_for():
    """A class that no target has, or that all targets have, has no area under the curve."""
    probabilities = torch.softmax(torch.randn(8, 4, generator=torch.Generator().manual_seed(0)), dim=-1)
    target = torch.tensor([0, 1, 1, 0, 2, 2, 1, 0])  # class 3 is absent
    metric = metric_modules.CategoryAUROCMetric(num_classes=4)
    metric.update(probabilities[:5], target[:5])
    metric.update(probabilities[5:], target[5:])
    expected = sum(roc_auc_score(target == c, probabilities[:, c]) for c in range(3)) / 3
    assert metric.compute().item() == pytest.approx(expected)

    single_class = metric_modules.CategoryAUROCMetric(num_classes=4)
    single_class.update(probabilities, torch.zeros(8, dtype=torch.long))
    assert single_class.compute().isnan()


def test_mean_metrics_are_not_a_number_if_a_value_is_not():
    """The loss of a model that diverged is not a number, also if other batches have one."""
    metric = metric_modules.SMAPEMetric()
    metric.update(torch.ones(2, 3), torch.ones(2, 3))
    metric.update(torch.full((2, 3), float("nan")), torch.ones(2, 3))
    assert metric.compute().isnan()


@pytest.mark.parametrize(
    "name, best",
    [
        ("loss", 1.0),
        ("mean_squared_error", 1.0),
        ("perplexity", 1.0),
        ("next_token_perplexity", 1.0),
        ("accuracy", 3.0),
        ("reward_margin", 3.0),  # of the preference trainers, which do not register their metrics
    ],
)
def test_best_metric_value(name: str, best: float):
    assert metric_modules.get_best_metric_value(name, [2.0, 1.0, 3.0]) == best


@pytest.mark.parametrize(
    "name, objective, expected", [("custom_score", "minimize", 1.0), ("error_reduction", "maximize", 3.0)]
)
def test_reporting_and_training_use_the_same_objective(monkeypatch, name, objective, expected):
    monkeypatch.setitem(metric_objective_registry, name, objective)
    values = [2.0, 1.0, 3.0]
    assert metric_modules.get_best_metric_value(name, values) == expected
    assert metric_modules.get_best_function(name)(values) == expected
    improves = metric_modules.get_improved_fn(name)
    assert improves(expected, metric_modules.get_initial_validation_value(name))
    assert improves(expected, 2.0)
    assert not improves(2.0, expected)


def test_unknown_validation_metric_is_still_an_error():
    with pytest.raises(KeyError):
        metric_modules.get_best_function("unregistered_metric")


def test_jaccard_of_empty_sets_is_one():
    metric = metric_modules.JaccardMetric()
    metric.update(torch.zeros(2, 3), torch.tensor([[0, 0, 0], [1, 0, 0]]))
    assert metric.compute().item() == pytest.approx(0.5)


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_mase_is_relative_to_the_naive_error_of_all_examples(batch_size):
    """A flat target has no naive error, which does not make the metric explode."""
    target = torch.tensor([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0], [0.0, 2.0, 0.0], [4.0, 4.0, 4.0]])
    preds = target + torch.tensor([0.5, -0.5, 0.0])
    metric = metric_modules.MASEMetric()
    for start in range(0, len(target), batch_size):
        metric.update(preds[start : start + batch_size], target[start : start + batch_size])
    naive_errors = torch.tensor([1.0, 0.0, 2.0, 0.0])
    assert metric.compute().item() == pytest.approx(4 * (1 / 3) / naive_errors.sum().item())

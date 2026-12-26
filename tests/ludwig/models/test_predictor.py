"""Unit tests for Predictor.batch_collect_activations.

Verifies the per-batch CPU-offload accumulation pattern that avoids OOM when
collecting activations from large models over many batches.
"""

import contextlib
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch


def _make_predictor(batches, model_outputs_per_batch):
    """Build a Predictor with mocked internals.

    Args:
        batches: list of batch dicts to return from batcher.next_batch()
        model_outputs_per_batch: list of dicts (one per batch) returned by _predict_on_inputs
    """
    from ludwig.distributed.base import LocalStrategy
    from ludwig.models.base import BaseModel
    from ludwig.models.predictor import Predictor

    # Minimal mock BaseModel that satisfies isinstance check
    mock_model = MagicMock(spec=BaseModel)
    in_feat = MagicMock()
    in_feat.feature_name = "text"
    in_feat.proc_column = "text_proc"
    mock_model.input_features = {"text": in_feat}

    mock_dist_model = MagicMock()
    mock_dist_model.training = False

    predictor = Predictor.__new__(Predictor)
    predictor._batch_size = 4
    predictor._distributed = LocalStrategy()
    predictor.report_tqdm_to_ray = False
    predictor.device = "cpu"
    predictor.dist_model = mock_dist_model
    predictor.model = mock_model

    # Build batcher mock that yields batches one by one
    call_count = [0]

    def next_batch():
        b = batches[call_count[0]]
        call_count[0] += 1
        return b

    def last_batch():
        return call_count[0] >= len(batches)

    batcher = MagicMock()
    batcher.next_batch.side_effect = next_batch
    batcher.last_batch.side_effect = last_batch
    batcher.steps_per_epoch = len(batches)

    # Wrap initialize_batcher as a context manager
    @contextlib.contextmanager
    def init_batcher(*args, **kwargs):
        yield batcher

    mock_model.metrics_to_device = MagicMock()

    # Patch dataset
    predictor._dataset_mock = MagicMock()
    predictor._dataset_mock.initialize_batcher = init_batcher

    # Patch _predict_on_inputs to return successive outputs
    output_iter = iter(model_outputs_per_batch)
    predictor._predict_on_inputs = lambda inputs: next(output_iter)

    return predictor


class TestBatchCollectActivationsCPUOffload:
    def test_tensors_concatenated_across_batches(self):
        batches = [{"text_proc": np.zeros(4)} for _ in range(3)]
        per_batch = [
            {"hidden": torch.ones(4, 8)},
            {"hidden": torch.ones(4, 8) * 2},
            {"hidden": torch.ones(4, 8) * 3},
        ]
        predictor = _make_predictor(batches, per_batch)
        result = predictor.batch_collect_activations(layer_names=["hidden"], dataset=predictor._dataset_mock)
        name, tensor = result[0]
        assert name == "hidden"
        assert tensor.shape == (12, 8)  # 3 batches × 4 rows

    def test_batch1_values_in_concatenated_output(self):
        batches = [{"text_proc": np.zeros(2)} for _ in range(2)]
        per_batch = [
            {"out": torch.full((2, 3), 1.0)},
            {"out": torch.full((2, 3), 9.0)},
        ]
        predictor = _make_predictor(batches, per_batch)
        result = predictor.batch_collect_activations(layer_names=["out"], dataset=predictor._dataset_mock)
        _, tensor = result[0]
        assert tensor[0, 0].item() == pytest.approx(1.0)
        assert tensor[2, 0].item() == pytest.approx(9.0)

    def test_output_tensors_are_on_cpu(self):
        """Result tensors must be on CPU regardless of where they were produced."""
        batches = [{"text_proc": np.zeros(2)} for _ in range(2)]
        per_batch = [
            {"layer": torch.ones(2, 4)},  # already CPU in test; accumulation must stay CPU
            {"layer": torch.ones(2, 4) * 2},
        ]
        predictor = _make_predictor(batches, per_batch)
        result = predictor.batch_collect_activations(layer_names=["layer"], dataset=predictor._dataset_mock)
        _, tensor = result[0]
        assert tensor.device.type == "cpu"

    def test_non_tensor_values_collected_as_lists(self):
        batches = [{"text_proc": np.zeros(2)} for _ in range(2)]
        per_batch = [
            {"used_tokens": 10},
            {"used_tokens": 20},
        ]
        predictor = _make_predictor(batches, per_batch)
        result = predictor.batch_collect_activations(layer_names=["used_tokens"], dataset=predictor._dataset_mock)
        name, values = result[0]
        assert name == "used_tokens"
        assert values == [10, 20]

    def test_bucketing_field_raises(self):
        from ludwig.models.predictor import Predictor

        predictor = Predictor.__new__(Predictor)
        predictor._distributed = MagicMock()
        predictor._distributed.rank.return_value = 0
        with pytest.raises(ValueError, match="BucketedBatcher"):
            predictor.batch_collect_activations(
                layer_names=["x"],
                dataset=MagicMock(),
                bucketing_field="some_field",
            )


def test_overall_stats_of_features_whose_names_share_a_prefix():
    """The columns of a feature `y_2` do not belong to a feature `y`, and Dask computes the statistics of all rows."""
    import pandas as pd

    from ludwig.features.binary_feature import BinaryOutputFeature
    from ludwig.features.category_feature import CategoryOutputFeature
    from ludwig.models.predictor import calculate_overall_stats

    dd = pytest.importorskip("dask.dataframe")

    def feature(feature_cls, name):
        feature = MagicMock(feature_name=name, proc_column=f"{name}_proc")
        feature.overall_stats_inputs = feature_cls.overall_stats_inputs
        feature.calculate_overall_stats = feature_cls.calculate_overall_stats
        return feature

    output_features = {"y": feature(BinaryOutputFeature, "y"), "y_2": feature(CategoryOutputFeature, "y_2")}
    predictions = pd.DataFrame(
        {
            "y_predictions": [True, False, True, True],
            "y_probabilities": [0.9, 0.2, 0.6, 0.7],
            "y_2_predictions": [0, 1, 2, 2],
            "y_2_probabilities": [[1.0, 0.0, 0.0]] * 4,
        }
    )
    dataset = pd.DataFrame({"y_proc": [True, False, False, True], "y_2_proc": [0, 1, 2, 1]})
    metadata = {"y": {}, "y_2": {"idx2str": ["a", "b", "c"]}}

    expected = calculate_overall_stats(output_features, predictions, dataset, metadata)
    stats = calculate_overall_stats(
        output_features, dd.from_pandas(predictions, npartitions=2), dd.from_pandas(dataset, npartitions=2), metadata
    )

    assert expected["y"]["confusion_matrix"] == [[1, 1], [0, 2]]
    assert expected["y_2"]["confusion_matrix"] == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]
    assert stats["y"]["confusion_matrix"] == expected["y"]["confusion_matrix"]
    assert stats["y_2"]["confusion_matrix"] == expected["y_2"]["confusion_matrix"]

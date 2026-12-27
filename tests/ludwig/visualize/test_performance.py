from unittest import mock

import numpy as np
import pandas as pd
import pytest

from ludwig.visualize import compare_classifiers_performance_subset
from ludwig.visualize._utils import _convert_ground_truth

LABELS = ["a", "b", "c", "d"]
METADATA = {"label": {"str2idx": {label: idx for idx, label in enumerate(LABELS)}, "idx2str": LABELS}}

# The 3 most probable classes are 1, 2 and 3 for the first example, and 0, 1 and 2 for the others.
PROBABILITIES = np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1], [0.3, 0.4, 0.2, 0.1], [0.3, 0.2, 0.4, 0.1]])


def _plotted_metrics_and_names(ground_truth, probabilities_per_model, **kwargs):
    with mock.patch("ludwig.visualize.performance.visualization_utils.compare_classifiers_plot") as plot:
        compare_classifiers_performance_subset(
            probabilities_per_model, np.array(ground_truth), METADATA, "label", labels_limit=0, **kwargs
        )
    (accuracies, hits_at_ks), _, names = plot.call_args.args
    return accuracies, hits_at_ks, names


def test_performance_subset_hits_at_k():
    accuracies, hits_at_ks, names = _plotted_metrics_and_names(
        [3, 0, 1, 3], [PROBABILITIES, PROBABILITIES], top_n_classes=[4], subset="ground_truth", model_names=["m1", "m2"]
    )

    # Only the last label is not one of the 3 most probable classes of its example.
    assert accuracies == [3 / 4, 3 / 4]
    assert hits_at_ks == [3 / 4, 3 / 4]
    assert names == ["m1", "m2"]


@pytest.mark.parametrize(
    "model_names,expected_names",
    [(None, ["0 (50.00%)"]), ("m1", ["m1 (50.00%)"]), (["m1"], ["m1 (50.00%)"])],
)
def test_performance_subset_predictions_model_names(model_names, expected_names):
    _, _, names = _plotted_metrics_and_names(
        [3, 0, 1, 3], [PROBABILITIES], top_n_classes=[2], subset="predictions", model_names=model_names
    )

    assert names == expected_names
    assert model_names in (None, "m1", ["m1"])  # the list of the caller is not changed


@pytest.mark.parametrize("labels", [[-1, 1], [0, -1], [0, 1], [False, True]])
def test_ground_truth_of_binary_feature_with_number_labels(labels):
    ground_truth, positive_label = _convert_ground_truth(pd.Series(labels), {}, None, 1)

    assert ground_truth.tolist() == [0, 1]
    assert positive_label == 1

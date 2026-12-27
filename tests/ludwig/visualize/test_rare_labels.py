from unittest import mock

import numpy as np
import pytest

from ludwig import visualize

LABELS = ["a", "b", "c", "d"]
METADATA = {"label": {"str2idx": {label: idx for idx, label in enumerate(LABELS)}, "idx2str": LABELS}}
GROUND_TRUTH = [0, 1, 2, 3, 0, 1]
PROBABILITIES = [
    [0.4, 0.3, 0.2, 0.1],
    [0.3, 0.4, 0.2, 0.1],
    [0.2, 0.2, 0.3, 0.3],
    [0.1, 0.2, 0.3, 0.4],
    [0.4, 0.1, 0.2, 0.3],
    [0.1, 0.5, 0.2, 0.2],
]


@pytest.mark.parametrize(
    "function,plot,kwargs",
    [
        ("calibration_1_vs_all", "calibration_plot", {"top_n_classes": [2]}),
        ("calibration_multiclass", "calibration_plot", {}),
        ("compare_classifiers_performance_from_prob", "compare_classifiers_plot", {"top_n_classes": [2]}),
        ("compare_classifiers_performance_changing_k", "compare_classifiers_line_plot", {"top_k": 2}),
        ("confidence_thresholding", "confidence_filtering_plot", {}),
        ("confidence_thresholding_data_vs_acc", "confidence_filtering_data_vs_acc_plot", {}),
    ],
)
def test_rare_labels_do_not_change_arguments(function, plot, kwargs):
    ground_truth = np.array(GROUND_TRUTH)
    probabilities = np.array(PROBABILITIES)
    probabilities_per_model = [probabilities]

    with (
        mock.patch(f"ludwig.utils.visualization_utils.{plot}"),
        mock.patch("ludwig.utils.visualization_utils.brier_plot"),
        mock.patch("ludwig.utils.visualization_utils.compare_classifiers_plot"),
        mock.patch("ludwig.utils.visualization_utils.predictions_distribution_plot"),
    ):
        getattr(visualize, function)(
            probabilities_per_model, ground_truth, METADATA, "label", labels_limit=1, model_names=["m1"], **kwargs
        )

    assert probabilities_per_model[0] is probabilities
    np.testing.assert_array_equal(probabilities, PROBABILITIES)
    np.testing.assert_array_equal(ground_truth, GROUND_TRUTH)


def test_confidence_thresholding_subset_per_class_rare_probabilities():
    # The model is right for both examples: the classes 1, 2 and 3 have 0.45 together, and class 0 has 0.55.
    ground_truth = np.array([0, 0])
    probabilities = np.array([[0.55, 0.15, 0.15, 0.15], [0.55, 0.15, 0.15, 0.15]])

    with mock.patch("ludwig.utils.visualization_utils.confidence_filtering_data_vs_acc_plot") as plot:
        for _ in range(2):
            visualize.confidence_thresholding_data_vs_acc_subset_per_class(
                [probabilities],
                ground_truth,
                METADATA,
                "label",
                top_n_classes=[1],
                labels_limit=1,
                subset="ground_truth",
                model_names=["m1"],
            )

    # The accuracy at threshold 0 must be the same in both plots.
    assert [call.args[0][0][0] for call in plot.call_args_list] == [1.0, 1.0]

from copy import deepcopy

import pandas as pd
import pytest
import torch

from ludwig.backend import LOCAL_BACKEND
from ludwig.constants import CORN, ENCODER, ENCODER_OUTPUT, LOGITS, PREDICTIONS, PROBABILITIES, TYPE
from ludwig.error import InputDataError
from ludwig.features.category_feature import (
    _CategoryPredict,
    _CategoryPreprocessing,
    CategoryFeatureMixin,
    CategoryInputFeature,
    order_classes,
)
from ludwig.schema.features.category_feature import ECDCategoryInputFeatureConfig, ECDCategoryOutputFeatureConfig
from ludwig.schema.features.preprocessing.category import CategoryOutputPreprocessingConfig
from ludwig.schema.utils import load_config_with_kwargs
from ludwig.utils.strings_utils import UNKNOWN_SYMBOL
from ludwig.utils.torch_utils import get_torch_device
from ludwig.visualize._utils import _get_label_indices, _vectorize_ground_truth

BATCH_SIZE = 2
DEVICE = get_torch_device()


@pytest.fixture(scope="module")
def category_config():
    return {
        "name": "category_column_name",
        "type": "category",
        "tied": None,
        "encoder": {
            "embedding_size": 256,
            "embeddings_on_cpu": False,
            "pretrained_embeddings": None,
            "embeddings_trainable": True,
            "dropout": 0.0,
            "vocab": ["a", "b", "c"],
            "embedding_initializer": None,
        },
    }


@pytest.mark.parametrize("encoder", ["dense", "sparse"])
def test_category_input_feature(
    category_config: dict,
    encoder: str,
) -> None:
    # setup image input feature definition
    category_def = deepcopy(category_config)
    category_def[ENCODER][TYPE] = encoder
    if encoder == "sparse":
        del category_def[ENCODER]["embedding_size"]  # one-hot embeddings have the size of the vocabulary

    # ensure no exceptions raised during build
    category_config, _ = load_config_with_kwargs(ECDCategoryInputFeatureConfig, category_def)
    input_feature_obj = CategoryInputFeature(category_config).to(DEVICE)

    # check one forward pass through input feature
    input_tensor = torch.randint(0, 3, size=(BATCH_SIZE,), dtype=torch.int32).to(DEVICE)

    encoder_output = input_feature_obj(input_tensor)
    assert encoder_output[ENCODER_OUTPUT].shape == (BATCH_SIZE, *input_feature_obj.output_shape)


def _preprocess_colors(values: list[str], preprocessing: dict, metadata: dict | None = None) -> tuple[list[str], dict]:
    """Returns the labels that the values are encoded as, and the metadata."""
    column = pd.Series(values, name="color")
    if metadata is None:
        metadata = CategoryFeatureMixin.get_feature_meta({}, column, preprocessing, LOCAL_BACKEND, True)
    indices = CategoryFeatureMixin.feature_data(LOCAL_BACKEND, column, metadata, preprocessing)
    return [metadata["idx2str"][index] for index in indices], metadata


@pytest.mark.parametrize("most_common", [1, 10])
def test_lowercase_merges_categories(most_common: int):
    preprocessing = {"lowercase": True, "most_common": most_common}
    labels, metadata = _preprocess_colors(["Red", "red ", "RED", "Blue"], preprocessing)
    assert labels == ["red", "red", "red", "blue" if most_common > 1 else UNKNOWN_SYMBOL]
    assert metadata["str2freq"]["red"] == 3

    # The preprocessing of an exported model has to agree.
    module = torch.jit.script(_CategoryPreprocessing({**metadata, "preprocessing": preprocessing}))
    assert [metadata["idx2str"][index] for index in module(["rED", "red"])] == ["red", "red"]


def test_categories_keep_their_case_by_default():
    labels, _ = _preprocess_colors(["Red", "red"], {"lowercase": False, "most_common": 10})
    assert labels == ["Red", "red"]


def test_lowercase_keeps_labels_of_earlier_versions():
    # Earlier versions ignored `lowercase`, so the labels of their models can have capital letters.
    metadata = {"idx2str": ["Red", "red"], "str2idx": {"Red": 0, "red": 1}, "str2freq": {"Red": 1, "red": 1}}
    metadata["vocab_size"] = 2
    labels, _ = _preprocess_colors(["Red", "red", "RED"], {"lowercase": True, "most_common": 10}, metadata)
    assert labels == ["Red", "red", "red"]


def test_lowercase_keeps_the_unknown_symbol():
    labels, _ = _preprocess_colors(["Red", UNKNOWN_SYMBOL], {"lowercase": True, "most_common": 10})
    assert labels == ["red", UNKNOWN_SYMBOL]


def test_visualizations_find_lowercase_labels():
    str2idx = {"red": 0, "blue": 1}
    ground_truth = pd.Series(["Red", "BLUE", "red"])
    label_indices = _get_label_indices({"str2idx": str2idx, "preprocessing": {"lowercase": True}})
    assert _vectorize_ground_truth(ground_truth, label_indices).tolist() == [0, 1, 0]
    with pytest.raises(KeyError):
        _get_label_indices({"str2idx": str2idx, "preprocessing": {"lowercase": False}})["Red"]


@pytest.mark.parametrize(
    "ground_truth",
    [["1", "2", "3"], [1, 2, 3], [1.0, 2.0, 3.0], [" 1", "2.0", 3]],
    ids=["strings", "integers", "floats", "mixed"],
)
def test_visualizations_find_number_labels(ground_truth: list):
    # The vocabulary is ordered by frequency, so the indices of the labels aren't the labels.
    str2idx = {UNKNOWN_SYMBOL: 0, "3": 1, "1": 2, "2": 3}
    label_indices = _get_label_indices({"str2idx": str2idx, "preprocessing": {"lowercase": False}})
    assert _vectorize_ground_truth(pd.Series(ground_truth), label_indices).tolist() == [2, 3, 1]

    # Labels of a feature trained on floats, because its column had a missing value.
    label_indices = _get_label_indices({"str2idx": {"3.0": 0, "1.0": 1, "2.0": 2}})
    assert _vectorize_ground_truth(pd.Series(ground_truth), label_indices).tolist() == [1, 2, 0]


@pytest.mark.parametrize(
    "trained, values, expected",
    [
        (["1.0", "2.0", "-3.0"], ["1", "2", "-3"], ["1.0", "2.0", "-3.0"]),
        (["1", "2", "-3"], ["1.0", "2.0", "-3.0"], ["1", "2", "-3"]),
        # An exact match comes first, and only numbers have two forms.
        (["a", "a", "3", "3.0", "v1.0"], ["3", "3.0", "v1"], ["3", "3.0", "a"]),
    ],
)
def test_number_labels_match_integers_and_floats(trained: list[str], values: list[str], expected: list[str]):
    _, metadata = _preprocess_colors(trained, {"most_common": 10})
    labels, _ = _preprocess_colors(values, {"most_common": 10}, metadata)
    assert labels == expected

    # _CategoryPreprocessing has to agree.
    module = torch.jit.script(_CategoryPreprocessing(metadata))
    assert [metadata["idx2str"][index] for index in module(values)] == expected


@pytest.mark.parametrize("last_logit", [-10.0, 0.0, 10.0])
def test_corn_predictions_ignore_the_untrained_logit(last_logit: float):
    # The CORN loss trains num_classes - 1 logits: P(label > 0), P(label > 1 | label > 0), ...
    thresholds = torch.logit(torch.tensor([[0.2, 0.5, 0.5], [0.9, 0.4, 0.5], [0.9, 0.9, 0.2], [0.9, 0.9, 0.9]]))
    logits = torch.cat([thresholds, torch.full((4, 1), last_logit)], dim=1)

    predict = _CategoryPredict(use_cumulative_probs=True, loss_type=CORN)
    outputs = predict({f"category::{LOGITS}": logits}, "category")

    assert outputs[PREDICTIONS].tolist() == [0, 1, 2, 3]
    expected = [
        [0.8, 0.1, 0.05, 0.05],
        [0.1, 0.54, 0.18, 0.18],
        [0.1, 0.09, 0.648, 0.162],
        [0.1, 0.09, 0.081, 0.729],
    ]
    assert torch.allclose(outputs[PROBABILITIES], torch.tensor(expected))


@pytest.mark.parametrize(
    "class_order, classes, expected",
    [
        ("frequency", ["10", "9", "2"], ["10", "9", "2"]),
        ("value", [UNKNOWN_SYMBOL, "10", "9", "-2.5"], [UNKNOWN_SYMBOL, "-2.5", "9", "10"]),
        ("value", ["mid", "low", "high"], ["high", "low", "mid"]),
        (["low", "mid", "high", "extreme"], ["mid", "low", "high"], ["low", "mid", "high", "extreme"]),
    ],
)
def test_order_of_classes(class_order, classes, expected):
    assert order_classes(classes, class_order, "level") == expected


def test_order_of_classes_has_to_be_complete():
    with pytest.raises(InputDataError, match="lacks these classes of the dataset: .'high'."):
        order_classes(["low", "high"], ["low", "mid"], "level")


@pytest.mark.parametrize(
    "loss, class_order, expected",
    [("softmax_cross_entropy", None, None), ("corn", None, "value"), ("corn", [1, 2], ["1", "2"])],
)
def test_corn_loss_needs_ordered_classes(loss, class_order, expected):
    config = {"name": "level", "type": "category", "loss": {"type": loss}}
    config["preprocessing"] = {"class_order": class_order}
    assert ECDCategoryOutputFeatureConfig.model_validate(config).preprocessing.class_order == expected


@pytest.mark.parametrize("class_order", ["size", ["a", "a"]])
def test_invalid_class_order(class_order):
    with pytest.raises(ValueError, match="class_order"):
        CategoryOutputPreprocessingConfig(class_order=class_order)

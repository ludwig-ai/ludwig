import pytest
import torch

from ludwig.constants import ENCODER, ENCODER_OUTPUT
from ludwig.features.binary_feature import BinaryFeatureMixin, BinaryInputFeature, BinaryOutputFeature
from ludwig.schema.features.binary_feature import BinaryInputFeatureConfig, BinaryOutputFeatureConfig
from ludwig.schema.utils import load_config_with_kwargs
from ludwig.utils.torch_utils import get_torch_device

BATCH_SIZE = 2
BINARY_W_SIZE = 1
DEVICE = get_torch_device()


@pytest.fixture(scope="module")
def binary_config():
    return {
        "name": "binary_feature",
        "type": "binary",
    }


@pytest.mark.parametrize("encoder", ["passthrough", "dense"])
def test_binary_input_feature(binary_config: dict, encoder: str):
    binary_config.update({ENCODER: {"type": encoder}})
    binary_config, _ = load_config_with_kwargs(BinaryInputFeatureConfig, binary_config)
    binary_input_feature = BinaryInputFeature(binary_config).to(DEVICE)

    binary_tensor = binary_input_feature.create_sample_input(batch_size=BATCH_SIZE).to(DEVICE)
    assert binary_tensor.shape == torch.Size([BATCH_SIZE])
    assert binary_tensor.dtype == torch.bool

    encoder_output = binary_input_feature(binary_tensor)

    assert encoder_output[ENCODER_OUTPUT].shape[1:] == binary_input_feature.output_shape


def test_binary_output_feature():
    binary_output_config = {
        "name": "binary_feature",
        "type": "binary",
        "input_size": BINARY_W_SIZE,
        "decoder": {"type": "regressor"},
        "loss": {
            "type": "binary_weighted_cross_entropy",
            "positive_class_weight": 1,
            "robust_lambda": 0,
            "confidence_penalty": 0,
        },
    }
    binary_output_config, _ = load_config_with_kwargs(BinaryOutputFeatureConfig, binary_output_config)
    binary_output_feature = BinaryOutputFeature(binary_output_config, {}).to(DEVICE)
    combiner_outputs = dict()
    combiner_outputs["combiner_output"] = torch.randn([BATCH_SIZE, BINARY_W_SIZE], dtype=torch.float32).to(DEVICE)

    binary_output = binary_output_feature(combiner_outputs, {})

    assert "last_hidden" in binary_output
    assert "logits" in binary_output
    assert binary_output["logits"].size() == torch.Size([BATCH_SIZE])


def test_binary_output_feature_without_positive_class_weight():
    binary_output_config = {
        "name": "binary_feature",
        "type": "binary",
        "input_size": BINARY_W_SIZE,
        "decoder": {"type": "regressor"},
        "loss": {
            "type": "binary_weighted_cross_entropy",
            "positive_class_weight": None,
            "robust_lambda": 0,
            "confidence_penalty": 0,
        },
    }
    binary_output_config, _ = load_config_with_kwargs(BinaryOutputFeatureConfig, binary_output_config)
    binary_output_feature = BinaryOutputFeature(binary_output_config, {}).to(DEVICE)
    combiner_outputs = {}
    combiner_outputs["combiner_output"] = torch.randn([BATCH_SIZE, BINARY_W_SIZE], dtype=torch.float32).to(DEVICE)

    binary_output = binary_output_feature(combiner_outputs, {})

    assert "last_hidden" in binary_output
    assert "logits" in binary_output
    assert binary_output["logits"].size() == torch.Size([BATCH_SIZE])


def test_threshold_of_binary_output_feature_decides_the_predicted_class_everywhere():
    """Metrics and the probability of the predicted class follow the threshold, as the predictions do."""
    import pandas as pd

    from ludwig.constants import PREDICTIONS, PROBABILITIES
    from ludwig.distributed import init_dist_strategy

    init_dist_strategy("local")
    config, _ = load_config_with_kwargs(
        BinaryOutputFeatureConfig,
        {
            "name": "label",
            "type": "binary",
            "input_size": 1,
            "threshold": 0.8,
            "decoder": {"type": "regressor"},
        },
    )
    feature = BinaryOutputFeature(config, {})
    probabilities = torch.tensor([0.9, 0.7, 0.6, 0.1])
    feature.update_metrics(
        torch.tensor([True, True, False, False]),
        {PREDICTIONS: probabilities >= 0.8, PROBABILITIES: probabilities, "logits": torch.logit(probabilities)},
    )
    metrics = feature.get_metrics()
    assert metrics["precision"] == 1.0  # only 0.9 is positive
    assert metrics["recall"] == 0.5
    assert metrics["specificity"] == 1.0

    result = feature.postprocess_predictions(pd.DataFrame({"label_probabilities": probabilities.tolist()}), {})
    assert result["label_probability"].tolist() == pytest.approx([0.9, 0.3, 0.4, 0.9])


@pytest.mark.parametrize("labels", [[-1, 1], [-1.0, 1.0], ["-1", "1"], [0, -1], [0, 1], [0, 5], [False, True]])
def test_number_labels_of_binary_feature(labels):
    """-1 is False, as it is for str2bool and for the type inference of AutoML, unless the other label is 0."""
    import pandas as pd

    from ludwig.backend import LOCAL_BACKEND

    column = BinaryFeatureMixin.cast_column(pd.Series(labels * 2), LOCAL_BACKEND)

    assert column.tolist() == [False, True, False, True]


def test_scripted_preprocessing_of_binary_feature_reads_minus_one_as_false():
    preprocessing = torch.jit.script(BinaryInputFeature.create_preproc_module({}))

    assert preprocessing(torch.tensor([-1, 0, 1])).tolist() == [0.0, 0.0, 1.0]


@pytest.mark.parametrize(
    "values,strategy,expected",
    [
        (["yes", None], "fill_with_false", [True, False]),
        (["X", None], "fill_with_false", [True, False]),
        ([1.0, None], "fill_with_false", [True, False]),
        ([True, None], "fill_with_false", [True, False]),
        (["no", None], "fill_with_false", [False, False]),
        (["no", None], "fill_with_true", [False, True]),
        (["X", None], "fill_with_true", [False, True]),
        (["yes", "yes"], "fill_with_false", [True, True]),
        (["X", "X"], "fill_with_false", [True, True]),
        (["human", "bot", None], "fill_with_false", [False, True, False]),
        (["human", "bot", None], "fill_with_true", [False, True, True]),
        (["x", "no", None], "fill_with_false", [True, False, False]),
        (["maybe", "yes", None], "fill_with_false", [False, True, False]),
        ([0.0, 5.0, None], "fill_with_false", [False, True, False]),
        ([-1.0, 0.0, None], "fill_with_false", [True, False, False]),
    ],
)
def test_missing_values_of_binary_feature(values, strategy, expected):
    import pandas as pd

    from ludwig.api import LudwigModel

    df = pd.DataFrame({"flag": values * 10, "y": range(len(values) * 10), "split": 0})
    config = {
        "input_features": [{"name": "flag", "type": "binary", "preprocessing": {"missing_value_strategy": strategy}}],
        "output_features": [{"name": "y", "type": "number"}],
        "preprocessing": {"split": {"type": "fixed"}},
    }

    training_set = LudwigModel(config).preprocess(df).training_set.to_df()

    assert training_set.filter(like="flag_").iloc[: len(values), 0].tolist() == expected


@pytest.mark.parametrize(
    "label,fill_value,expected",
    [
        ("yes", "False", {"yes": True, "False": False}),
        ("X", "False", {"X": True, "False": False}),
        ("X", "True", {"X": False, "True": True}),
        ("X", None, {"X": True}),
    ],
)
def test_binary_feature_without_missing_values_can_read_them_later(label, fill_value, expected):
    import pandas as pd

    from ludwig.backend import LOCAL_BACKEND

    column = pd.Series([label, label], dtype=object)
    parameters = {"fallback_true_label": None, "computed_fill_value": fill_value}

    metadata = BinaryFeatureMixin.get_feature_meta({}, column, parameters, LOCAL_BACKEND, is_input_feature=True)

    assert metadata["str2bool"] == expected


@pytest.mark.parametrize(
    "labels,fallback_true_label,expected",
    [
        (["yes"], None, ["False", "yes"]),
        (["no"], None, ["no", "True"]),
        (["X"], None, ["False", "X"]),
        (["human"], "bot", ["human", "bot"]),
        (["bot"], "bot", ["False", "bot"]),
        (["yes", "true"], None, ["False", "yes"]),
        (["yes", "no"], None, ["no", "yes"]),
        (["bot", "human"], None, ["human", "bot"]),
        (["bot", "human"], "human", ["bot", "human"]),
    ],
)
def test_binary_feature_has_a_label_for_both_values(labels, fallback_true_label, expected):
    import pandas as pd

    from ludwig.backend import LOCAL_BACKEND

    column = pd.Series(labels * 2, dtype=object)

    metadata = BinaryFeatureMixin.get_feature_meta(
        {}, column, {"fallback_true_label": fallback_true_label}, LOCAL_BACKEND, is_input_feature=False
    )

    assert metadata["bool2str"] == expected


def test_predict_with_one_label_in_training_data(tmp_path):
    import numpy as np
    import pandas as pd

    from ludwig.api import LudwigModel

    df = pd.DataFrame({"x": range(40), "y": "yes"})
    config = {
        "input_features": [{"name": "x", "type": "number"}],
        "output_features": [{"name": "y", "type": "binary"}],
        "trainer": {"epochs": 1, "batch_size": 8},
    }
    model = LudwigModel(config)
    with pytest.warns(UserWarning, match="Binary target 'y' contains only 'yes' in the training set"):
        model.train(df, output_directory=str(tmp_path), skip_save_processed_input=True)

    predictions, _ = model.predict(df[["x"]], skip_save_predictions=True)

    expected = ["yes" if p >= 0.5 else "False" for p in predictions["y_probabilities_yes"]]
    assert predictions["y_predictions"].tolist() == expected
    np.testing.assert_allclose(predictions["y_probabilities_False"], 1 - predictions["y_probabilities_yes"])


@pytest.mark.parametrize("label,value", [("yes", True), ("no", False)])
def test_predict_with_saved_single_label_metadata(label, value):
    import pandas as pd

    from ludwig.distributed import init_dist_strategy

    init_dist_strategy("local")
    config, _ = load_config_with_kwargs(
        BinaryOutputFeatureConfig, {"name": "y", "type": "binary", "input_size": 1, "decoder": {"type": "regressor"}}
    )
    feature = BinaryOutputFeature(config, {})
    metadata = {"str2bool": {label: value}, "bool2str": [label]}
    result = pd.DataFrame({"y_predictions": [False, True], "y_probabilities": [0.25, 0.75]})
    predictions = feature.postprocess_predictions(result, metadata)
    expected = ["False", "yes"] if value else ["no", "True"]
    assert predictions["y_predictions"].tolist() == expected
    assert predictions[f"y_probabilities_{label}"].tolist() == ([0.25, 0.75] if value else [0.75, 0.25])
    assert metadata["bool2str"] == [label]

    module = torch.jit.script(feature.create_postproc_module(metadata))
    tensors = {"y::predictions": torch.tensor([False, True]), "y::probabilities": torch.tensor([0.25, 0.75])}
    assert module(tensors, "y")["predictions"] == expected


def test_warn_only_for_single_class_binary_training_output(tmp_path):
    import warnings

    import pandas as pd

    from ludwig.api import kfold_cross_validate

    # Only the fold holding out the sole fraud case lacks positives in training.
    df = pd.DataFrame({"x": range(60), "fraud": [0] * 59 + [1], "paid": [0, 1] * 30})
    config = {
        "input_features": [{"name": "x", "type": "number"}],
        "output_features": [{"name": "fraud", "type": "binary"}, {"name": "paid", "type": "binary"}],
        "trainer": {"epochs": 1, "batch_size": 8},
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, indices = kfold_cross_validate(
            num_folds=3,
            config=config,
            dataset=df,
            output_directory=str(tmp_path),
            skip_save_processed_input=True,
            skip_save_predictions=True,
        )
    fold = next(name for name, split in indices.items() if 59 in split["test_indices"])
    messages = [str(w.message) for w in caught if "Binary target" in str(w.message)]
    assert len(messages) == 1
    assert f"Binary target 'fraud' contains only False in training fold {fold.removeprefix('fold_')}" in messages[0]
    assert "no positive examples" in messages[0]

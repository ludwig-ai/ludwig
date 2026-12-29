import copy

import numpy as np
import pandas as pd
import pytest
import torch

from ludwig.backend import LOCAL_BACKEND
from ludwig.constants import ENCODER, ENCODER_OUTPUT, TYPE
from ludwig.features.timeseries_feature import (
    _TimeseriesPreprocessing,
    create_time_delay_embedding,
    incremental_time_delay_embedding,
    TimeseriesFeatureMixin,
    TimeseriesInputFeature,
)
from ludwig.schema.features.timeseries_feature import TimeseriesInputFeatureConfig
from ludwig.schema.utils import load_config_with_kwargs
from ludwig.utils.torch_utils import get_torch_device

SEQ_SIZE = 2
TIMESERIES_W_SIZE = 1
EMBEDDING_SIZE = 5
DEVICE = get_torch_device()


@pytest.fixture(scope="module")
def timeseries_config():
    return {
        "name": "timeseries_12",
        "type": "timeseries",
        "encoder": {
            "embedding_size": EMBEDDING_SIZE,
            "max_sequence_length": SEQ_SIZE,
            "output_size": 8,
        },
    }


# The parameters that only some of the encoders take.
ENCODER_PARAMETERS = {
    "rnn": {"state_size": 8},
    "stacked_cnn": {"num_filters": 8},
    "parallel_cnn": {"num_filters": 8},
}


@pytest.mark.parametrize("encoder", ["rnn", "stacked_cnn", "parallel_cnn"])
def test_timeseries_input_feature(timeseries_config: dict, encoder: str) -> None:
    timeseries_config = copy.deepcopy(timeseries_config)
    timeseries_config[ENCODER].update({TYPE: encoder, **ENCODER_PARAMETERS[encoder]})

    timeseries_config, _ = load_config_with_kwargs(TimeseriesInputFeatureConfig, timeseries_config)
    timeseries_input_feature = TimeseriesInputFeature(timeseries_config).to(DEVICE)
    timeseries_tensor = torch.randn([SEQ_SIZE, TIMESERIES_W_SIZE], dtype=torch.float32).to(DEVICE)
    encoder_output = timeseries_input_feature(timeseries_tensor)
    assert encoder_output[ENCODER_OUTPUT].shape[1:] == timeseries_input_feature.output_shape


@pytest.mark.parametrize("size, chunk", [(1, 0.0), (2, [4, 5, 6]), (5, [4, 5])])
def test_incremental_embedding_matches_full_window(size, chunk):
    history = np.array([1, 2, 3], dtype=np.float32)
    actual = incremental_time_delay_embedding(
        np.asarray(chunk) if isinstance(chunk, list) else chunk, history[-size:], size, -1.0
    )
    expected = create_time_delay_embedding(pd.Series(np.append(history, chunk)), size, 0, -1, LOCAL_BACKEND)
    np.testing.assert_array_equal(actual, expected.iloc[-1])
    assert actual.dtype == np.float32


@pytest.mark.parametrize("padding", ["right", "left"])
def test_timeseries_preprocessing_nan_matches_build_matrix(padding):
    column = pd.Series(["1.5 NaN 3", "4 nan", "7"])
    expected = TimeseriesFeatureMixin.build_matrix(column, "space", 3, 42.0, padding, LOCAL_BACKEND)
    metadata = {
        "preprocessing": {"tokenizer": "space", "padding": padding, "padding_value": 42.0, "computed_fill_value": ""},
        "max_timeseries_length": 3,
    }
    module = torch.jit.script(_TimeseriesPreprocessing(metadata))
    np.testing.assert_array_equal(module(column.tolist()).numpy(), np.stack(expected.tolist()))


@pytest.mark.parametrize("padding", ["right", "left"])
def test_timeseries_preprocessing_of_tensors_fills_nan_like_strings(padding):
    """Tensor rows are preprocessed like the same rows as strings: NaN within a row is padded, a row of only NaN is a
    missing value, and the matrix has the maximum length also when every row is shorter."""
    metadata = {
        "preprocessing": {
            "tokenizer": "space",
            "padding": padding,
            "padding_value": 42.0,
            "computed_fill_value": "7 8",
        },
        "max_timeseries_length": 4,
    }
    module = torch.jit.script(_TimeseriesPreprocessing(metadata))
    nan = float("nan")
    for strings, tensors in (
        (["1.5 NaN 3", "4 nan", "nan"], [torch.tensor([1.5, nan, 3.0]), torch.tensor([4.0, nan]), torch.tensor([nan])]),
        (["1 2 3 4 5"], [torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])]),
    ):
        from_strings = module(strings)
        assert from_strings.shape == (len(strings), 4)
        np.testing.assert_array_equal(module(tensors).numpy(), from_strings.numpy())


@pytest.mark.parametrize("is_input_feature", [True, False])
@pytest.mark.parametrize(
    "preprocessing,column,expected",
    [
        ({"padding": "right"}, ["1 NaN 0", "4 0", "7"], [[1, 0, 0], [4, 0, None], [7, None, None]]),
        ({"padding": "left"}, ["1 NaN 0", "4 0", "7"], [[1, 0, 0], [None, 4, 0], [None, None, 7]]),
        ({"window_size": 3}, ["0", "", "nan", "5"], [[None, None, 0], [None, 0, 0], [0, 0, 0], [0, 0, 5]]),
    ],
)
def test_only_padding_of_input_features_is_marked(preprocessing, column, expected, is_input_feature):
    """Observations can have the padding value, and missing observations get it."""
    preprocessing = {
        "tokenizer": "space",
        "padding": "right",
        "padding_value": 0.0,
        "timeseries_length_limit": 256,
        "computed_fill_value": "",
        **preprocessing,
    }
    column = pd.Series(column)
    metadata = TimeseriesFeatureMixin.get_feature_meta({}, column, preprocessing, LOCAL_BACKEND, is_input_feature)
    actual = np.stack(TimeseriesFeatureMixin.feature_data(column, metadata, preprocessing, LOCAL_BACKEND).tolist())
    padding = np.nan if is_input_feature else 0.0
    np.testing.assert_array_equal(actual, [[padding if value is None else value for value in row] for row in expected])

    if "window_size" not in preprocessing:
        module = _TimeseriesPreprocessing({**metadata, "preprocessing": preprocessing})
        np.testing.assert_array_equal(module(column.tolist()).numpy(), actual)


def _create_mamba_feature(**preprocessing) -> TimeseriesInputFeature:
    config = {
        "name": "timeseries",
        "type": "timeseries",
        "preprocessing": preprocessing,
        "encoder": {"type": "mamba", "max_sequence_length": 6, "d_model": 16, "n_layers": 2, "output_size": 8},
    }
    config, _ = load_config_with_kwargs(TimeseriesInputFeatureConfig, config)
    return TimeseriesInputFeature(config).eval()


def test_padding_does_not_change_the_encoding():
    feature = _create_mamba_feature(padding_value=3.0)
    nan = float("nan")
    expected = feature(torch.tensor([[1.0, 2.0, 0.0, 3.0]]))[ENCODER_OUTPUT]
    padded = feature(torch.tensor([[1.0, 2.0, 0.0, 3.0, nan, nan], [nan, nan, 1.0, 2.0, 0.0, 3.0]]))[ENCODER_OUTPUT]
    torch.testing.assert_close(padded, expected.expand(2, -1), atol=1e-5, rtol=1e-5)

    # An observation with the padding value is not padding.
    shorter = feature(torch.tensor([[1.0, 2.0, 0.0, nan]]))[ENCODER_OUTPUT]
    assert not torch.allclose(shorter, expected, atol=1e-3)


@pytest.mark.parametrize(
    "encoder,length_parameter",
    [
        ("passthrough", "max_sequence_length"),
        ("dense", "input_size"),
        ("patchtst", "max_sequence_length"),
        ("nbeats", "max_sequence_length"),
    ],
)
def test_encoders_without_a_mask_get_the_padding_value(encoder, length_parameter):
    config = {
        "name": "timeseries",
        "type": "timeseries",
        "preprocessing": {"padding_value": 2.0},
        "encoder": {"type": encoder, length_parameter: 32},
    }
    config, _ = load_config_with_kwargs(TimeseriesInputFeatureConfig, config)
    feature = TimeseriesInputFeature(config).eval()
    inputs = torch.randn(2, 32)
    inputs[:, 20:] = 2.0
    marked_inputs = inputs.clone()
    marked_inputs[:, 20:] = float("nan")
    torch.testing.assert_close(feature(marked_inputs)[ENCODER_OUTPUT], feature(inputs)[ENCODER_OUTPUT])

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

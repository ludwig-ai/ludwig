import copy
from unittest import mock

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


@pytest.mark.parametrize("window_size, horizon", [(3, 0), (0, 2)])
def test_time_delay_embedding_of_dask_series(window_size, horizon):
    """The windows of a partitioned series also have the observations of the partitions next to it."""
    import dask.dataframe as dd

    from ludwig.data.dataframe.dask import DaskEngine

    series = pd.Series(np.arange(1, 11, dtype=float).astype(str), name="x")
    expected = create_time_delay_embedding(series, window_size, horizon, 0, LOCAL_BACKEND)

    backend = mock.Mock(df_engine=DaskEngine())
    actual = create_time_delay_embedding(dd.from_pandas(series, npartitions=3), window_size, horizon, 0, backend)

    actual = actual.compute(scheduler="sync")
    np.testing.assert_array_equal(np.stack(actual.tolist()), np.stack(expected.tolist()))
    assert actual.index.tolist() == expected.index.tolist()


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


def _create_fixed_length_feature(encoder: dict, padding_value: float) -> TimeseriesInputFeature:
    config = {
        "name": "timeseries",
        "type": "timeseries",
        "preprocessing": {"padding_value": padding_value},
        "encoder": encoder,
    }
    config, _ = load_config_with_kwargs(TimeseriesInputFeatureConfig, config)
    torch.manual_seed(0)
    return TimeseriesInputFeature(config).eval()


def test_passthrough_encoder_returns_the_padding_value():
    feature = _create_fixed_length_feature({"type": "passthrough", "max_sequence_length": 3}, padding_value=2.0)
    assert feature(torch.tensor([[1.0, 0.0, float("nan")]]))[ENCODER_OUTPUT].tolist() == [[1.0, 0.0, 2.0]]


@pytest.mark.parametrize("padding", ["right", "left"])
@pytest.mark.parametrize(
    "encoder",
    [
        {"type": "dense", "input_size": 32},
        {"type": "nbeats", "max_sequence_length": 32},
        {"type": "patchtst", "max_sequence_length": 32, "patch_size": 4, "patch_stride": 4, "reduce_output": "mean"},
        {"type": "patchtst", "max_sequence_length": 32, "patch_size": 4, "patch_stride": 4, "reduce_output": "last"},
        {"type": "patchtst", "max_sequence_length": 32, "patch_size": 4, "patch_stride": 4, "reduce_output": "first"},
    ],
)
def test_encoders_with_a_fixed_length_ignore_padding(encoder: dict, padding: str):
    is_padding = torch.arange(32) >= 18
    if padding == "left":
        is_padding = is_padding.flip(0)
    inputs = torch.randn(2, 32)
    padded = inputs.masked_fill(is_padding, float("nan"))

    output = _create_fixed_length_feature(encoder, padding_value=0.0)(padded)[ENCODER_OUTPUT]
    other_padding_value = _create_fixed_length_feature(encoder, padding_value=9.0)(padded)[ENCODER_OUTPUT]
    without_padding = _create_fixed_length_feature(encoder, padding_value=0.0)(inputs)[ENCODER_OUTPUT]
    only_padding = _create_fixed_length_feature(encoder, padding_value=0.0)(torch.full((1, 32), float("nan")))

    torch.testing.assert_close(output, other_padding_value)
    assert not torch.allclose(output, without_padding, atol=1e-3)
    assert only_padding[ENCODER_OUTPUT].isfinite().all()


@pytest.mark.parametrize("missing_value_strategy, num_rows", [("drop_row", 2), ("fill_with_const", 4)])
def test_rows_without_all_targets_are_dropped(missing_value_strategy, num_rows):
    column = pd.Series([1.0, 2.0, np.nan, 4.0])
    parameters = {"horizon": 2, "padding_value": 0.0, "missing_value_strategy": missing_value_strategy}
    metadata = TimeseriesFeatureMixin.get_feature_meta({}, column, parameters, LOCAL_BACKEND, is_input_feature=False)
    config = {"name": "y", "column": "x", "proc_column": "y_proc"}

    proc_df = TimeseriesFeatureMixin.add_feature_data(
        config, {"x": column}, {}, {"y": metadata}, parameters, LOCAL_BACKEND, skip_save_processed_input=True
    )

    # A missing observation within the data still has the padding value.
    expected = [[2.0, 0.0], [0.0, 4.0], [4.0, 0.0], [0.0, 0.0]][:num_rows]
    np.testing.assert_array_equal(np.stack(proc_df["y_proc"].dropna().tolist()), expected)

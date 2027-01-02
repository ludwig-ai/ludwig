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
import functools
import json
import logging

import numpy as np
import pandas as pd
import pytest
from fsspec.config import conf

from ludwig.api import LudwigModel
from ludwig.data.cache.types import CacheableDataframe
from ludwig.data.dataset_synthesizer import build_synthetic_dataset_df
from ludwig.utils.data_utils import (
    add_sequence_feature_column,
    apportion_partitions,
    figure_data_format,
    figure_data_format_dataset,
    get_abs_path,
    hash_dict,
    NumpyEncoder,
    PANDAS_DF,
    parse_yaml,
    read_csv,
    read_html,
    read_parquet,
    sanitize_column_names,
    use_credentials,
)

try:
    import dask.dataframe as dd
except ImportError:
    dd = None


def test_add_sequence_feature_column():
    df = pd.DataFrame([1, 2, 3, 4, 5], columns=["x"])

    add_sequence_feature_column(df, "x", 2)
    assert df.equals(
        pd.DataFrame(
            [
                [1, "1 2"],
                [2, "1 2"],
                [3, "1 2"],
                [4, "2 3"],
                [5, "3 4"],
            ],
            columns=["x", "x_feature"],
        )
    )

    add_sequence_feature_column(df, "x", 1)
    assert df.equals(
        pd.DataFrame(
            [
                [1, "1"],
                [2, "1"],
                [3, "2"],
                [4, "3"],
                [5, "4"],
            ],
            columns=["x", "x_feature"],
        )
    )

    df = pd.DataFrame([1, 2, 3, 4, 5], columns=["x"])

    add_sequence_feature_column(df, "y", 2)
    assert df.equals(pd.DataFrame([1, 2, 3, 4, 5], columns=["x"]))


def test_get_abs_path():
    assert get_abs_path("a", "b.jpg") == "a/b.jpg"
    assert get_abs_path(None, "b.jpg") == "b.jpg"


@pytest.mark.parametrize(
    "path, expected_format", [("s3://path/to.parquet ", "parquet"), ("/Users/path/to.csv \n", "csv")]
)
def test_figure_data_format_dataset_strip(path, expected_format):
    assert figure_data_format_dataset(path) == expected_format


@pytest.mark.distributed
@pytest.mark.distributed_f
def test_figure_data_format_dataset():
    assert figure_data_format_dataset({"a": "b"}) == dict
    assert figure_data_format_dataset(pd.DataFrame([1, 2, 3, 4, 5], columns=["x"])) == pd.DataFrame
    assert (
        figure_data_format_dataset(
            dd.from_pandas(pd.DataFrame([1, 2, 3, 4, 5], columns=["x"]), npartitions=1).reset_index()
        )
        == dd.DataFrame
    )
    assert (
        figure_data_format_dataset(
            CacheableDataframe(df=pd.DataFrame([1, 2, 3, 4, 5], columns=["x"]), name="test", checksum="test123")
        )
        == pd.DataFrame
    )
    assert (
        figure_data_format_dataset(
            CacheableDataframe(
                df=dd.from_pandas(pd.DataFrame([1, 2, 3, 4, 5], columns=["x"]), npartitions=1).reset_index(),
                name="test",
                checksum="test123",
            )
        )
        == dd.DataFrame
    )


@pytest.mark.parametrize(
    "datasets, message",
    [
        (
            {"training_set": "train.csv", "validation_set": "val.json", "test_set": "test.parquet"},
            "Training: csv, Validation: json, Test: parquet",
        ),
        ({"training_set": "train.csv", "validation_set": "val.json"}, "Training: csv, Validation: json"),
        ({"training_set": "train.csv", "test_set": "test.json"}, "Training: csv, Test: json"),
        (
            {"training_set": "train.csv", "validation_set": pd.DataFrame({"a": [1]}), "test_set": "test.csv"},
            f"Training: csv, Validation: {pd.DataFrame}, Test: csv",
        ),
    ],
)
def test_figure_data_format_names_every_format_when_they_differ(datasets, message):
    with pytest.raises(ValueError) as error:
        figure_data_format(**datasets)
    assert str(error.value) == f"Datasets have different formats. {message}"


def test_hash_dict_numpy_types():
    d = {"float32": np.float32(1)}
    assert hash_dict(d) == b"uqtgWB"


def test_use_credentials():
    conf.clear()
    with use_credentials(None):
        assert len(conf) == 0

    s3_creds = {
        "s3": {
            "client_kwargs": {
                "endpoint_url": "http://localhost:9000",
                "aws_access_key_id": "test",
                "aws_secret_access_key": "test",
            }
        }
    }
    with use_credentials(s3_creds):
        assert len(conf) == 1
        assert conf == s3_creds

    assert len(conf) == 0


def test_numpy_encoder():
    # Test Python builtin data type encoding.
    assert json.dumps(None, cls=NumpyEncoder) == "null"
    assert json.dumps({}, cls=NumpyEncoder) == "{}"
    assert json.dumps(1, cls=NumpyEncoder) == "1"
    assert json.dumps(1.0, cls=NumpyEncoder) == "1.0"
    assert json.dumps("a", cls=NumpyEncoder) == '"a"'
    assert json.dumps([0, 1, 2, 3, 4], cls=NumpyEncoder) == "[0, 1, 2, 3, 4]"
    assert json.dumps((0, 1, 2, 3, 4), cls=NumpyEncoder) == "[0, 1, 2, 3, 4]"
    assert json.dumps({0, 1, 2, 3, 4}, cls=NumpyEncoder) == "[0, 1, 2, 3, 4]"
    assert json.dumps({"a": "b"}, cls=NumpyEncoder) == '{"a": "b"}'

    # Test numpy data type encoding
    for dtype in [np.byte, np.ubyte, np.short, np.ushort, np.int32, np.int64, np.uint, np.longlong, np.ulonglong]:
        x = np.arange(5, dtype=dtype)
        assert json.dumps(x, cls=NumpyEncoder) == "[0, 1, 2, 3, 4]"
        for i in x:
            assert json.dumps(i, cls=NumpyEncoder) == f"{i}"

    for dtype in [np.half, np.single, np.double, np.longdouble]:
        x = np.arange(5, dtype=dtype)
        assert json.dumps(x, cls=NumpyEncoder) == "[0.0, 1.0, 2.0, 3.0, 4.0]"
        for i in x:
            assert json.dumps(i, cls=NumpyEncoder) == f"{i}"


def test_dataset_synthesizer_output_feature_decoder():
    config = {
        "input_features": [{"name": "sentence", "type": "text"}],
        "output_features": [{"name": "product", "type": "category"}],
        "trainer": {"epochs": 5},
        "model_type": "ecd",
    }
    build_synthetic_dataset_df(dataset_size=100, config=config)
    LudwigModel(config=config, logging_level=logging.INFO)


@pytest.fixture
def synthetic_1k_files(tmp_path):
    """Create synthetic 1000-row CSV and Parquet files for chunking tests."""
    df = pd.DataFrame({f"col_{i}": range(1000) for i in range(5)})
    csv_path = str(tmp_path / "synthetic_1k.csv")
    parquet_path = str(tmp_path / "synthetic_1k.parquet")
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)
    return csv_path, parquet_path


@pytest.mark.parametrize("fmt_idx", [0, 1], ids=["csv", "parquet"])
@pytest.mark.parametrize("nrows", [None, 100])
def test_chunking(synthetic_1k_files, fmt_idx, nrows):
    dataset_path = synthetic_1k_files[fmt_idx]
    reader_fn = {"csv": read_csv, "parquet": functools.partial(read_parquet, df_lib=PANDAS_DF)}

    fmt = figure_data_format_dataset(dataset_path)

    assert reader_fn[fmt](dataset_path, nrows=nrows).shape[0] == (nrows if nrows else 1000)


@pytest.mark.parametrize(
    "df_lib",
    [
        pytest.param(pd, id="pandas"),
        pytest.param(dd, marks=[pytest.mark.distributed, pytest.mark.distributed_f], id="dask"),
    ],
)
@pytest.mark.parametrize("nrows", [None, 10])
def test_read_html(df_lib, nrows):
    HTML_DOCUMENT = """
    <!DOCTYPE html>
    <html>
    <head><title>TITLE</title></head>
    <body>
    <table>
    <th><td>Col 1</td><td>Col 2</td></th>
    <tr><td>1</td><td>2</td></tt>
    </table>
    </body>
    </html>
    """

    kwargs = {}
    if not nrows:
        kwargs["nrows"] = nrows

    read_html(HTML_DOCUMENT, df_lib, **kwargs)


def test_sanitize_column_names():
    df = pd.DataFrame(
        {
            "col.one": [1, 2, 3, 4],
            "col(two)": [4, 5, 6, 7],
            "col[]:three": [7, 8, 9, 10],
            "col 'one' (new)": [1, 2, 3, 4],
        }
    )

    df = sanitize_column_names(df)

    assert list(df.columns) == ["col_one", "col_two_", "col___three", "col _one_ _new_"]


def test_numbers_without_decimal_point_are_numbers_in_yaml():
    config = parse_yaml("a: 1e-08\nb: 1E+16\nc: 1.5e-3\nd: 12e34\ne: '1e-08'\nf: 3\n")
    assert config == {"a": 1e-08, "b": 1e16, "c": 0.0015, "d": "12e34", "e": "1e-08", "f": 3}


@pytest.mark.parametrize(
    ("n", "probabilities", "sizes"),
    [
        # Rounding down would give 9, 1 and 4.
        (14, [0.7, 0.1, 0.2], [10, 1, 3]),
        (20, [0.33, 0.33, 0.34], [7, 6, 7]),
        # 0.29 * 100 is 28.999999999999996.
        (100, [0.29, 0.42, 0.29], [29, 42, 29]),
        (10, [0.8, 0.0, 0.2], [8, 0, 2]),
        (12, [0.8, 0.2, 1 - 0.8 - 0.2], [10, 2, 0]),
        # Each split to fill gets a partition, even if its share is less than one.
        (5, [0.98, 0.01, 0.01], [3, 1, 1]),
        (3, [0.98, 0.01, 0.01], [1, 1, 1]),
        # The probabilities are relative to their sum.
        (10, [70, 10, 20], [7, 1, 2]),
        (1, [1.0, 0.0, 0.0], [1, 0, 0]),
    ],
)
def test_apportion_partitions_comes_as_close_to_the_probabilities_as_whole_partitions_allow(n, probabilities, sizes):
    splits = apportion_partitions(n, probabilities)

    assert [len(split) for split in splits] == sizes
    assert [index for split in splits for index in split] == list(range(n))


@pytest.mark.parametrize(
    ("n", "probabilities", "message"),
    [
        (2, [0.0, 0.0, 0.0], "At least one split probability has to be above 0"),
        (2, [0.7, 0.1, 0.2], "2 partitions cannot be divided into 3 splits"),
    ],
)
def test_apportion_partitions_names_what_it_cannot_divide(n, probabilities, message):
    with pytest.raises(ValueError, match=message):
        apportion_partitions(n, probabilities)

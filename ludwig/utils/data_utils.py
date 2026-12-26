#! /usr/bin/env python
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
import base64
import collections.abc
import contextlib
import csv
import dataclasses
import functools
import hashlib
import json
import logging
import os
import os.path
import pickle
import random
import re
import tempfile
import threading
from itertools import islice
from typing import Any, IO

import numpy as np
import pandas as pd
import pyarrow as pa
import yaml
from fsspec.config import conf, set_conf_files
from pandas.errors import ParserError
from sklearn.model_selection import KFold

from ludwig.api_annotations import DeveloperAPI
from ludwig.constants import PREPROCESSING, SPLIT
from ludwig.data.cache.types import CacheableDataset
from ludwig.globals import MODEL_HYPERPARAMETERS_FILE_NAME, MODEL_WEIGHTS_FILE_NAME, TRAIN_SET_METADATA_FILE_NAME
from ludwig.utils.arrow_utils import refuse_pickled_columns
from ludwig.utils.dataframe_utils import from_numpy_dataset, is_dask_lib, to_numpy_dataset
from ludwig.utils.fs_utils import download_h5, has_remote_protocol, open_file, upload_h5
from ludwig.utils.math_utils import cumsum
from ludwig.utils.misc_utils import get_from_registry
from ludwig.utils.types import DataFrame

try:
    import dask
    import dask.dataframe as dd

    DASK_DF_FORMATS = {dd.DataFrame}
except ImportError:
    DASK_DF_FORMATS = set()
    dd = None

logger = logging.getLogger(__name__)

DATASET_SPLIT_URL = "dataset_{}_fp"
DATA_PROCESSED_CACHE_DIR = "data_processed_cache_dir"
DATA_TRAIN_HDF5_FP = "data_train_hdf5_fp"

DATA_TRAIN_PARQUET_FP = "data_train_parquet_fp"
DATA_VALIDATION_PARQUET_FP = "data_validation_parquet_fp"
DATA_TEST_PARQUET_FP = "data_test_parquet_fp"

HDF5_COLUMNS_KEY = "columns"
DICT_FORMATS = {"dict", "dictionary", dict}
DATAFRAME_FORMATS = {"dataframe", "df", pd.DataFrame} | DASK_DF_FORMATS
CSV_FORMATS = {"csv"}
TSV_FORMATS = {"tsv"}
JSON_FORMATS = {"json"}
JSONL_FORMATS = {"jsonl"}
EXCEL_FORMATS = {"excel"}
PARQUET_FORMATS = {"parquet"}
PICKLE_FORMATS = {"pickle"}
FEATHER_FORMATS = {"feather"}
FWF_FORMATS = {"fwf"}
HTML_FORMATS = {"html"}
ORC_FORMATS = {"orc"}
SAS_FORMATS = {"sas"}
SPSS_FORMATS = {"spss"}
STATA_FORMATS = {"stata"}
HDF5_FORMATS = {"hdf5", "h5"}
CACHEABLE_FORMATS = set.union(
    *(
        CSV_FORMATS,
        TSV_FORMATS,
        JSON_FORMATS,
        JSONL_FORMATS,
        EXCEL_FORMATS,
        PARQUET_FORMATS,
        PICKLE_FORMATS,
        FEATHER_FORMATS,
        FWF_FORMATS,
        HTML_FORMATS,
        ORC_FORMATS,
        SAS_FORMATS,
        SPSS_FORMATS,
        STATA_FORMATS,
        DATAFRAME_FORMATS,
    )
)

PANDAS_DF = pd


# Lock over the entire interpreter as we can only have one set
# of credentials scoped to the interpreter at once.
GLOBAL_CRED_LOCK = threading.Lock()


@DeveloperAPI
def get_parquet_filename(n: int):
    """Left pads the partition number with zeros to preserve order in downstream reads.

    Downstream reads use the filename to determine the lexical order of the partitions.
    """
    return f"part.{str(n).zfill(8)}.parquet"


@DeveloperAPI
def get_split_path(dataset_fp):
    return os.path.splitext(dataset_fp)[0] + ".split.parquet"


@DeveloperAPI
def get_abs_path(src_path, file_path):
    if has_remote_protocol(file_path):
        return file_path
    elif src_path is not None:
        return os.path.join(src_path, file_path)
    else:
        return file_path


@DeveloperAPI
def load_csv(data_fp):
    with open_file(data_fp, "rb") as f:
        data = list(csv.reader(f))
    return data


# Decorator used to encourage Dask on Ray to spread out data loading across workers
@DeveloperAPI
def spread(fn):
    def wrapped_fn(*args, **kwargs):
        if dd is None or not hasattr(dask, "annotate"):
            return fn(*args, **kwargs)

        with dask.annotate(ray_remote_args={"scheduling_strategy": "SPREAD"}):
            return fn(*args, **kwargs)

    return wrapped_fn


def read_nrows_via_chunksize(fp, read_fn, **kwargs):
    chunksize = kwargs.pop("nrows", None)
    ret = read_fn(fp, chunksize=chunksize, **kwargs)

    if isinstance(ret, collections.abc.Iterator):
        return next(ret)

    return ret


@DeveloperAPI
@spread
def read_xsv(data_fp, df_lib=PANDAS_DF, separator=",", header=0, nrows=None, skiprows=None, dtype=object, **kwargs):
    """Helper method to read a csv file. Wraps around pd.read_csv to handle some exceptions. Can extend to cover
    cases as necessary.

    Args:
        data_fp: path to the xsv file
        df_lib: DataFrame library used to read in the CSV
        separator: defaults separator to use for splitting
        header: header argument for pandas to read the csv
        nrows: number of rows to read from the csv, None means all
        skiprows: number of rows to skip from the csv, None means no skips
        dtype: dtype to use for columns. Defaults to object to disable type inference.

    Returns:
        Pandas dataframe with the data
    """
    with open_file(data_fp, "r", encoding="utf8") as csvfile:
        try:
            dialect = csv.Sniffer().sniff(csvfile.read(1024 * 100), delimiters=[",", "\t", "|"])
            separator = dialect.delimiter
        except csv.Error:
            # Could not conclude the delimiter, defaulting to user provided
            pass

    # NOTE: by default we read all XSV columns in as dtype=object, bypassing all type inference. This is to avoid silent
    # issues related to incorrect type inference (e.g. NaNs in bool columns). Convert data to correct types after
    # reading in.
    kwargs = dict(sep=separator, header=header, skiprows=skiprows, dtype=dtype, **kwargs)

    if nrows is not None:
        kwargs["nrows"] = nrows

    try:
        df = df_lib.read_csv(data_fp, **kwargs)
    except ParserError:
        logger.warning("Failed to parse the CSV with pandas default way, trying \\ as escape character.")
        df = df_lib.read_csv(data_fp, escapechar="\\", **kwargs)

    return df


read_csv = functools.partial(read_xsv, separator=",")
read_tsv = functools.partial(read_xsv, separator="\t")


@DeveloperAPI
@spread
def read_json(data_fp, df_lib, normalize=False, **kwargs):
    # Not supported unless lines=True
    kwargs.pop("nrows", None)

    if normalize:
        return df_lib.json_normalize(load_json(data_fp))
    else:
        return df_lib.read_json(data_fp, **kwargs)


@DeveloperAPI
@spread
def read_jsonl(data_fp, df_lib, **kwargs):
    return df_lib.read_json(data_fp, lines=True, **kwargs)


@DeveloperAPI
@spread
def read_excel(data_fp, df_lib, **kwargs):
    fp_split = os.path.splitext(data_fp)
    if fp_split[1] == ".xls":
        excel_engine = "xlrd"
    else:
        excel_engine = "openpyxl"

    # https://github.com/dask/dask/issues/9055
    if is_dask_lib(df_lib):
        logger.warning("Falling back to pd.read_excel() since dask backend does not support it")
        return dd.from_pandas(pd.read_excel(data_fp, engine=excel_engine, **kwargs), npartitions=1)
    return df_lib.read_excel(data_fp, engine=excel_engine, **kwargs)


@DeveloperAPI
@spread
def read_parquet(data_fp, df_lib, nrows=None, **kwargs):
    refuse_pickled_columns(data_fp)
    if nrows is not None:
        import pyarrow.parquet as pq

        from ludwig.utils.fs_utils import get_fs_and_path

        fs, _ = get_fs_and_path(data_fp)
        dataset = pq.ParquetDataset(data_fp, filesystem=fs).fragments[0]

        preview = dataset.head(nrows).to_pandas()

        if is_dask_lib(df_lib):
            return df_lib.from_pandas(preview, npartitions=1)
        return preview

    return df_lib.read_parquet(data_fp, **kwargs)


@DeveloperAPI
@spread
def read_pickle(data_fp, df_lib, **kwargs):
    # Pickle deserializes arbitrary Python objects — only load files you trust.
    # Auto-dispatch from file extension is intentionally disabled; this function
    # is only reachable via explicit data_format="pickle".
    logger.warning(
        "Loading a pickle dataset (%s). Pickle deserialization executes arbitrary Python code — "
        "only load files from sources you trust.",
        data_fp,
    )

    # Chunking is not supported for pickle files:
    kwargs.pop("nrows", None)

    # https://github.com/dask/dask/issues/9055
    if is_dask_lib(df_lib):
        return dd.from_pandas(pd.read_pickle(data_fp), npartitions=1)
    return df_lib.read_pickle(data_fp)


@DeveloperAPI
@spread
def read_fwf(data_fp, df_lib, **kwargs):
    return df_lib.read_fwf(data_fp, **kwargs)


@DeveloperAPI
@spread
def read_feather(data_fp, df_lib, **kwargs):
    refuse_pickled_columns(data_fp)

    # Chunking is not supported for feather files:
    kwargs.pop("nrows", None)

    # https://github.com/dask/dask/issues/9055
    if is_dask_lib(df_lib):
        logger.warning("Falling back to pd.read_feather() since dask backend does not support it")
        return dd.from_pandas(pd.read_feather(data_fp), npartitions=1)
    return df_lib.read_feather(data_fp)


@DeveloperAPI
@spread
def read_html(data_fp, df_lib, **kwargs):
    # Chunking is not supported for html files:
    kwargs.pop("nrows", None)

    # Wrap literal HTML strings in StringIO to avoid pandas FutureWarning
    from io import StringIO

    if isinstance(data_fp, str) and not os.path.isfile(data_fp):
        data_fp = StringIO(data_fp)

    # https://github.com/dask/dask/issues/9055
    if is_dask_lib(df_lib):
        logger.warning("Falling back to pd.read_html() since dask backend does not support it")
        return dd.from_pandas(pd.read_html(data_fp)[0], npartitions=1)
    return df_lib.read_html(data_fp)[0]


@DeveloperAPI
@spread
def read_orc(data_fp, df_lib, **kwargs):
    # Chunking is not supported for orc files:
    kwargs.pop("nrows", None)

    return df_lib.read_orc(data_fp, **kwargs)


@DeveloperAPI
@spread
def read_sas(data_fp, df_lib, **kwargs):
    # https://github.com/dask/dask/issues/9055
    if is_dask_lib(df_lib):
        logger.warning("Falling back to pd.read_sas() since dask backend does not support it")
        return dd.from_pandas(read_nrows_via_chunksize(data_fp, df_lib.read_sas, **kwargs), npartitions=1)
    return read_nrows_via_chunksize(data_fp, df_lib.read_sas, **kwargs)


@DeveloperAPI
@spread
def read_spss(data_fp, df_lib, **kwargs):
    # Chunking is not supported for spss files:
    kwargs.pop("nrows", None)

    # https://github.com/dask/dask/issues/9055
    if is_dask_lib(df_lib):
        logger.warning("Falling back to pd.read_spss() since dask backend does not support it")
        return dd.from_pandas(pd.read_spss(data_fp), npartitions=1)
    return df_lib.read_spss(data_fp)


@DeveloperAPI
@spread
def read_stata(data_fp, df_lib, **kwargs):
    # https://github.com/dask/dask/issues/9055
    if is_dask_lib(df_lib):
        logger.warning("Falling back to pd.read_stata() since dask backend does not support it")
        return dd.from_pandas(read_nrows_via_chunksize(data_fp, df_lib.read_stata, **kwargs), npartitions=1)
    return read_nrows_via_chunksize(data_fp, df_lib.read_stata, **kwargs)


@DeveloperAPI
@spread
def read_hdf5(data_fp, **_kwargs):
    return load_hdf5(data_fp, clean_cols=True)


@DeveloperAPI
@spread
def read_buffer(buf, fname):
    """Reads data in from a binary buffer by first writing the data to a temporary file, and then processes it
    based on its format (hdf5, csv, tsv etc).

    Useful if object is a binary buffer coming from streaming data.
    """
    data_format = figure_data_format_dataset(fname)
    reader_fn = data_reader_registry[data_format]
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_name = os.path.join(tmpdir, "dataset")
        with open(temp_name, "wb") as f:
            f.write(buf.read())
        return reader_fn(temp_name, pd)


@DeveloperAPI
@spread
def read_fname(fname, data_format=None, df_lib=pd, **kwargs):
    """This function reads data from fname using the df_lib data processing library (defaults to pandas).

    Useful if you don't know the file type extension in advance.
    """
    data_format = data_format or figure_data_format_dataset(fname)
    reader_fn = data_reader_registry[data_format]
    return reader_fn(fname, df_lib, **kwargs)


@DeveloperAPI
def save_csv(data_fp, data):
    with open_file(data_fp, "w", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        for row in data:
            if not isinstance(row, collections.abc.Iterable) or isinstance(row, str):
                row = [row]
            writer.writerow(row)


@DeveloperAPI
def csv_contains_column(data_fp, column_name):
    return column_name in read_csv(data_fp, nrows=0)  # only loads header


class _ConfigLoader(yaml.SafeLoader):
    """Loads YAML in which numbers such as 1e-08 are numbers.

    PyYAML follows YAML 1.1, where they are text because they have no decimal point. They are numbers in JSON, which
    saved configs are written in, and in what users mean. The exponent needs a sign, because text such as 12e34 can be an
    identifier.
    """


_ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float", re.compile(r"^[-+]?[0-9]+(?:\.[0-9]*)?[eE][-+][0-9]+$"), list("-+0123456789")
)


@DeveloperAPI
def parse_yaml(stream: str | IO) -> Any:
    """Parses YAML or JSON safely.

    Args:
        stream: The text, or an open file.

    Returns:
        The content.

    Example:
        >>> parse_yaml("learning_rate: 1e-5")
        {'learning_rate': 1e-05}
    """
    return yaml.load(stream, Loader=_ConfigLoader)  # a subclass of the safe loader


@DeveloperAPI
def load_yaml(yaml_fp):
    with open_file(yaml_fp, "r") as f:
        return parse_yaml(f)


@DeveloperAPI
def load_config_from_str(config):
    """Load the config as either a serialized string or a path to a YAML file."""
    config = parse_yaml(config)
    if isinstance(config, str):
        # Assume the caller provided a path name
        with open(config, encoding="utf-8") as f:
            config = parse_yaml(f)
    return config


@DeveloperAPI
def load_json(data_fp):
    with open_file(data_fp, "r") as input_file:
        data = json.load(input_file)
    return data


@DeveloperAPI
def save_json(data_fp, data, sort_keys=True, indent=4):
    with open_file(data_fp, "w") as output_file:
        json.dump(data, output_file, cls=NumpyEncoder, sort_keys=sort_keys, indent=indent)


@DeveloperAPI
def hash_dict(d: dict, max_length: int | None = 6) -> bytes:
    """Function that maps a dictionary into a unique hash.

    Known limitation: All values and keys of the dict must have an ordering. If not, there's no guarantee to obtain the
    same hash. For instance, values that are sets will potentially lead to different hashed when run on different
    machines or in different python sessions. Replacing them with  sorted lists is suggested.
    """
    s = json.dumps(d, cls=NumpyEncoder, sort_keys=True, ensure_ascii=True)
    h = hashlib.md5(s.encode())
    d = h.digest()
    b = base64.b64encode(d, altchars=b"__")
    return b[:max_length]


@DeveloperAPI
def numpy_to_python(obj: Any) -> Any:
    """Recursively convert numpy scalars and arrays to plain Python types.

    Suitable for making objects JSON-serializable without a full JSON round-trip.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: numpy_to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [numpy_to_python(v) for v in obj]
    return obj


@DeveloperAPI
def to_json_dict(d):
    """Converts Python dict to pure JSON ready format."""
    return json.loads(json.dumps(d, cls=NumpyEncoder))


@DeveloperAPI
def chunk_dict(data, chunk_size=100):
    """Split large dictionary into chunks.

    Source: https://stackoverflow.com/a/22878842
    """
    it = iter(data)
    for _ in range(0, len(data), chunk_size):
        yield {k: data[k] for k in islice(it, chunk_size)}


@DeveloperAPI
def flatten_dict(d, parent_key="", sep="."):
    """Based on https://www.geeksforgeeks.org/python-convert-nested-dictionary-into-flattened-dictionary/"""
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k

        if isinstance(v, collections.abc.MutableMapping):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        elif isinstance(v, list):
            list_mapping = {str(i): item for i, item in enumerate(v)}
            items.extend(flatten_dict(list_mapping, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


@DeveloperAPI
def save_hdf5(data_fp, data):
    numpy_dataset = to_numpy_dataset(data)
    with upload_h5(data_fp) as h5_file:
        h5_file.create_dataset(HDF5_COLUMNS_KEY, data=np.array(data.columns.values, dtype="S"))
        for column in data.columns:
            h5_file.create_dataset(column, data=numpy_dataset[column])


@DeveloperAPI
def load_hdf5(data_fp, clean_cols: bool = False):
    with download_h5(data_fp) as hdf5_data:
        columns = [s.decode("utf-8") for s in hdf5_data[HDF5_COLUMNS_KEY][()].tolist()]

        numpy_dataset = {}
        for column in columns:
            # Column names from training hdf5 will be in the form 'Survived_a2fv4'
            np_col = column.rsplit("_", 1)[0] if clean_cols else column
            numpy_dataset[np_col] = hdf5_data[column][()]

    return from_numpy_dataset(numpy_dataset)


@DeveloperAPI
def load_object(object_fp):
    with open_file(object_fp, "rb") as f:
        return pickle.load(f)


@DeveloperAPI
def save_object(object_fp, obj):
    with open_file(object_fp, "wb") as f:
        pickle.dump(obj, f)


@DeveloperAPI
def load_array(data_fp, dtype=float):
    list_num = []
    with open_file(data_fp, "r") as input_file:
        for x in input_file:
            list_num.append(dtype(x.strip()))
    return np.array(list_num)


@DeveloperAPI
def load_matrix(data_fp, dtype=float):
    list_num = []
    with open_file(data_fp, "r") as input_file:
        for row in input_file:
            list_num.append([dtype(elem) for elem in row.strip().split()])
    return np.squeeze(np.array(list_num))


@DeveloperAPI
def save_array(data_fp, array):
    with open_file(data_fp, "w") as output_file:
        for x in np.nditer(array):
            output_file.write(str(x) + "\n")


# TODO(shreya): Confirm types of args
@DeveloperAPI
def load_pretrained_embeddings(embeddings_path: str, vocab: list[str]) -> np.ndarray:
    """Create an embedding matrix of all words in vocab."""
    embeddings, embeddings_size = load_glove(embeddings_path, return_embedding_size=True)

    # calculate an average embedding, to use for initializing missing words
    avg_embedding = [embeddings[w] for w in vocab if w in embeddings]
    avg_embedding = sum(avg_embedding) / len(avg_embedding)

    # create the embedding matrix
    embeddings_vectors = []
    for word in vocab:
        if word in embeddings:
            embeddings_vectors.append(embeddings[word])
        else:
            embeddings_vectors.append(avg_embedding + np.random.uniform(-0.01, 0.01, embeddings_size))
    embeddings_matrix = np.stack(embeddings_vectors)

    # let's help the garbage collector free some memory
    embeddings = None

    return embeddings_matrix


@DeveloperAPI
@functools.lru_cache(1)
def load_glove(file_path: str, return_embedding_size: bool = False) -> dict[str, np.ndarray]:
    """Loads Glove embeddings for each word.

    Returns:
        Mapping between word and numpy array of size embedding_size as set by
        first line of file.
    """
    logger.info(f"  Loading Glove format file {file_path}")
    embeddings = {}
    embedding_size = 0

    # collect embeddings size assuming the first line is correct
    with open_file(file_path, "r", encoding="utf-8") as f:
        found_line = False
        while not found_line:
            line = f.readline()
            if line:
                embedding_size = len(line.split()) - 1
                found_line = True

    # collect embeddings
    with open_file(file_path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f):
            if line:
                try:
                    split = line.split()
                    if len(split) != embedding_size + 1:
                        raise ValueError(
                            f"Line {line_number} is of length {len(split)}, "
                            f"while expected length is {embedding_size + 1}."
                        )
                    word = split[0]
                    embedding = np.array([float(val) for val in split[-embedding_size:]])
                    embeddings[word] = embedding
                except ValueError:
                    logger.warning(f"Line {line_number} in the GloVe file {file_path} is malformed, skipping it")
    logger.info(f"  {len(embeddings)} embeddings loaded")

    if return_embedding_size:
        return embeddings, embedding_size
    return embeddings


@DeveloperAPI
def split_data(split: float, data: list) -> tuple[list, list]:
    split_length = int(round(split * len(data)))
    random.shuffle(data)
    return data[:split_length], data[split_length:]


@DeveloperAPI
def split_by_slices(slices: list[Any], n: int, probabilities: list[float]) -> list[Any]:
    """Divides ordered rows or partitions into consecutive splits, so that each of them is in one split.

    The size of a split is rounded down. The last split with a probability above 0 also gets what is left over.

    Args:
        slices: What to divide. It has to support slicing, like a list, `df.iloc` of pandas or a range.
        n: The number of elements of `slices`.
        probabilities: The proportion of each split.

    Returns:
        The slice of each split.

    Example:
        >>> split_by_slices(list(range(13)), 13, [0.7, 0.1, 0.2])
        [[0, 1, 2, 3, 4, 5, 6, 7, 8], [9], [10, 11, 12]]
    """
    splits = []
    indices = cumsum([int(x * n) for x in probabilities])
    start = 0
    for i, end in enumerate(indices):
        if not any(p > 0 for p in probabilities[i + 1 :]):
            # All splits after this one are empty.
            end = n
        splits.append(slices[start:end])
        start = end
    return splits


@DeveloperAPI
def apportion_partitions(n: int, probabilities: list[float]) -> list[range]:
    """Divides `n` ordered partitions into consecutive splits whose sizes are as close as possible to `probabilities`.

    Partitions are coarse, so rounding every size down, as `split_by_slices` does for rows, would give the last split
    far more than its share. Instead, the partitions are apportioned by largest remainder: each split gets the whole
    part of its share, and the partitions left over go to the splits with the largest fractional parts. Every split
    with a probability above 0 gets at least one partition and every split with a probability of 0 gets none. The
    probabilities are relative to their sum.

    Args:
        n: The number of partitions. It has to be at least the number of probabilities above 0.
        probabilities: The proportion of each split.

    Returns:
        The range of partition indices of each split, in order.

    Raises:
        ValueError: If no probability is above 0, or if there are fewer partitions than splits to fill.

    Example:
        >>> apportion_partitions(14, [0.7, 0.1, 0.2])
        [range(0, 10), range(10, 11), range(11, 14)]
        >>> apportion_partitions(10, [0.8, 0.0, 0.2])
        [range(0, 8), range(8, 8), range(8, 10)]
    """
    splits_to_fill = [i for i, probability in enumerate(probabilities) if probability > 0]
    if not splits_to_fill:
        raise ValueError(f"At least one split probability has to be above 0, found {probabilities}.")
    if n < len(splits_to_fill):
        raise ValueError(
            f"{n} partitions cannot be divided into {len(splits_to_fill)} splits with probabilities {probabilities}."
        )

    total = sum(probabilities[i] for i in splits_to_fill)
    shares = [probability / total * n if probability > 0 else 0.0 for probability in probabilities]
    sizes = [max(int(shares[i]), 1) if i in splits_to_fill else 0 for i in range(len(probabilities))]
    # The partitions left over go to the splits furthest below their share. A split raised to one partition is not.
    # Ties go to the earlier split, so that the result does not depend on anything but the arguments.
    by_largest_remainder = sorted(splits_to_fill, key=lambda i: (sizes[i] - shares[i], i))
    for i in by_largest_remainder[: max(n - sum(sizes), 0)]:
        sizes[i] += 1
    # Giving each split at least one partition can hand out more than n. Take them back from the splits that got the
    # most beyond their share.
    while sum(sizes) > n:
        i = max((i for i in splits_to_fill if sizes[i] > 1), key=lambda i: (sizes[i] - shares[i], -i))
        sizes[i] -= 1

    splits = []
    start = 0
    for size in sizes:
        splits.append(range(start, start + size))
        start += size
    return splits


@DeveloperAPI
def shuffle_unison_inplace(list_of_lists, random_state=None):
    if list_of_lists:
        if not all(len(single_list) == len(list_of_lists[0]) for single_list in list_of_lists):
            lengths = [len(lst) for lst in list_of_lists]
            raise ValueError(f"All lists must have the same length for unison shuffling, got lengths: {lengths}.")
        if random_state is not None:
            p = random_state.permutation(len(list_of_lists[0]))
        else:
            p = np.random.permutation(len(list_of_lists[0]))
        return [single_list[p] for single_list in list_of_lists]
    return None


@DeveloperAPI
def shuffle_dict_unison_inplace(np_dict, random_state=None):
    keys = list(np_dict.keys())
    list_of_lists = list(np_dict.values())

    # shuffle up the list of lists according to previous fct
    shuffled_list = shuffle_unison_inplace(list_of_lists, random_state)

    recon = {}
    for ii, dkey in enumerate(keys):
        recon[dkey] = shuffled_list[ii]

    # we've shuffled the dictionary in place!
    return recon


@DeveloperAPI
def split_dataset_ttv(dataset, split):
    # Obtain distinct splits from the split column. If
    # a split is not present in this set, then we can skip generating
    # the dataframe for that split.
    if dataset[split].dtype != int:
        dataset[split] = dataset[split].astype(int)

    distinct_values = dataset[split].drop_duplicates()
    if hasattr(distinct_values, "compute"):
        distinct_values = distinct_values.compute()
    distinct_values = set(distinct_values.values.tolist())

    training_set = split_dataset(dataset, split, 0) if 0 in distinct_values else None
    validation_set = split_dataset(dataset, split, 1) if 1 in distinct_values else None
    test_set = split_dataset(dataset, split, 2) if 2 in distinct_values else None
    return training_set, test_set, validation_set


@DeveloperAPI
def split_dataset(dataset, split, value_to_split=0):
    split_df = dataset[dataset[split] == value_to_split]
    return split_df


@DeveloperAPI
def collapse_rare_labels(labels, labels_limit):
    if labels_limit > 0:
        labels[labels >= labels_limit] = labels_limit
    return labels


@DeveloperAPI
def class_counts(dataset, labels_field):
    return np.bincount(dataset[labels_field].flatten()).tolist()


@DeveloperAPI
def load_from_file(file_name, field=None, dtype=int, ground_truth_split=2):
    """Load experiment data from supported file formats.

    Experiment data can be test/train statistics, model predictions, probability, ground truth, ground truth metadata.

    Args:
        file_name: Path to file to be loaded.
        field: Target Prediction field.
        dtype: dtype to use when loading matrix data.
        ground_truth_split: Ground truth split filter where 0 is train 1 is validation and 2 is test split. By
            default test split is used when loading ground truth from hdf5.

    Returns:
        Experiment data as array.
    """
    if file_name.endswith(".hdf5") and field is not None:
        dataset = pd.read_hdf(file_name, key=HDF5_COLUMNS_KEY)
        column = dataset[field]
        array = column[dataset[SPLIT] == ground_truth_split].values  # ground truth
    elif file_name.endswith(".npy"):
        array = np.load(file_name)
    elif file_name.endswith(".csv"):
        array = read_csv(file_name, header=None).values
    else:
        array = load_matrix(file_name, dtype)
    return array


@DeveloperAPI
def replace_file_extension(file_path, extension):
    """Return a file path for a file with same name but different format. a.csv, json -> a.json a.csv, hdf5 -> a.hdf5.

    Args:
        file_path: original file path
        extension: file extension

    Returns:
        file path with same name but different format
    """
    if file_path is None:
        return None
    extension = extension.strip()
    if extension.startswith("."):
        # Handle the case if the user calls with '.hdf5' instead of 'hdf5'
        extension = extension[1:]

    return os.path.splitext(file_path)[0] + "." + extension


@DeveloperAPI
def file_exists_with_diff_extension(file_path, extension):
    return file_path is None or os.path.isfile(replace_file_extension(file_path, extension))


@DeveloperAPI
def add_sequence_feature_column(df, col_name, seq_length):
    """Adds a new column to the dataframe computed from an existing column. Values in the new column are space-
    delimited strings composed of preceding values of the same column up to seq_length. For example values of the
    i-th row of the new column will be a space-delimited string of df[col_name][i-seq_length].

    Args:
        df: input dataframe
        col_name: column name containing sequential data
        seq_length: length of an array of preceeding column values to use
    """
    if col_name not in df.columns.values:
        logger.error(f"{col_name} column does not exist")
        return

    new_col_name = col_name + "_feature"
    if new_col_name in df.columns.values:
        logger.warning(f"{new_col_name} column already exists, values will be overridden")

    new_data = [None] * seq_length
    old_data = np.array(df[col_name])

    for i in range(seq_length, len(df)):
        new_data.append(" ".join(str(j) for j in old_data[i - seq_length : i]))

    df[new_col_name] = new_data
    df[new_col_name] = df[new_col_name].bfill()


@DeveloperAPI
def override_in_memory_flag(input_features, override_value):
    num_overrides = 0
    for feature in input_features:
        if PREPROCESSING in feature:
            if "in_memory" in feature[PREPROCESSING]:
                feature[PREPROCESSING]["in_memory"] = override_value
                num_overrides += 1
    return num_overrides


@DeveloperAPI
def normalize_numpy(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return normalize_numpy(obj.tolist())
    elif isinstance(obj, list):
        return [normalize_numpy(v) for v in obj]
    else:
        return obj


@DeveloperAPI
class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for handling NumPy objects.

    This encoder extends the `json.JSONEncoder` class and provides
    custom serialization for NumPy objects. It converts NumPy arrays,
    sets, tuples, integers, floating-point numbers, booleans, and
    dataclasses to their JSON serializable equivalents.

    Attributes:
        None

    Methods:
        default: Overrides the default method of `json.JSONEncoder`
            to provide custom serialization for NumPy objects.

    Usage:
        Use this encoder when serializing objects that contain NumPy
        arrays or other NumPy objects to JSON.

    Example:
        encoder = NumpyEncoder()
        json_data = encoder.encode(data)
    """

    def default(self, o):
        if isinstance(o, (set, tuple)):
            return list(o)
        elif isinstance(o, np.bool_):
            return bool(o)
        elif isinstance(o, np.integer):
            return int(o)
        elif isinstance(o, np.floating):
            return float(o)
        elif isinstance(o, np.ndarray):
            return o.tolist()
        elif dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)
        elif hasattr(o, "to_dict"):
            return o.to_dict()
        else:
            return json.JSONEncoder.default(self, o)


@DeveloperAPI
def generate_kfold_splits(data_df, num_folds, random_state):
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=random_state)
    fold_num = 0
    for train_indices, test_indices in kf.split(data_df):
        fold_num += 1
        yield train_indices, test_indices, fold_num


@DeveloperAPI
def get_path_size(start_path, regex_accept=None, regex_reject=None):
    total_size = 0
    pattern_accept = re.compile(regex_accept) if regex_accept else None
    pattern_reject = re.compile(regex_reject) if regex_reject else None

    for dirpath, _, filenames in os.walk(start_path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if not os.path.islink(filepath):
                accepted = True
                if pattern_accept:
                    accepted = accepted and pattern_accept.match(filename)
                if pattern_reject:
                    accepted = accepted and not pattern_reject.match(filename)
                if accepted:
                    total_size += os.path.getsize(filepath)

    return total_size


@DeveloperAPI
def clear_data_cache():
    """Clears any cached data objects (e.g., embeddings)"""
    load_glove.cache_clear()


@DeveloperAPI
def figure_data_format_dataset(dataset):
    from ludwig.data.format_registry import detect_format

    if isinstance(dataset, CacheableDataset):
        return figure_data_format_dataset(dataset.unwrap())
    elif isinstance(dataset, pd.DataFrame):
        return pd.DataFrame
    elif dd and isinstance(dataset, dd.DataFrame):
        return dd.DataFrame
    elif isinstance(dataset, dict):
        return dict
    elif isinstance(dataset, str):
        dataset_str = dataset.strip()
        if dataset_str.startswith("ludwig://"):
            return "ludwig"
        if dataset_str.startswith("hf://"):
            return "hf"

        # Delegate to format registry for extension-based detection
        fmt = detect_format(dataset_str)
        if fmt is not None:
            return fmt

        # Legacy fallback for extensions not in registry.
        # .p / .pkl / .pickle are intentionally absent — pickle auto-dispatch is
        # disabled (CWE-502). Pass data_format="pickle" explicitly to opt in.
        lower = dataset_str.lower()
        if lower.endswith((".xlsm", ".xlsb", ".odf", ".ods", ".odt")):
            return "excel"
        elif lower.endswith(".sas"):
            return "sas"
        elif lower.endswith(".spss"):
            return "spss"
        elif lower.endswith(".stata"):
            return "stata"
        else:
            raise ValueError(f"Dataset path string {dataset} does not contain a valid extension")
    else:
        raise ValueError(f"Cannot figure out the format of dataset {dataset}")


@DeveloperAPI
def figure_data_format(dataset=None, training_set=None, validation_set=None, test_set=None):
    if dataset is not None:
        data_format = figure_data_format_dataset(dataset)
    elif training_set is not None:
        data_formats = [figure_data_format_dataset(training_set)]
        if validation_set is not None:
            data_formats.append(figure_data_format_dataset(validation_set))
        if test_set is not None:
            data_formats.append(figure_data_format_dataset(test_set))
        data_formats_set = set(data_formats)
        if len(data_formats_set) > 1:
            error_message = "Datasets have different formats. Training: "
            error_message += str(data_formats[0])
            if validation_set:
                error_message = ", Validation: "
                error_message += str(data_formats[1])
            if test_set:
                error_message = ", Test: "
                error_message += str(data_formats[-1])
            raise ValueError(error_message)
        else:
            data_format = next(iter(data_formats_set))
    else:
        raise ValueError("At least one between dataset and training_set must be not None")
    return data_format


@DeveloperAPI
def is_model_dir(path: str) -> bool:
    hyperparameters_fn = os.path.join(path, MODEL_HYPERPARAMETERS_FILE_NAME)
    ts_metadata_fn = os.path.join(path, TRAIN_SET_METADATA_FILE_NAME)
    is_a_model_dir = False
    if os.path.isdir(path) and os.path.isfile(hyperparameters_fn) and os.path.isfile(ts_metadata_fn):
        for file_name in os.listdir(path):
            if file_name.startswith(MODEL_WEIGHTS_FILE_NAME):
                is_a_model_dir = True
                break
    return is_a_model_dir


@DeveloperAPI
def ndarray2string(parm_array):
    # convert numpy.ndarray to ludwig custom string format
    if isinstance(parm_array, np.ndarray):
        return f"__ndarray__{json.dumps(parm_array.tolist())}"
    else:
        raise ValueError(f"Argument must be numpy.ndarray. Instead argument found to be {type(parm_array)}")


@DeveloperAPI
def string2ndarray(parm_string):
    # convert ludwig custom ndarray string to numpy.ndarray
    if isinstance(parm_string, str) and parm_string[:11] == "__ndarray__":
        return np.array(json.loads(parm_string[11:]))
    else:
        raise ValueError("Argument must be Ludwig custom string format for numpy.ndarray")


@DeveloperAPI
def is_ludwig_ndarray_string(parm_string):
    # tests if parameter is a Ludwig custom ndarray string
    return isinstance(parm_string, str) and parm_string[:11] == "__ndarray__"


@DeveloperAPI
def get_pa_dtype(obj: Any):
    if np.isscalar(obj):
        return pa.from_numpy_dtype(np.array(obj).dtype)
    elif isinstance(obj, np.ndarray) or isinstance(obj, list) or isinstance(obj, tuple):
        return pa.list_(get_pa_dtype(obj[0]))
    else:
        raise ValueError(f"Unsupported type for pyarrow dtype: {type(obj)}")


@DeveloperAPI
def get_pa_schema(df: DataFrame):
    """Gets the pyarrow schema associated with a given DataFrame.

    This will fail in very specific conditions worth enumerating:
    1. If the DataFrame is a Dask DataFrame which has a partition of size 1 and its only sample is a NaN, then the
        `schema` dict will not contain the associated key. The value in this case will be inferred (likely incorrectly)
        as a float64 downstream.
    2. If the DataFrame contains NaNs in some column and the presence of NaNs changes the overall dtype of the column.
        For example, if a number feature column contains some NaN-like value, then its dtype will be changed by the
        below `fillna` call from float32 to float64. This will cause `to_parquet` to fail downstream.
    """
    head = df.head(100)

    schema = {}
    for k, v in head.items():
        if sum(v.isna()) > 0:
            v = v.fillna(np.nan).replace([np.nan], [None])  # Only fill NaNs if they are present
        v = v.values

        for val in v:
            if val is not None and k not in schema:
                schema[k] = get_pa_dtype(val)
                break
    return pa.schema(list(schema.items()))


data_reader_registry = {
    **dict.fromkeys(CSV_FORMATS, read_csv),
    **dict.fromkeys(TSV_FORMATS, read_tsv),
    **dict.fromkeys(JSON_FORMATS, read_json),
    **dict.fromkeys(JSONL_FORMATS, read_jsonl),
    **dict.fromkeys(EXCEL_FORMATS, read_excel),
    **dict.fromkeys(PARQUET_FORMATS, read_parquet),
    **dict.fromkeys(PICKLE_FORMATS, read_pickle),
    **dict.fromkeys(FWF_FORMATS, read_fwf),
    **dict.fromkeys(FEATHER_FORMATS, read_feather),
    **dict.fromkeys(HTML_FORMATS, read_html),
    **dict.fromkeys(ORC_FORMATS, read_orc),
    **dict.fromkeys(SAS_FORMATS, read_sas),
    **dict.fromkeys(SPSS_FORMATS, read_spss),
    **dict.fromkeys(STATA_FORMATS, read_stata),
    **dict.fromkeys(HDF5_FORMATS, read_hdf5),
}


@DeveloperAPI
def load_dataset(dataset, data_format=None, df_lib=PANDAS_DF):
    if not data_format or data_format == "auto":
        data_format = figure_data_format(dataset)

    # use appropriate reader to create dataframe
    if data_format in DATAFRAME_FORMATS:
        return dataset
    elif data_format in DICT_FORMATS:
        return pd.DataFrame(dataset)
    elif data_format in CACHEABLE_FORMATS:
        data_reader = get_from_registry(data_format, data_reader_registry)
        return data_reader(dataset, df_lib)
    else:
        raise ValueError(f"{data_format} format is not supported")


@DeveloperAPI
@contextlib.contextmanager
def use_credentials(creds):
    if creds is None:
        with contextlib.nullcontext():
            yield
            return

    # https://filesystem-spec.readthedocs.io/en/latest/features.html#configuration
    # This allows us to avoid having to plumb the `storage_options` kwargs through
    # every remote FS call in Ludwig. This implementation is restricted to one thread
    # in the process acquiring the lock at once.
    with GLOBAL_CRED_LOCK:
        with tempfile.TemporaryDirectory() as tmpdir:
            fname = os.path.join(tmpdir, "conf.json")
            with open(fname, "w", encoding="utf-8") as f:
                json.dump(creds, f)

            # Backup any existing credentials
            old_conf = dict(**conf)

            conf.clear()
            set_conf_files(tmpdir, conf)
            try:
                yield
            finally:
                # Restore previous credentials
                with open(fname, "w", encoding="utf-8") as f:
                    json.dump(old_conf, f)
                conf.clear()
                set_conf_files(tmpdir, conf)


def get_sanitized_feature_name(feature_name: str) -> str:
    """Replaces non-word characters (anything other than alphanumeric or _) with _.

    Used in model config initialization and sanitize_column_names(), which is called during dataset building.
    """
    return re.sub(r"[(){}.:\"\"\'\'\[\]]", "_", feature_name)


def sanitize_column_names(df: DataFrame) -> DataFrame:
    """Renames df columns with non-word characters (anything other than alphanumeric or _) to _."""
    safe_column_names = [get_sanitized_feature_name(col) for col in df.columns]
    return df.rename(columns=dict(zip(df.columns, safe_column_names)))

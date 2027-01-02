#! /usr/bin/env python
# Copyright (c) 2022 Predibase, Inc.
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

import logging
from abc import ABC, abstractmethod
from datetime import date, datetime, time, timedelta, UTC
from typing import TYPE_CHECKING
from zlib import crc32

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ludwig.api_annotations import DeveloperAPI
from ludwig.backend.base import Backend
from ludwig.constants import BINARY, CATEGORY, DATE, MIN_DATASET_SPLIT_ROWS, SPLIT
from ludwig.data.split_utils import stratified_split_indices
from ludwig.error import ConfigValidationError
from ludwig.schema.split import (
    DateTimeSplitConfig,
    FixedSplitConfig,
    GroupSplitConfig,
    HashSplitConfig,
    RandomSplitConfig,
    StratifySplitConfig,
)
from ludwig.types import ModelConfigDict, PreprocessingConfigDict
from ludwig.utils.data_utils import hash_dict, split_dataset_ttv
from ludwig.utils.date_utils import parse_datetime
from ludwig.utils.defaults import default_random_seed
from ludwig.utils.registry import Registry
from ludwig.utils.types import DataFrame

if TYPE_CHECKING:
    from ludwig.schema.model_config import ModelConfig

split_registry = Registry()
logger = logging.getLogger(__name__)

TMP_SPLIT_COL = "__SPLIT__"
FORECAST_SPLIT_COL = "__forecast_split__"
DEFAULT_PROBABILITIES = (0.7, 0.1, 0.2)


class Splitter(ABC):
    @abstractmethod
    def split(
        self, df: DataFrame, backend: Backend, random_seed: int = default_random_seed
    ) -> tuple[DataFrame, DataFrame, DataFrame]:
        pass

    def validate(self, config: ModelConfigDict):
        pass

    def has_split(self, split_index: int) -> bool:
        return True

    @property
    def required_columns(self) -> list[str]:
        """Returns the list of columns that are required for splitting."""
        return []

    @property
    def accepts_missing_values(self) -> bool:
        """Whether rows without a value in the required columns can be split.

        If not, they are dropped.
        """
        return False


def _make_divisions_ensure_minimum_rows(
    divisions: list[int],
    n_examples: int,
    min_val_rows: int = MIN_DATASET_SPLIT_ROWS,
    min_test_rows: int = MIN_DATASET_SPLIT_ROWS,
) -> list[int]:
    """Revises divisions to ensure no dataset split has too few examples."""
    result = list(divisions)
    n = [dn - dm for dm, dn in zip((0,) + divisions, divisions + (n_examples,))]  # Number of examples in each split.
    if 0 < n[2] < min_test_rows and n[0] > 0:
        # Test set is nonempty but too small, take examples from training set.
        shift = min(min_test_rows - n[2], n[0])
        result = [d - shift for d in result]
    if 0 < n[1] < min_val_rows and n[0] > 0:
        # Validation set is nonempty but too small, take examples from training set.
        result[0] -= min(min_val_rows - n[1], result[0])
    return result


def _split_divisions_with_min_rows(n_rows: int, probabilities: list[float]) -> list[int]:
    """Generates splits for a dataset of n_rows into train, validation, and test sets according to split
    probabilities, also ensuring that at least min_val_rows or min_test_rows are present in each nonempty split.

    Returns division indices to split on.
    """
    d1 = int(np.ceil(probabilities[0] * n_rows))
    if probabilities[-1] > 0:
        n2 = int(probabilities[1] * n_rows)
        d2 = d1 + n2
    else:
        # If the last probability is 0, then use the entire remaining dataset for validation.
        d2 = n_rows
    return _make_divisions_ensure_minimum_rows((d1, d2), n_rows)


@split_registry.register("random", default=True)
class RandomSplitter(Splitter):
    def __init__(self, probabilities: list[float] = DEFAULT_PROBABILITIES, **kwargs):
        self.probabilities = probabilities

    def split(
        self, df: DataFrame, backend: Backend, random_seed: float = default_random_seed
    ) -> tuple[DataFrame, DataFrame, DataFrame]:
        probabilities = self.probabilities
        if not backend.df_engine.partitioned:
            divisions = _split_divisions_with_min_rows(len(df), probabilities)
            shuffled_df = df.sample(frac=1, random_state=random_seed)
            return (
                shuffled_df.iloc[: divisions[0]],  # Train
                shuffled_df.iloc[divisions[0] : divisions[1]],  # Validation
                shuffled_df.iloc[divisions[1] :],  # Test
            )

        # The above approach is very inefficient for partitioned backends, which can split by partition.
        # This does not give exact guarantees on split size but is much more efficient for large datasets.
        return df.random_split(self.probabilities, random_state=random_seed)

    def has_split(self, split_index: int) -> bool:
        return self.probabilities[split_index] > 0

    @staticmethod
    def get_schema_cls():
        return RandomSplitConfig


@split_registry.register("fixed")
class FixedSplitter(Splitter):
    def __init__(self, column: str = SPLIT, **kwargs):
        self.column = column

    def split(
        self, df: DataFrame, backend: Backend, random_seed: float = default_random_seed
    ) -> tuple[DataFrame, DataFrame, DataFrame]:
        df[self.column] = df[self.column].astype(np.int8)
        dfs = split_dataset_ttv(df, self.column)
        train, test, val = tuple(df.drop(columns=self.column) if df is not None else None for df in dfs)
        return train, val, test

    @property
    def required_columns(self) -> list[str]:
        return [self.column]

    @staticmethod
    def get_schema_cls():
        return FixedSplitConfig


def stratify_split_dataframe(
    df: DataFrame, column: str, probabilities: list[float], backend: Backend, random_seed: float
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Splits a dataframe into train, validation, and test sets based on the values of a column.

    The column must be categorical (including binary). The split is stratified, meaning that the proportion of each
    category in each split is the same as in the original dataset, as far as its number of rows allows.
    """

    frac_train, frac_val, frac_test = probabilities

    def _safe_stratify(df, column, test_size):
        # Get the examples with cardinality of 1
        df_cadinalities = df.groupby(column)[column].size()
        low_cardinality_elems = df_cadinalities.loc[lambda x: x == 1]
        df_low_card = df[df[column].isin(low_cardinality_elems.index)]
        df = df[~df[column].isin(low_cardinality_elems.index)]
        y = df[[column]]

        df_train, df_temp, _, _ = train_test_split(df, y, stratify=y, test_size=test_size, random_state=random_seed)

        # concat the examples with cardinality of 1 to the training DF.
        if len(df_low_card.index) > 0:
            df_train = backend.df_engine.concat([df_train, df_low_card])

        return df_train, df_temp

    try:
        df_train, df_temp = _safe_stratify(df, column, 1.0 - frac_train)

        relative_frac_test = frac_test / (frac_val + frac_test)
        df_val, df_test = _safe_stratify(df_temp, column, relative_frac_test)
    except ValueError as error:
        # scikit-learn refuses empty splits, and splits with fewer rows than there are categories. What it can split
        # stays as it is, because otherwise models that are already trained would be tested on their training rows.
        logger.info(
            f"Splitting the rows by {column!r} without scikit-learn, which refused probabilities {probabilities} for "
            f"{len(df)} rows: {error}"
        )
        splits = stratified_split_indices(df[column].factorize()[0], probabilities, random_seed)
        df_train, df_val, df_test = df[splits == 0], df[splits == 1], df[splits == 2]

    return df_train, df_val, df_test


@split_registry.register("stratify")
class StratifySplitter(Splitter):
    def __init__(self, column: str, probabilities: list[float] = DEFAULT_PROBABILITIES, **kwargs):
        self.column = column
        self.probabilities = probabilities

    def split(
        self, df: DataFrame, backend: Backend, random_seed: float = default_random_seed
    ) -> tuple[DataFrame, DataFrame, DataFrame]:
        if not backend.df_engine.partitioned:
            return stratify_split_dataframe(df, self.column, self.probabilities, backend, random_seed)

        # For a partitioned dataset, we can stratify split each partition individually
        # to obtain a global stratified split.

        def split_partition(partition: DataFrame) -> DataFrame:
            """Splits a single partition into train, val, test.

            Returns a single DataFrame with the split column populated. Assumes that the split column is already present
            in the partition and has a default value of 0 (train).
            """
            partition = partition.copy()
            _, val, test = stratify_split_dataframe(partition, self.column, self.probabilities, backend, random_seed)
            # Split column defaults to train, so only need to update val and test
            partition.loc[val.index, TMP_SPLIT_COL] = 1
            partition.loc[test.index, TMP_SPLIT_COL] = 2
            return partition

        df[TMP_SPLIT_COL] = 0
        df = backend.df_engine.map_partitions(df, split_partition, meta=df)

        df_train = df[df[TMP_SPLIT_COL] == 0].drop(columns=TMP_SPLIT_COL)
        df_val = df[df[TMP_SPLIT_COL] == 1].drop(columns=TMP_SPLIT_COL)
        df_test = df[df[TMP_SPLIT_COL] == 2].drop(columns=TMP_SPLIT_COL)

        return df_train, df_val, df_test

    def validate(self, config: "ModelConfig"):
        features = list(config.input_features) + list(config.output_features)
        feature_cols = {f.column for f in features}
        if self.column not in feature_cols:
            logging.info(
                f"Stratify column {self.column} is not among the features. "
                f"Cannot establish if it is a binary or category feature."
            )
        elif [f for f in features if f.column == self.column][0].type not in {BINARY, CATEGORY}:
            raise ConfigValidationError(f"Feature for stratify column {self.column} must be binary or category")

    def has_split(self, split_index: int) -> bool:
        return self.probabilities[split_index] > 0

    @property
    def required_columns(self) -> list[str]:
        return [self.column]

    @staticmethod
    def get_schema_cls():
        return StratifySplitConfig


@DeveloperAPI
def datetime_sort_key(value) -> int:
    """Return a key that sorts dates in time order, whatever way they are written.

    Dates are read as the date feature reads them, so the datetime split accepts every date that a date feature
    accepts: texts in any format, numeric timestamps in seconds, milliseconds, microseconds or nanoseconds (also
    written as text), `datetime`, `date`, `pandas.Timestamp` and `numpy.datetime64` values, and dates that Ludwig
    preprocessed into nine numbers (a list, a tuple or a numpy array). Dates with a time zone are compared in UTC, and
    dates without one are taken to be in UTC.

    Args:
        value: One date of the split column.

    Returns:
        The number of microseconds from 0001-01-01 00:00 UTC to the date.

    Raises:
        ValueError: If `value` is missing or is not a date.

    Example:
        >>> datetime_sort_key("6/25/2023") < datetime_sort_key("2023-06-26") < datetime_sort_key(1687824000)
        True
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        # Preprocessed dates are year, month, day, weekday, day of the year, hour, minute, second, second of the day.
        if len(value) != 9:
            raise ValueError(f"A preprocessed date has 9 numbers, found {len(value)}: {list(value)}.")
        year, month, day, _, _, hour, minute, second, _ = (int(number) for number in value)
        moment = datetime(year, month, day, hour, minute, second)
    elif pd.isna(value):
        raise ValueError(f"The datetime split needs a date in every row, found {value!r}.")
    elif isinstance(value, pd.Timestamp):
        # A pandas.Timestamp is a datetime, but subtracting datetime.min from it overflows its nanosecond range.
        moment = value.to_pydatetime(warn=False)
    elif isinstance(value, datetime):
        moment = value
    elif isinstance(value, date):
        moment = datetime.combine(value, time.min)
    elif isinstance(value, np.datetime64):
        moment = pd.Timestamp(value).to_pydatetime(warn=False)
    else:
        try:
            moment = parse_datetime(value)
        except ValueError as error:
            raise ValueError(f"The datetime split could not read {value!r} as a date: {error}") from error

    if moment.tzinfo is not None:
        moment = moment.astimezone(UTC).replace(tzinfo=None)
    return (moment - datetime.min) // timedelta(microseconds=1)


# Microseconds from 0001-01-01, where the keys of datetime_sort_key start, to 1970-01-01, where pandas timestamps do.
_UNIX_EPOCH_SORT_KEY = (datetime(1970, 1, 1) - datetime.min) // timedelta(microseconds=1)


@DeveloperAPI
def datetime_sort_keys(dates: pd.Series) -> pd.Series:
    """Return the `datetime_sort_key` of every date in `dates`.

    ISO 8601 texts, the most common way to write dates, are read by pandas all at once, which is much faster than
    reading each one. Every other column is read date by date, and a text that is read once is not read again.

    Args:
        dates: One partition of the split column.

    Returns:
        A series of int64 keys with the index of `dates`.

    Example:
        >>> datetime_sort_keys(pd.Series(["2023-06-25", "2023-06-25T02:00:00+02:00"])).tolist()
        [63823248000000000, 63823248000000000]
    """
    if pd.api.types.infer_dtype(dates, skipna=False) == "string":
        try:
            timestamps = pd.to_datetime(dates, format="ISO8601", utc=True)
        except ValueError:
            # Not every text is in ISO 8601, or a date is out of the range of pandas timestamps (years 1677 to 2262).
            pass
        else:
            # The unit of the timestamps depends on the pandas version and on the texts, so it is set here.
            return timestamps.dt.as_unit("us").astype("int64") + _UNIX_EPOCH_SORT_KEY

    keys_of_texts = {}

    def sort_key(value):
        # Daily data repeats the same few texts many times, and reading a text is the slow part.
        if not isinstance(value, str):
            return datetime_sort_key(value)
        if value not in keys_of_texts:
            keys_of_texts[value] = datetime_sort_key(value)
        return keys_of_texts[value]

    return dates.map(sort_key).astype("int64")


@split_registry.register("datetime")
class DatetimeSplitter(Splitter):
    def __init__(
        self,
        column: str,
        probabilities: list[float] = DEFAULT_PROBABILITIES,
        datetime_format: str | None = None,
        fill_value: str = "",
        **kwargs,
    ):
        self.column = column
        self.probabilities = probabilities
        self.datetime_format = datetime_format
        self.fill_value = fill_value

    def split(
        self, df: DataFrame, backend: Backend, random_seed: float = default_random_seed
    ) -> tuple[DataFrame, DataFrame, DataFrame]:
        df[TMP_SPLIT_COL] = backend.df_engine.map_partitions(
            df[self.column], datetime_sort_keys, meta=(TMP_SPLIT_COL, "int64")
        )

        # Sort by ascending datetime and drop the temporary column
        df = df.sort_values(TMP_SPLIT_COL).drop(columns=TMP_SPLIT_COL)

        # Forecasts reserve boundaries before dropping rows with incomplete targets.
        if FORECAST_SPLIT_COL in df:
            return FixedSplitter(column=FORECAST_SPLIT_COL).split(df, backend, random_seed)

        # Split using different methods based on the underlying df engine.
        # For Pandas, split by row index.
        # For Dask, split by partition, as splitting by row is very inefficient.
        return tuple(backend.df_engine.split(df, self.probabilities))

    def validate(self, config: "ModelConfig"):
        features = list(config.input_features) + list(config.output_features)
        feature_cols = {f.column for f in features}
        if self.column not in feature_cols:
            logging.info(
                f"Datetime split column {self.column} is not among the features. "
                f"Cannot establish if it is a valid datetime."
            )
        elif [f for f in features if f.column == self.column][0].type not in {DATE}:
            raise ConfigValidationError(f"Feature for datetime split column {self.column} must be a datetime")

    def has_split(self, split_index: int) -> bool:
        return self.probabilities[split_index] > 0

    @property
    def required_columns(self) -> list[str]:
        return [self.column]

    @staticmethod
    def get_schema_cls():
        return DateTimeSplitConfig


@split_registry.register("hash")
class HashSplitter(Splitter):
    def __init__(
        self,
        column: str,
        probabilities: list[float] = DEFAULT_PROBABILITIES,
        **kwargs,
    ):
        self.column = column
        self.probabilities = probabilities

    def split(
        self, df: DataFrame, backend: Backend, random_seed: float = default_random_seed
    ) -> tuple[DataFrame, DataFrame, DataFrame]:
        # Maximum value of the hash function crc32
        max_value = 2**32
        thresholds = [v * max_value for v in self.probabilities]

        def hash_column(x):
            # Nullable pandas columns use a value for missing entries that cannot be hashed.
            if x is pd.NA:
                x = None
            value = hash_dict({"value": x}, max_length=None)
            hash_value = crc32(value)
            if hash_value < thresholds[0]:
                return 0
            elif hash_value < (thresholds[0] + thresholds[1]):
                return 1
            else:
                return 2

        df[TMP_SPLIT_COL] = backend.df_engine.map_objects(df[self.column], hash_column).astype(np.int8)
        dfs = split_dataset_ttv(df, TMP_SPLIT_COL)
        train, test, val = tuple(df.drop(columns=TMP_SPLIT_COL) if df is not None else None for df in dfs)
        return train, val, test

    def has_split(self, split_index: int) -> bool:
        return self.probabilities[split_index] > 0

    @property
    def required_columns(self) -> list[str]:
        return [self.column]

    @property
    def accepts_missing_values(self) -> bool:
        return True

    @staticmethod
    def get_schema_cls():
        return HashSplitConfig


def _assign_groups_to_splits(
    group_sizes: dict[str, int], probabilities: list[float], random_seed: int
) -> dict[str, int]:
    """Assigns whole groups to splits so that the splits' row counts approach the requested proportions.

    Groups are visited in a seeded random order and each one goes to the split that is currently missing the most rows.
    Visiting them at random rather than largest first keeps different seeds producing different splits. Only groups that
    do not fit in every split are visited first, largest first: later on, the split missing the most rows could be a
    small one. A split exceeds its target by less than the size of the largest group.

    Args:
        group_sizes: Number of rows of each group.
        probabilities: Requested proportion of rows of the train, validation and test splits.
        random_seed: Seed of the visiting order.

    Returns:
        Split index (0 train, 1 validation, 2 test) of each group.

    Raises:
        ValueError: If there are fewer groups than splits with a nonzero probability.

    Example:
        >>> sorted(_assign_groups_to_splits({"a": 5, "b": 5}, [0.5, 0.0, 0.5], random_seed=0).values())
        [0, 2]
    """
    nonempty_splits = [index for index, probability in enumerate(probabilities) if probability > 0]
    if len(group_sizes) < len(nonempty_splits):
        raise ValueError(
            f"Group split needs at least one group per non-empty split: probabilities {list(probabilities)} ask for "
            f"{len(nonempty_splits)} non-empty splits, but the split column has only {len(group_sizes)} distinct "
            "value(s)."
        )

    total_rows = sum(group_sizes.values())
    total_probability = sum(probabilities)
    missing_rows = {index: total_rows * probabilities[index] / total_probability for index in nonempty_splits}

    # Sorting first makes the result independent of the order of the rows in the dataset.
    groups = sorted(group_sizes)
    np.random.RandomState(random_seed).shuffle(groups)
    smallest_split = min(missing_rows.values())
    # The sort is stable, so the other groups stay in random order.
    groups.sort(key=lambda group: -group_sizes[group] if group_sizes[group] > smallest_split else 0)

    group_to_split = {}
    unfilled_splits = set(nonempty_splits)
    for position, group in enumerate(groups):
        # Once the groups left are only enough to give one to each split still without any, reserve them for those.
        must_fill = len(groups) - position <= len(unfilled_splits)
        candidates = [index for index in nonempty_splits if not must_fill or index in unfilled_splits]
        split_index = max(candidates, key=missing_rows.__getitem__)
        group_to_split[group] = split_index
        missing_rows[split_index] -= group_sizes[group]
        unfilled_splits.discard(split_index)
    return group_to_split


@split_registry.register("group")
class GroupSplitter(Splitter):
    """Splits by the values of a column so that rows sharing a value always land in the same split.

    Unlike the ``hash`` splitter, it takes group sizes into account to approach the requested proportions of rows, and
    it depends on the random seed. In exchange, a group may change split when rows are added to the dataset.
    Rows whose value is missing are treated as one group.
    """

    def __init__(self, column: str | None = None, probabilities: list[float] = DEFAULT_PROBABILITIES, **kwargs):
        self.column = column
        self.probabilities = probabilities

    def split(
        self, df: DataFrame, backend: Backend, random_seed: int = default_random_seed
    ) -> tuple[DataFrame, DataFrame, DataFrame]:
        if self.column not in df.columns:
            raise ValueError(
                f"Group split column '{self.column}' was not found in the dataset. Set `preprocessing.split.column` "
                "to the name of the column that identifies the groups."
            )

        # Strings give every type of value, including missing ones, a sortable and hashable key.
        group_keys = backend.df_engine.map_objects(df[self.column], str)
        group_sizes = backend.df_engine.compute(group_keys.value_counts()).to_dict()
        group_to_split = _assign_groups_to_splits(group_sizes, self.probabilities, random_seed)

        split_column = backend.df_engine.map_objects(group_keys, group_to_split.__getitem__).astype(np.int8)
        dfs = split_dataset_ttv(df.assign(**{TMP_SPLIT_COL: split_column}), TMP_SPLIT_COL)
        train, test, val = tuple(df.drop(columns=TMP_SPLIT_COL) if df is not None else None for df in dfs)
        return train, val, test

    def validate(self, config: "ModelConfig"):
        if not self.column:
            raise ConfigValidationError(
                "The group split requires `preprocessing.split.column`, the column that identifies the groups."
            )
        if len(self.probabilities) != 3 or min(self.probabilities) < 0 or self.probabilities[0] <= 0:
            raise ConfigValidationError(
                "The group split requires three non-negative `probabilities` (train, validation, test) with a "
                f"positive one for train, got {list(self.probabilities)}."
            )

    def has_split(self, split_index: int) -> bool:
        return self.probabilities[split_index] > 0

    @property
    def required_columns(self) -> list[str]:
        return [self.column]

    @property
    def accepts_missing_values(self) -> bool:
        return True

    @staticmethod
    def get_schema_cls():
        return GroupSplitConfig


@DeveloperAPI
def get_splitter(type: str | None = None, **kwargs) -> Splitter:
    splitter_cls = split_registry.get(type)
    if splitter_cls is None:
        return ValueError(f"Invalid split type: {type}")
    return splitter_cls(**kwargs)


@DeveloperAPI
def split_dataset(
    df: DataFrame,
    global_preprocessing_parameters: PreprocessingConfigDict,
    backend: Backend,
    random_seed: float = default_random_seed,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    splitter = get_splitter(**global_preprocessing_parameters.get(SPLIT, {}))
    datasets: tuple[DataFrame, DataFrame, DataFrame] = splitter.split(df, backend, random_seed)
    if len(datasets[0].columns) == 0:
        raise ValueError(
            "Encountered an empty training set while splitting data. Please double check the preprocessing split "
            "configuration."
        )

    # Remove partitions that are empty after splitting
    datasets = [None if dataset is None else backend.df_engine.remove_empty_partitions(dataset) for dataset in datasets]
    return datasets

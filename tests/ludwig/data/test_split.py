import logging
from datetime import datetime, timedelta, timezone, UTC
from itertools import combinations
from random import Random, randrange
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from ludwig.backend import initialize_backend
from ludwig.data.dataframe.pandas import PandasEngine
from ludwig.data.preprocessing import preprocess_for_training
from ludwig.data.split import get_splitter, split_dataset
from ludwig.error import ConfigValidationError
from ludwig.schema.model_config import ModelConfig
from ludwig.utils.date_utils import create_vector_from_datetime_obj

try:
    from ludwig.data.dataframe.dask import DaskEngine
except ImportError:
    DaskEngine = Mock


def test_make_divisions_ensure_minimum_rows():
    from ludwig.data.split import _make_divisions_ensure_minimum_rows

    # Constraints are satisfied, the function should make no change to divisions.
    divisions = _make_divisions_ensure_minimum_rows((70, 80), 100, min_val_rows=3, min_test_rows=3)
    assert divisions[0] == 70
    assert divisions[1] == 80
    # Constraints are satisfied, the function should make no change to divisions.
    divisions = _make_divisions_ensure_minimum_rows((20, 22), 25, min_val_rows=0, min_test_rows=0)
    assert divisions[0] == 20
    assert divisions[1] == 22
    # The number of rows in validation set is too small.
    divisions = _make_divisions_ensure_minimum_rows((17, 19), 25, min_val_rows=3, min_test_rows=3)
    assert divisions[0] == 16
    assert divisions[1] == 19
    # The number of rows in validation and test sets are both too small.
    divisions = _make_divisions_ensure_minimum_rows((20, 22), 25, min_val_rows=3, min_test_rows=3)
    assert divisions[0] == 19
    assert divisions[1] == 22


@pytest.mark.parametrize(
    ("df_engine",),
    [
        pytest.param(PandasEngine(), id="pandas"),
        pytest.param(DaskEngine(_use_ray=False), id="dask", marks=[pytest.mark.distributed, pytest.mark.distributed_d]),
    ],
)
def test_random_split(df_engine, ray_cluster_2cpu):
    nrows = 100
    npartitions = 10

    df = pd.DataFrame(np.random.randint(0, 100, size=(nrows, 3)), columns=["A", "B", "C"])
    if isinstance(df_engine, DaskEngine):
        df = df_engine.df_lib.from_pandas(df, npartitions=npartitions)

    probs = (0.7, 0.1, 0.2)
    split_params = {
        "type": "random",
        "probabilities": probs,
    }
    splitter = get_splitter(**split_params)

    backend = Mock()
    backend.df_engine = df_engine
    splits = splitter.split(df, backend, random_seed=42)

    assert len(splits) == 3
    for split, p in zip(splits, probs):
        if isinstance(df_engine, DaskEngine):
            # Dask splitting is not exact, so apply soft constraint here
            assert np.isclose(len(split), int(nrows * p), atol=5)
        else:
            assert len(split) == int(nrows * p)

    # Test determinism
    def compute(dfs):
        return [df.compute() if isinstance(backend.df_engine, DaskEngine) else df for df in dfs]

    splits = compute(splits)
    splits2 = compute(splitter.split(df, backend, random_seed=7))
    for s1, s2 in zip(splits, splits2):
        assert not s1.equals(s2)

    splits3 = compute(splitter.split(df, backend, random_seed=42))
    for s1, s3 in zip(splits, splits3):
        assert s1.equals(s3)


@pytest.mark.parametrize(
    ("df_engine",),
    [
        pytest.param(PandasEngine(), id="pandas"),
        pytest.param(DaskEngine(_use_ray=False), id="dask", marks=[pytest.mark.distributed, pytest.mark.distributed_d]),
    ],
)
def test_random_split_zero_probability_for_test_produces_no_zombie(df_engine, ray_cluster_2cpu):
    nrows = 102
    npartitions = 10

    df = pd.DataFrame(np.random.randint(0, 100, size=(nrows, 3)), columns=["A", "B", "C"])
    if isinstance(df_engine, DaskEngine):
        df = df_engine.df_lib.from_pandas(df, npartitions=npartitions)

    probs = (0.7, 0.3, 0.0)
    split_params = {
        "type": "random",
        "probabilities": probs,
    }
    splitter = get_splitter(**split_params)

    backend = Mock()
    backend.df_engine = df_engine
    splits = splitter.split(df, backend, random_seed=42)

    assert len(splits[-1]) == 0


@pytest.mark.parametrize(
    ("df_engine",),
    [
        pytest.param(PandasEngine(), id="pandas"),
        pytest.param(DaskEngine(_use_ray=False), id="dask", marks=[pytest.mark.distributed, pytest.mark.distributed_d]),
    ],
)
def test_fixed_split(df_engine, ray_cluster_2cpu):
    nrows = 100
    npartitions = 10
    thresholds = [60, 80, 100]

    df = pd.DataFrame(np.random.randint(0, 100, size=(nrows, 3)), columns=["A", "B", "C"])

    def get_split(v):
        if v < thresholds[0]:
            return 0
        if thresholds[0] <= v < thresholds[1]:
            return 1
        return 2

    df["split_col"] = df["C"].map(get_split).astype(np.int8)

    if isinstance(df_engine, DaskEngine):
        df = df_engine.df_lib.from_pandas(df, npartitions=npartitions)

    split_params = {
        "type": "fixed",
        "column": "split_col",
    }
    splitter = get_splitter(**split_params)

    backend = Mock()
    backend.df_engine = df_engine
    splits = splitter.split(df, backend)

    assert len(splits) == 3

    last_t = 0
    for split, t in zip(splits, thresholds):
        if isinstance(df_engine, DaskEngine):
            split = split.compute()

        assert np.all(split["C"] < t)
        assert np.all(split["C"] >= last_t)
        last_t = t


@pytest.mark.parametrize(
    ("df_engine", "nrows", "atol"),
    [
        pytest.param(PandasEngine(), 100, 1, id="pandas"),
        # Splitting with a distributed engine becomes more accurate with more rows.
        pytest.param(
            DaskEngine(_use_ray=False), 10000, 10, id="dask", marks=[pytest.mark.distributed, pytest.mark.distributed_d]
        ),
    ],
)
@pytest.mark.parametrize(
    "class_probs",
    [
        pytest.param(np.array([0.33, 0.33, 0.34]), id="balanced"),
        pytest.param(np.array([0.6, 0.2, 0.2]), id="imbalanced"),
    ],
)
def test_stratify_split(df_engine, nrows, atol, class_probs, ray_cluster_2cpu):
    npartitions = 10
    thresholds = np.cumsum((class_probs * nrows).astype(int))

    df = pd.DataFrame(np.random.randint(0, 100, size=(nrows, 3)), columns=["A", "B", "C"])

    def get_category(v):
        if v < thresholds[0]:
            return 0
        if thresholds[0] <= v < thresholds[1]:
            return 1
        return 2

    df["category"] = df.index.map(get_category).astype(np.int8)

    if isinstance(df_engine, DaskEngine):
        df = df_engine.df_lib.from_pandas(df, npartitions=npartitions)

    probs = (0.7, 0.1, 0.2)
    split_params = {
        "type": "stratify",
        "column": "category",
        "probabilities": probs,
    }
    splitter = get_splitter(**split_params)

    backend = Mock()
    backend.df_engine = df_engine
    splits = splitter.split(df, backend, random_seed=42)
    assert len(splits) == 3

    ratios = class_probs * nrows
    for split, p in zip(splits, probs):
        if isinstance(df_engine, DaskEngine):
            split = split.compute()
        for idx, r in enumerate(ratios):
            actual = np.sum(split["category"] == idx)
            expected = int(r * p)
            assert np.isclose(actual, expected, atol=atol)

    # Test determinism
    splits2 = splitter.split(df, backend, random_seed=7)
    for s1, s2 in zip(splits, splits2):
        if isinstance(df_engine, DaskEngine):
            s1 = s1.compute()
            s2 = s2.compute()
        assert not s1.equals(s2)

    splits3 = splitter.split(df, backend, random_seed=42)
    for s1, s3 in zip(splits, splits3):
        if isinstance(df_engine, DaskEngine):
            s1 = s1.compute()
            s3 = s3.compute()
        assert s1.equals(s3)


@pytest.mark.parametrize(
    ("df_engine", "atol"),
    [
        pytest.param(PandasEngine(), 1, id="pandas"),
        pytest.param(
            DaskEngine(_use_ray=False), 10, id="dask", marks=[pytest.mark.distributed, pytest.mark.distributed_d]
        ),
    ],
)
def test_single_occurrence_stratified_split(df_engine, atol, ray_cluster_2cpu):
    nrows = 1000
    df = pd.DataFrame(np.random.randint(0, 100, size=(nrows, 2)), columns=["A", "B"])
    # create 4 classes, where two of them each occurs once in the dataframe.
    df["category"] = (nrows // 2 - 1) * [0, 1] + [2, 3]

    if isinstance(df_engine, DaskEngine):
        df = df_engine.df_lib.from_pandas(df, npartitions=10)

    probs = (0.7, 0.1, 0.2)
    split_params = {
        "type": "stratify",
        "column": "category",
        "probabilities": probs,
    }
    splitter = get_splitter(**split_params)

    backend = Mock()
    backend.df_engine = df_engine
    splits = splitter.split(df, backend, random_seed=42)
    assert len(splits) == 3

    ratios = np.array([0.499, 0.499, 0.001, 0.001]) * nrows
    for split, p in zip(splits, probs):
        if isinstance(df_engine, DaskEngine):
            split = split.compute()
        for idx, r in enumerate(ratios):
            actual = np.sum(split["category"] == idx)
            expected = int(r * p)
            assert np.isclose(actual, expected, atol=atol)


def _split_by_category(categories, probabilities=(0.7, 0.1, 0.2), df_engine=None):
    """Returns the categories of the rows in each split of a stratified split."""
    df = pd.DataFrame({"category": categories})
    backend = Mock()
    backend.df_engine = df_engine or PandasEngine()
    if isinstance(df_engine, DaskEngine):
        df = df_engine.df_lib.from_pandas(df, npartitions=10)

    splitter = get_splitter(type="stratify", column="category", probabilities=list(probabilities))
    return [backend.df_engine.compute(split)["category"] for split in splitter.split(df, backend, random_seed=42)]


@pytest.mark.parametrize(
    ("df_engine",),
    [
        pytest.param(PandasEngine(), id="pandas"),
        pytest.param(DaskEngine(_use_ray=False), id="dask", marks=[pytest.mark.distributed, pytest.mark.distributed_d]),
    ],
)
@pytest.mark.parametrize("probabilities", [(0.8, 0.2, 0.0), (0.8, 0.0, 0.2), (1.0, 0.0, 0.0)])
def test_stratify_split_zero_probability_split_is_empty(probabilities, df_engine, ray_cluster_2cpu):
    splits = _split_by_category(["a"] * 60 + ["b"] * 40, probabilities, df_engine)

    assert [np.sum(split == "a") for split in splits] == pytest.approx([60 * p for p in probabilities])
    assert [np.sum(split == "b") for split in splits] == pytest.approx([40 * p for p in probabilities])


@pytest.mark.parametrize(
    ("df_engine", "n_categories", "n_rows", "atol"),
    [
        pytest.param(PandasEngine(), 2, 5, 1, id="pandas-2-categories-with-5-rows"),
        pytest.param(PandasEngine(), 2, 8, 1, id="pandas-2-categories-with-8-rows"),
        pytest.param(PandasEngine(), 12, 5, 1, id="pandas-12-categories-with-5-rows"),
        # Every partition is split on its own, and a category with one row in a partition is only for training there.
        pytest.param(
            DaskEngine(_use_ray=False),
            40,
            25,
            30,
            id="dask-40-categories-with-25-rows",
            marks=[pytest.mark.distributed, pytest.mark.distributed_d],
        ),
    ],
)
def test_stratify_split_few_rows_per_category(df_engine, n_categories, n_rows, atol, ray_cluster_2cpu):
    """scikit-learn refuses to split these data sets, because a split would have fewer rows than categories."""
    categories = np.random.RandomState(0).permutation(np.repeat(np.arange(n_categories), n_rows))

    splits = _split_by_category(categories, (0.7, 0.1, 0.2), df_engine)

    assert [len(split) for split in splits] == pytest.approx(len(categories) * np.array([0.7, 0.1, 0.2]), abs=atol)
    assert sorted(np.concatenate(splits)) == sorted(categories)
    assert set(splits[0]) == set(categories)


def test_stratify_split_logs_why_it_splits_without_scikit_learn(caplog):
    with caplog.at_level(logging.INFO, logger="ludwig.data.split"):
        _split_by_category(["a"] * 60 + ["b"] * 40, (0.8, 0.2, 0.0))

    assert "without scikit-learn, which refused probabilities [0.8, 0.2, 0.0] for 100 rows" in caplog.text


def test_stratify_split_keeps_the_splits_of_scikit_learn():
    """Models that are already trained have to be evaluated on the same rows after an update."""
    categories = pd.Series(["a"] * 60 + ["b"] * 40)
    train, rest = train_test_split(categories, stratify=categories, test_size=1.0 - 0.7, random_state=42)
    validation, test = train_test_split(rest, stratify=rest, test_size=0.2 / (0.1 + 0.2), random_state=42)

    for split, expected in zip(_split_by_category(categories), (train, validation, test)):
        pd.testing.assert_series_equal(split, expected, check_names=False)


@pytest.mark.parametrize(
    ("df_engine",),
    [
        pytest.param(PandasEngine(), id="pandas"),
        pytest.param(DaskEngine(_use_ray=False), id="dask", marks=[pytest.mark.distributed, pytest.mark.distributed_d]),
    ],
)
@pytest.mark.parametrize("format", ["str", "datetime"])
def test_datetime_split(format, df_engine, ray_cluster_2cpu):
    nrows = 100
    npartitions = 10

    df = pd.DataFrame(np.random.randint(0, 100, size=(nrows, 3)), columns=["A", "B", "C"])

    def random_date(*args, **kwargs):
        start = datetime.strptime("1/1/1990 1:30 PM", "%m/%d/%Y %I:%M %p")
        end = datetime.strptime("1/1/2022 4:50 AM", "%m/%d/%Y %I:%M %p")
        delta = end - start
        int_delta = (delta.days * 24 * 60 * 60) + delta.seconds
        random_second = randrange(int_delta)
        t = start + timedelta(seconds=random_second)
        return str(t) if format == "str" else t

    df["date_col"] = df["C"].map(random_date)

    if isinstance(df_engine, DaskEngine):
        df = df_engine.df_lib.from_pandas(df, npartitions=npartitions)

    probs = (0.7, 0.1, 0.2)
    split_params = {
        "type": "datetime",
        "column": "date_col",
        "probabilities": probs,
    }
    splitter = get_splitter(**split_params)

    backend = Mock()
    backend.df_engine = df_engine
    splits = splitter.split(df, backend)

    assert len(splits) == 3

    min_datestr = "1990-01-01 00:00:00"
    for split, p in zip(splits, probs):
        if isinstance(df_engine, DaskEngine):
            # Dask splitting is not exact, so apply soft constraint here
            split = split.compute()
            assert len(split) >= 1
            # Dask splitting is not exact, so we can potentially apply soft constraint. However, this can also be flaky:
            # https://github.com/ludwig-ai/ludwig/actions/runs/4590907163/jobs/8106746310?pr=3315.
            # assert np.isclose(len(split), int(nrows * p), atol=15)
        else:
            assert len(split) == int(nrows * p)

        assert np.all(split["date_col"] > min_datestr)
        min_datestr = split["date_col"].max()


# Dates without a time are a day apart. Dates with a time are 7 hours apart, so most days have several of them.
DAILY = timedelta(days=1)
HOURLY = timedelta(hours=7)


def _utc_timestamp(moment):
    return moment.replace(tzinfo=UTC).timestamp()


@pytest.mark.parametrize(
    ("to_raw_date", "step"),
    [
        pytest.param(lambda moment: f"{moment.month}/{moment.day}/{moment.year}", DAILY, id="6/25/2023"),
        pytest.param(lambda moment: f"{moment.month}-{moment.day}-{moment.year}", DAILY, id="6-25-2023"),
        pytest.param(lambda moment: moment.strftime("%d-%b-%y"), DAILY, id="25-Jun-23"),
        pytest.param(lambda moment: moment.strftime("%Y-%m-%d %H:%M:%S"), HOURLY, id="iso"),
        pytest.param(
            lambda moment: moment.strftime("%Y-%m-%d %H:%M") if moment.day % 2 else moment.strftime("%B %d, %Y %H:%M"),
            HOURLY,
            id="mixed-formats",
        ),
        pytest.param(
            lambda moment: (
                moment.replace(tzinfo=UTC).astimezone(timezone(timedelta(hours=moment.day % 5 - 2))).isoformat()
            ),
            HOURLY,
            id="mixed-time-zones",
        ),
        pytest.param(lambda moment: int(_utc_timestamp(moment)), HOURLY, id="epoch-seconds"),
        pytest.param(lambda moment: int(_utc_timestamp(moment) * 1000), HOURLY, id="epoch-milliseconds"),
        pytest.param(lambda moment: str(int(_utc_timestamp(moment))), HOURLY, id="epoch-seconds-text"),
        pytest.param(_utc_timestamp, HOURLY, id="epoch-seconds-float"),
        pytest.param(lambda moment: moment, HOURLY, id="datetime"),
        pytest.param(lambda moment: pd.Timestamp(moment, tz="UTC"), HOURLY, id="timestamp"),
        pytest.param(lambda moment: np.datetime64(moment), HOURLY, id="datetime64"),
        pytest.param(create_vector_from_datetime_obj, HOURLY, id="preprocessed-list"),
        pytest.param(
            lambda moment: np.array(create_vector_from_datetime_obj(moment), dtype=np.int32),
            HOURLY,
            id="preprocessed-array",
        ),
    ],
)
def test_datetime_split_sorts_every_kind_of_date(to_raw_date, step):
    """The split reads dates as the date feature does, so it sorts every date that a date feature accepts."""
    # From September 20 on, dates like 9/30/2023 have 9 characters and dates like 10/1/2023 have 10.
    moments = [datetime(2023, 9, 20, 8, 30) + step * rank for rank in range(100)]
    ranks = list(range(100))
    Random(0).shuffle(ranks)
    df = pd.DataFrame(
        {"date_col": pd.Series([to_raw_date(moments[rank]) for rank in ranks], dtype=object), "rank": ranks}
    )

    backend = Mock()
    backend.df_engine = PandasEngine()
    splitter = get_splitter(type="datetime", column="date_col", probabilities=[0.7, 0.1, 0.2])
    train, validation, test = splitter.split(df, backend)

    assert train["rank"].tolist() == list(range(70))
    assert validation["rank"].tolist() == list(range(70, 80))
    assert test["rank"].tolist() == list(range(80, 100))


def test_datetime_sort_keys_of_iso_texts_match_those_of_other_dates():
    """ISO 8601 texts take a faster path, and Dask partitions can take either, so both have to give the same keys."""
    from ludwig.data.split import datetime_sort_key, datetime_sort_keys

    iso_texts = pd.Series(["2023-06-25", "2023-06-25 13:45:10.5", "2023-06-25T13:45:10+02:00", "1999-12-31T23:59:59Z"])
    same_dates = [datetime(2023, 6, 25), "6/25/2023 1:45:10.5 PM", 1687693510, datetime(1999, 12, 31, 23, 59, 59)]

    assert datetime_sort_keys(iso_texts).tolist() == [datetime_sort_key(text) for text in iso_texts]
    assert datetime_sort_keys(iso_texts).tolist() == datetime_sort_keys(pd.Series(same_dates, dtype=object)).tolist()


@pytest.mark.parametrize(
    ("raw_date", "message"),
    [
        pytest.param(None, "needs a date in every row", id="none"),
        pytest.param(float("nan"), "needs a date in every row", id="nan"),
        pytest.param("not a date", "could not read 'not a date'", id="text"),
        pytest.param([2023, 6, 25], "has 9 numbers, found 3", id="short-list"),
    ],
)
def test_datetime_split_names_the_value_it_cannot_read(raw_date, message):
    df = pd.DataFrame({"date_col": pd.Series(["2023-06-24", raw_date, "2023-06-26"], dtype=object)})
    backend = Mock()
    backend.df_engine = PandasEngine()

    with pytest.raises(ValueError, match=message):
        get_splitter(type="datetime", column="date_col").split(df, backend)


def _split_by_date(df, df_engine, probabilities):
    """Returns the ranks of the rows in each split of a datetime split, as preprocessing does it."""
    backend = Mock()
    backend.df_engine = df_engine
    params = {"split": {"type": "datetime", "column": "date_col", "probabilities": probabilities}}
    return [df_engine.compute(split)["rank"].tolist() for split in split_dataset(df, params, backend)]


@pytest.mark.parametrize(
    ("nrows", "probabilities", "sizes"),
    [
        (9, (0.7, 0.1, 0.2), [6, 0, 3]),
        (19, (0.7, 0.1, 0.2), [13, 1, 5]),
        (99, (0.8, 0.2, 0.0), [79, 20, 0]),
        (99, (0.8, 0.0, 0.2), [79, 0, 20]),
        # 1 - 0.8 - 0.2 is -5.6e-17, which is not above 0 either.
        (99, (0.8, 0.2, 1 - 0.8 - 0.2), [79, 20, 0]),
    ],
)
def test_datetime_split_keeps_the_newest_rows(nrows, probabilities, sizes):
    """The size of each split is rounded down, and the last split also gets the rows that are left over."""
    df = pd.DataFrame({"date_col": pd.date_range("2023-01-01", periods=nrows), "rank": range(nrows)})

    splits = _split_by_date(df.sample(frac=1, random_state=0), PandasEngine(), probabilities)

    assert [len(split) for split in splits] == sizes
    assert sum(splits, []) == list(range(nrows))


@pytest.mark.distributed
@pytest.mark.distributed_d
@pytest.mark.parametrize(
    ("nrows", "npartitions", "probabilities", "sizes"),
    [
        (120, 12, (0.7, 0.1, 0.2), [80, 10, 30]),
        (140, 14, (0.7, 0.1, 0.2), [100, 10, 30]),
        (100, 10, (0.8, 0.2, 0.0), [80, 20, 0]),
        (100, 10, (0.8, 0.0, 0.2), [80, 0, 20]),
        (120, 12, (0.8, 0.2, 1 - 0.8 - 0.2), [100, 20, 0]),
        (100, 1, (0.7, 0.15, 0.15), [70, 15, 15]),
    ],
)
def test_datetime_split_keeps_the_newest_partitions(nrows, npartitions, probabilities, sizes, ray_cluster_2cpu):
    """Dask splits by partition, as close to the probabilities as whole partitions allow.

    If there are too few partitions for the probabilities, they are divided first.
    """
    df = pd.DataFrame({"date_col": pd.date_range("2023-01-01", periods=nrows), "rank": range(nrows)})
    df_engine = DaskEngine(_use_ray=False)

    splits = _split_by_date(df_engine.df_lib.from_pandas(df, npartitions=npartitions), df_engine, probabilities)

    assert [len(split) for split in splits] == sizes
    assert sum(splits, []) == list(range(nrows))


@pytest.mark.parametrize(
    ("df_engine",),
    [
        pytest.param(PandasEngine(), id="pandas"),
        pytest.param(DaskEngine(_use_ray=False), id="dask", marks=[pytest.mark.distributed, pytest.mark.distributed_d]),
    ],
)
def test_hash_split(df_engine, ray_cluster_2cpu):
    nrows = 100
    npartitions = 10

    df = pd.DataFrame(np.random.randint(0, 100, size=(nrows, 3)), columns=["A", "B", "C"])
    df["id"] = np.arange(0, 100)

    if isinstance(df_engine, DaskEngine):
        df = df_engine.df_lib.from_pandas(df, npartitions=npartitions)

    probabilities = [0.8, 0.1, 0.1]
    split_params = {"type": "hash", "column": "id", "probabilities": probabilities}
    splitter = get_splitter(**split_params)

    backend = Mock()
    backend.df_engine = df_engine
    splits = splitter.split(df, backend)
    assert len(splits) == 3
    if isinstance(df_engine, DaskEngine):
        splits = [split.compute() for split in splits]

    # IDs should not overlap between splits
    assert all([set(split1["id"]).isdisjoint(set(split2["id"])) for split1, split2 in combinations(splits, 2)])

    for split, p in zip(splits, probabilities):
        # Should be approximately the same size as the desired proportion
        assert nrows * p - 5 <= len(split["id"]) <= nrows * p + 5

    # Need to ensure deterministic splitting even as we append data
    df2 = pd.DataFrame(np.random.randint(0, 100, size=(nrows, 3)), columns=["A", "B", "C"])
    df2["id"] = np.arange(100, 200)

    nrows *= 2

    df = df_engine.df_lib.concat([df, df2])

    splits2 = splitter.split(df, backend)
    assert len(splits2) == 3
    if isinstance(df_engine, DaskEngine):
        splits2 = [split.compute() for split in splits2]

    # IDs should not overlap between splits
    assert all([set(split1["id"]).isdisjoint(set(split2["id"])) for split1, split2 in combinations(splits2, 2)])

    for split1, split2, p in zip(splits, splits2, probabilities):
        ids1 = set(split1["id"].values.tolist())
        ids2 = set(split2["id"].values.tolist())

        assert nrows * p - 10 <= len(ids2) <= nrows * p + 10

        # All elements from the first round of splitting are in the same split, even after appending
        # more rows
        assert ids1.issubset(ids2)


def _split_groups(df, column="user", probabilities=(0.7, 0.1, 0.2), random_seed=42, df_engine=None):
    backend = Mock()
    backend.df_engine = df_engine or PandasEngine()
    splitter = get_splitter(type="group", column=column, probabilities=list(probabilities))
    return splitter.split(df, backend, random_seed=random_seed)


def _uneven_groups_dataframe(n_groups=200, seed=0) -> pd.DataFrame:
    group_sizes = np.random.RandomState(seed).randint(1, 20, size=n_groups)
    return pd.DataFrame({"user": np.repeat([f"user_{i}" for i in range(n_groups)], group_sizes)})


@pytest.mark.parametrize(
    ("df_engine",),
    [
        pytest.param(PandasEngine(), id="pandas"),
        pytest.param(DaskEngine(_use_ray=False), id="dask", marks=[pytest.mark.distributed, pytest.mark.distributed_d]),
    ],
)
def test_group_split_keeps_groups_together_and_approaches_proportions(df_engine, ray_cluster_2cpu):
    df = _uneven_groups_dataframe()
    df = df.sample(frac=1, random_state=0).reset_index(drop=True)
    n_rows = len(df)
    if isinstance(df_engine, DaskEngine):
        df = df_engine.df_lib.from_pandas(df, npartitions=5)

    splits = _split_groups(df, df_engine=df_engine)
    if isinstance(df_engine, DaskEngine):
        splits = [split.compute() for split in splits]

    assert all(set(a["user"]).isdisjoint(b["user"]) for a, b in combinations(splits, 2))
    assert sum(len(split) for split in splits) == n_rows
    assert all(list(split.columns) == ["user"] for split in splits)
    for split, probability in zip(splits, (0.7, 0.1, 0.2)):
        # The error is bounded by the size of the largest group, 19 rows.
        assert abs(len(split) - n_rows * probability) < 19


def test_group_split_is_deterministic_by_seed_and_independent_of_row_order():
    df = _uneven_groups_dataframe()

    train_groups = set(_split_groups(df, random_seed=1)[0]["user"])

    assert set(_split_groups(df, random_seed=1)[0]["user"]) == train_groups
    assert set(_split_groups(df.sample(frac=1, random_state=3), random_seed=1)[0]["user"]) == train_groups
    assert set(_split_groups(df, random_seed=2)[0]["user"]) != train_groups


def test_group_split_does_not_modify_input():
    df = _uneven_groups_dataframe()
    _split_groups(df)
    assert list(df.columns) == ["user"]


@pytest.mark.parametrize("random_seed", range(5))
def test_group_split_fills_every_nonempty_split_with_the_minimum_number_of_groups(random_seed):
    df = pd.DataFrame({"user": ["a"] * 50 + ["b"] * 3 + ["c"] * 2})
    splits = _split_groups(df, random_seed=random_seed)
    assert [split["user"].nunique() for split in splits] == [1, 1, 1]


def test_group_split_zero_probability_split_is_empty():
    train, validation, test = _split_groups(_uneven_groups_dataframe(), probabilities=(0.8, 0.2, 0.0))
    assert len(train) > len(validation) > 0
    assert test is None


def test_group_split_treats_missing_values_as_one_group():
    df = pd.DataFrame({"user": [1.0, 1.0, 2.0, 3.0, np.nan, np.nan, np.nan, 4.0]})
    splits = [split for split in _split_groups(df, probabilities=(0.5, 0.25, 0.25))]
    assert sorted(int(split["user"].isna().sum()) for split in splits) == [0, 0, 3]


def test_group_split_missing_column_raises():
    with pytest.raises(ValueError, match="Group split column 'patient' was not found"):
        _split_groups(_uneven_groups_dataframe(), column="patient")


def test_group_split_fewer_groups_than_nonempty_splits_raises():
    df = pd.DataFrame({"user": ["a"] * 10 + ["b"] * 10})
    with pytest.raises(ValueError, match="3 non-empty splits.*only 2 distinct"):
        _split_groups(df)
    # Two groups are enough for two non-empty splits.
    assert [len(split) for split in _split_groups(df, probabilities=(0.5, 0.0, 0.5)) if split is not None] == [10, 10]


@pytest.mark.parametrize(
    ("split_config", "error"),
    [
        ({"type": "group"}, "requires `preprocessing.split.column`"),
        ({"type": "group", "column": "user", "probabilities": [0.8, 0.2]}, "three non-negative `probabilities`"),
        ({"type": "group", "column": "user", "probabilities": [0.0, 0.5, 0.5]}, "positive one for train"),
    ],
)
def test_group_split_invalid_config_raises(split_config, error):
    with pytest.raises(ConfigValidationError, match=error):
        ModelConfig.from_dict(_group_split_model_config(split_config))


def test_group_split_from_config_through_preprocessing():
    df = _uneven_groups_dataframe(n_groups=30)
    df["x"] = np.arange(len(df), dtype=float)
    df["y"] = np.arange(len(df)) % 2 == 0
    user_of_x = dict(zip(df["x"], df["user"]))
    config_dict = _group_split_model_config({"type": "group", "column": "user"})
    # Keep the raw values, which identify the rows after preprocessing.
    config_dict["input_features"][0]["preprocessing"] = {"normalization": None}
    config = ModelConfig.from_dict(config_dict)

    *datasets, _ = preprocess_for_training(
        config,
        dataset=df,
        preprocessing_params=config.preprocessing.to_dict(),
        skip_save_processed_input=True,
        backend=initialize_backend("local"),
    )

    x_column = config.input_features[0].proc_column
    groups = [{user_of_x[x] for x in dataset.dataset[x_column].tolist()} for dataset in datasets]
    assert all(groups)
    assert all(a.isdisjoint(b) for a, b in combinations(groups, 2))


def _group_split_model_config(split_config: dict) -> dict:
    return {
        "input_features": [{"name": "x", "type": "number"}],
        "output_features": [{"name": "y", "type": "binary"}],
        "preprocessing": {"split": split_config},
    }


@pytest.mark.parametrize("dtype", [object, "string"])
@pytest.mark.parametrize("split_type", ["group", "hash"])
def test_missing_values_of_the_split_column_are_kept_together(split_type, dtype):
    """Rows without a value used to be dropped. The name of the column is one that preprocessing changes."""
    df = _uneven_groups_dataframe(n_groups=30).rename(columns={"user": "user.id"})
    df.loc[df.index % 10 == 0, "user.id"] = None
    df["user.id"] = df["user.id"].astype(dtype)
    df["x"] = np.arange(len(df), dtype=float)
    df["y"] = np.arange(len(df)) % 2 == 0
    config_dict = _group_split_model_config({"type": split_type, "column": "user.id"})
    config_dict["input_features"][0]["preprocessing"] = {"normalization": None}
    config = ModelConfig.from_dict(config_dict)

    *datasets, _ = preprocess_for_training(
        config,
        dataset=df,
        preprocessing_params=config.preprocessing.to_dict(),
        skip_save_processed_input=True,
        backend=initialize_backend("local"),
    )

    x_column = config.input_features[0].proc_column
    rows = [set(dataset.dataset[x_column].tolist()) for dataset in datasets]
    assert sum(map(len, rows)) == len(df)
    rows_without_value = set(df["x"][df["user.id"].isna()])
    assert sum(bool(split_rows & rows_without_value) for split_rows in rows) == 1


@pytest.mark.parametrize("random_seed", range(20))
def test_group_split_puts_groups_that_are_too_large_for_the_other_splits_in_train(random_seed):
    group_sizes = {"large": 600, **{f"small_{i}": 10 for i in range(40)}}
    df = pd.DataFrame({"user": np.repeat(list(group_sizes), list(group_sizes.values()))})

    train, validation, test = _split_groups(df, random_seed=random_seed)

    assert "large" in set(train["user"])
    assert [len(train), len(validation), len(test)] == pytest.approx([700, 100, 200], abs=10)

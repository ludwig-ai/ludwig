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
"""Unit tests for ludwig.utils.dataset_quality."""

import datetime
import decimal
import uuid

import numpy as np
import pandas as pd
import pytest

from ludwig.utils.dataset_quality import (
    check_dataset_quality,
    CheckStatus,
    drop_quality_issues,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clean_df(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "feature_a": rng.standard_normal(n),
            "feature_b": rng.integers(0, 5, size=n).astype(float),
            "feature_c": rng.standard_normal(n),
            "label": rng.choice(["cat", "dog"], size=n),
        }
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_clean_dataset_passes():
    df = _clean_df(500)
    report = check_dataset_quality(df, target_column="label", dataset_name="test", min_rows=200)
    assert report.passed


def test_too_few_rows_fails():
    df = _clean_df(50)
    report = check_dataset_quality(df, target_column="label", min_rows=200)
    failure_names = [c.name for c in report.failures]
    assert "minimum_size" in failure_names


def test_too_few_features_fails():
    # Only 1 non-target column
    df = pd.DataFrame({"feature_a": range(300), "label": [0, 1] * 150})
    report = check_dataset_quality(df, target_column="label", min_features=2)
    failure_names = [c.name for c in report.failures]
    assert "minimum_features" in failure_names


def test_constant_column_warns():
    df = _clean_df(300)
    df["constant"] = 42  # all same value
    report = check_dataset_quality(df, target_column="label")
    check_statuses = {c.name: c.status for c in report.checks}
    assert check_statuses["constant_columns"] == CheckStatus.WARN


def test_near_duplicate_warns():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(300)
    df = pd.DataFrame(
        {
            "a": x,
            "b": x,  # perfectly correlated with a
            "label": rng.choice([0, 1], size=300),
        }
    )
    report = check_dataset_quality(df, target_column="label")
    check_statuses = {c.name: c.status for c in report.checks}
    assert check_statuses["near_duplicate_columns"] == CheckStatus.WARN


def test_target_leakage_fails():
    rng = np.random.default_rng(2)
    target = rng.standard_normal(300)
    leaky = target + rng.standard_normal(300) * 0.001  # r > 0.99
    df = pd.DataFrame(
        {
            "leaky_feature": leaky,
            "other": rng.standard_normal(300),
            "target": target,
        }
    )
    report = check_dataset_quality(df, target_column="target")
    failure_names = [c.name for c in report.failures]
    assert "target_leakage" in failure_names


@pytest.mark.parametrize("target_type", [float, str])
@pytest.mark.parametrize("feature_name", ["leaky_feature", "__target__"])
def test_target_leakage_with_repeated_index_fails(target_type: type, feature_name: str):
    """Parts of a dataset that were put together with `pd.concat` keep their index."""
    values = np.random.default_rng(2).integers(2, size=(200, 2)).astype(float)
    df = pd.DataFrame(values, columns=[feature_name, "other"], index=[*range(100), *range(100)])
    df["target"] = df[feature_name].astype(target_type)

    report = check_dataset_quality(df, target_column="target")

    (failure,) = [check for check in report.failures if check.name == "target_leakage"]
    assert [column for column, _ in failure.details["leaking_columns"]] == [feature_name]


@pytest.mark.parametrize("dtype", ["bool", "boolean"])
def test_target_leakage_of_a_boolean_feature_fails(dtype: str):
    """A flag that gives the target away is reported like a 0/1 column with the same values."""
    df = _clean_df()
    df["flag"] = (df["label"] == "dog").astype(dtype)
    df["other_flag"] = (df["feature_a"] > 0).astype(dtype)

    report = check_dataset_quality(df, target_column="label")

    check = next(check for check in report.checks if check.name == "target_leakage")
    assert check.status == CheckStatus.FAIL
    assert [column for column, _ in check.details["leaking_columns"]] == ["flag"]


def test_id_column_warns():
    df = pd.DataFrame(
        {
            "id": range(300),  # sequential integer
            "feature": np.random.default_rng(3).standard_normal(300),
            "label": [0, 1] * 150,
        }
    )
    report = check_dataset_quality(df, target_column="label")
    check_statuses = {c.name: c.status for c in report.checks}
    assert check_statuses["id_columns"] == CheckStatus.WARN


def test_id_columns_only_contains_ids():
    n = 300
    rng = np.random.default_rng(6)
    ids = pd.DataFrame(
        {
            "id": rng.permutation(n) + 5000,
            "id_with_missing_values": [None, *range(1, n)],
            "id_as_text": [f"{i:06d}" for i in range(n)],
            "name": [f" user-{i}" for i in range(n)],
        }
    )
    features = pd.DataFrame(
        {
            "age": np.arange(n) % 60 + 18,
            "is_member": np.arange(n) % 2,
            "price": rng.gamma(2, 50, n),
            "price_as_text": [f"{price:.6f}" for price in rng.gamma(2, 50, n)],
            "time": pd.date_range("2024-01-01", periods=n),
            "duration": pd.to_timedelta(range(n), unit="h"),
            "review": [f"I bought this {i} days ago" for i in range(n)],
        }
    )
    df = pd.concat([ids, features], axis=1).assign(target=range(n))

    report = check_dataset_quality(df, target_column="target")
    details = {c.name: c.details for c in report.checks}
    assert details["id_columns"] == {"id_columns": list(ids.columns)}
    assert list(drop_quality_issues(df, report).columns) == [*features.columns, "target"]


NUM_ROWS = 300
DAYS = pd.date_range("2024-01-01", periods=NUM_ROWS)
MEASUREMENTS = np.random.default_rng(7).normal(scale=50, size=NUM_ROWS)


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(np.random.default_rng(8).permutation(10**6)[:NUM_ROWS], id="integers"),
        pytest.param(pd.array([None, *range(1, NUM_ROWS)], dtype="Int64"), id="nullable_integers"),
        pytest.param([10**25 + i for i in range(NUM_ROWS)], id="large_integers"),
        pytest.param([f"{i:06d}" for i in range(NUM_ROWS)], id="integers_as_text"),
        pytest.param([i if i % 2 else f"a{i}" for i in range(NUM_ROWS)], id="mixed"),
        pytest.param([uuid.UUID(int=i) for i in range(NUM_ROWS)], id="uuid"),
        pytest.param([str(uuid.UUID(int=i)) for i in range(NUM_ROWS)], id="uuid_as_text"),
        pytest.param([f"INV-2024-{i:05d}" for i in range(NUM_ROWS)], id="invoice"),
        pytest.param([f"user{i}@example.com" for i in range(NUM_ROWS)], id="email"),
        pytest.param(pd.Categorical([f"user_{i}" for i in range(NUM_ROWS)]), id="category"),
    ],
)
def test_ids_are_dropped(values):
    df = pd.DataFrame({"column": values, "label": np.arange(NUM_ROWS) % 2})
    report = check_dataset_quality(df, target_column="label")
    assert list(drop_quality_issues(df, report).columns) == ["label"]


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([str(day.date()) for day in DAYS], id="date_as_text"),
        pytest.param([day.strftime("%m/%d/%Y") for day in DAYS], id="us_date_as_text"),
        pytest.param([day.isoformat() for day in DAYS], id="datetime_as_text"),
        pytest.param([day.date() for day in DAYS], id="date"),
        pytest.param([datetime.time(i // 60, i % 60) for i in range(NUM_ROWS)], id="time"),
        pytest.param(DAYS.to_period("D"), id="period"),
        pytest.param([f"images/{i}.png" for i in range(NUM_ROWS)], id="path"),
        pytest.param([f"image_{i}.png" for i in range(NUM_ROWS)], id="file_name"),
        pytest.param([f"https://example.com/{i}" for i in range(NUM_ROWS)], id="url"),
        pytest.param([f"\u5f88\u597d{chr(0x4E00 + i)}" for i in range(NUM_ROWS)], id="text_without_spaces"),
        pytest.param([format(i, "0200b").translate({48: "A", 49: "C"}) for i in range(NUM_ROWS)], id="dna"),
        pytest.param([f"{value:.4f},{value:.2f}" for value in MEASUREMENTS], id="vector_as_text"),
        pytest.param([f"${value:,.4f}" for value in MEASUREMENTS], id="money"),
        pytest.param([decimal.Decimal(f"{value:.6f}") for value in MEASUREMENTS], id="decimal"),
        pytest.param(np.where(np.arange(NUM_ROWS) == 1, np.inf, MEASUREMENTS), id="infinity"),
        pytest.param(np.arange(NUM_ROWS) - 150, id="negative_integers"),
        pytest.param(MEASUREMENTS + 1j, id="complex"),
        pytest.param([bytes([i // 256, i % 256]) for i in range(NUM_ROWS)], id="bytes"),
        pytest.param([[i, i + 1] for i in range(NUM_ROWS)], id="list"),
        pytest.param([{"key": i} for i in range(NUM_ROWS)], id="dictionary"),
        pytest.param([None, *(np.eye(1, 2000, i)[0] for i in range(1, NUM_ROWS))], id="array"),
    ],
)
@pytest.mark.parametrize("is_target", [False, True])
def test_columns_that_differ_in_every_row_are_kept(values, is_target: bool):
    df = pd.DataFrame({"column": pd.Series(values), "other": np.arange(NUM_ROWS) % 2})
    report = check_dataset_quality(df, target_column="column" if is_target else "other")
    assert list(drop_quality_issues(df, report).columns) == ["column", "other"]


def test_constant_lists_are_dropped():
    df = pd.DataFrame({"list": [[1, 2]] * NUM_ROWS, "label": np.arange(NUM_ROWS) % 2})
    report = check_dataset_quality(df, target_column="label")
    assert list(drop_quality_issues(df, report).columns) == ["label"]
    assert df["list"].iloc[0] == [1, 2]


def test_repeated_column_names_raise():
    with pytest.raises(ValueError, match=r"repeated: \['a'\]"):
        check_dataset_quality(pd.DataFrame([[1, 2, 3]], columns=["a", "a", "b"]))


def test_class_imbalance_warns():
    rng = np.random.default_rng(4)
    n = 10_000
    # Minority class is 0.1% of rows (10 samples out of 10000)
    labels = np.array([0] * (n - 10) + [1] * 10)
    df = pd.DataFrame(
        {
            "feature": rng.standard_normal(n),
            "label": labels,
        }
    )
    report = check_dataset_quality(df, target_column="label")
    check_statuses = {c.name: c.status for c in report.checks}
    assert check_statuses["class_imbalance"] == CheckStatus.WARN


def test_categories_without_rows_are_not_a_minority_class():
    """The rows of a class can be filtered out, while the column still has its category."""
    df = _clean_df()
    df["label"] = pd.Categorical(df["label"], categories=["bird", "cat", "dog"])

    report = check_dataset_quality(df, target_column="label")

    check = next(check for check in report.checks if check.name == "class_imbalance")
    assert check.status == CheckStatus.PASS
    assert check.details["minority_count"] == df["label"].value_counts()[["cat", "dog"]].min()


def test_single_class_fails():
    df = pd.DataFrame(
        {
            "feature": range(300),
            "label": ["cat"] * 300,  # only 1 distinct value
        }
    )
    report = check_dataset_quality(df, target_column="label")
    failure_names = [c.name for c in report.failures]
    assert "single_class" in failure_names


def test_drop_quality_issues_removes_constant():
    df = _clean_df(300)
    df["constant_col"] = 7
    report = check_dataset_quality(df, target_column="label")
    cleaned = drop_quality_issues(df, report)
    assert "constant_col" not in cleaned.columns


def test_drop_quality_issues_removes_id():
    df = pd.DataFrame(
        {
            "id_col": range(300),
            "feature": np.random.default_rng(5).standard_normal(300),
            "label": [0, 1] * 150,
        }
    )
    report = check_dataset_quality(df, target_column="label")
    cleaned = drop_quality_issues(df, report)
    assert list(cleaned.columns) == ["feature", "label"]


def test_drop_quality_issues_keeps_a_constant_target():
    df = pd.DataFrame({"feature": np.random.default_rng(5).standard_normal(300), "constant": 0, "label": 1})
    report = check_dataset_quality(df, target_column="label")
    assert "single_class" in {check.name for check in report.failures}
    assert list(drop_quality_issues(df, report).columns) == ["feature", "label"]


def test_summary_string():
    df = _clean_df(500)
    report = check_dataset_quality(df, target_column="label")
    summary = report.summary()
    assert isinstance(summary, str)
    assert len(summary) > 0


def test_report_passed_property():
    df = _clean_df(500)
    report = check_dataset_quality(df, target_column="label", min_rows=200)
    # A clean 500-row df should pass
    assert report.passed is True


def test_report_failures_property():
    df = _clean_df(50)  # too few rows
    report = check_dataset_quality(df, target_column="label", min_rows=200)
    assert len(report.failures) > 0
    for f in report.failures:
        assert f.status == CheckStatus.FAIL

import os

import pandas as pd

from ludwig.datasets.dataset_config import DatasetConfig
from ludwig.datasets.loaders import kdd_loader
from ludwig.datasets.loaders.kdd_loader import (
    KDDCup2009Loader,
    process_categorical_features,
    process_number_features,
)


def test_process_categorical_features():
    df = pd.DataFrame({"num": [1, 2], "cat": ["a", None], "empty": [float("nan"), float("nan")]})

    df = process_categorical_features(df, {1, 2})

    assert df["cat"].tolist() == ["a", ""]
    assert df["empty"].tolist() == ["", ""]
    assert df["num"].tolist() == [1, 2]


def test_process_number_features():
    df = pd.DataFrame({"num": [1, 2], "cat": ["a", "b"]})

    df = process_number_features(df, {1})

    assert df["num"].dtype == float
    assert df["cat"].tolist() == ["a", "b"]


def test_transform_dataframe_processes_test_split(tmp_path, monkeypatch):
    # Column 1 is categorical: the training rows all have a value, the test split has a missing category
    monkeypatch.setattr(kdd_loader, "categorical_features", {1})
    loader = KDDCup2009Loader(
        DatasetConfig(version="1.0", name="kdd_test"),
        cache_dir=str(tmp_path),
        task_name="churn",
        include_test_download=True,
    )
    raw_dir = loader.raw_dataset_dir
    os.makedirs(raw_dir)
    pd.DataFrame({"num": [1, 2], "cat": [None, "b"]}).to_csv(
        os.path.join(raw_dir, "orange_small_test.data"), sep="\t", index=False
    )
    for filename, lines in (
        ("orange_small_train_churn.labels", ["1", "-1"]),
        ("stratified_train_idx_churn.txt", ["0"]),
        ("stratified_test_idx_churn.txt", ["1"]),
    ):
        with open(os.path.join(raw_dir, filename), "w") as f:
            f.write("\n".join(lines) + "\n")

    train_df = pd.DataFrame({"num": [3, 4], "cat": ["a", "c"]})
    df = loader.transform_dataframe(train_df)

    test_rows = df[df["split"] == 2]
    assert test_rows["cat"].tolist() == ["", "b"]
    assert test_rows["num"].dtype == float
    assert df["num"].dtype == float

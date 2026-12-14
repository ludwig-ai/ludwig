import pandas as pd

from ludwig.datasets.loaders.kdd_loader import process_categorical_features, process_number_features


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

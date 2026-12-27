import numpy as np
import pandas as pd
import pytest

from ludwig.backend.base import LocalBackend
from ludwig.constants import BALANCE_PERCENTAGE_TOLERANCE, NAME
from ludwig.data.preprocessing import balance_data


@pytest.mark.parametrize(
    "method, balance",
    [
        ("oversample_minority", 0.25),
        ("oversample_minority", 0.5),
        ("oversample_minority", 0.75),
        ("undersample_majority", 0.25),
        ("undersample_majority", 0.5),
        ("undersample_majority", 0.75),
        ("undersample_majority", 0.9),
    ],
)
def test_balance(method, balance):
    config = {
        "input_features": [
            {"name": "Index", "proc_column": "Index", "type": "number"},
            {"name": "random_1", "proc_column": "random_1", "type": "number"},
            {"name": "random_2", "proc_column": "random_2", "type": "number"},
        ],
        "output_features": [{"name": "Label", "proc_column": "Label", "type": "binary"}],
        "preprocessing": {"oversample_minority": None, "undersample_majority": None},
    }
    input_df = pd.DataFrame(
        {
            "Index": np.arange(0, 200, 1),
            "random_1": np.random.randint(0, 50, 200),
            "random_2": np.random.choice(["Type A", "Type B", "Type C", "Type D"], 200),
            "Label": np.concatenate((np.zeros(180), np.ones(20))),
            "split": np.zeros(200),
        }
    )

    config["preprocessing"][method] = balance
    backend = LocalBackend()

    test_df = balance_data(input_df, config["output_features"], config["preprocessing"], backend, 42)
    target = config["output_features"][0][NAME]
    majority_class = test_df[target].value_counts()[test_df[target].value_counts().idxmax()]
    minority_class = test_df[target].value_counts()[test_df[target].value_counts().idxmin()]
    new_class_balance = round(minority_class / majority_class, 2)

    assert abs(balance - new_class_balance) < BALANCE_PERCENTAGE_TOLERANCE


@pytest.mark.parametrize(
    "method, balance, n_majority, n_minority, expected_majority, expected_minority",
    [
        ("oversample_minority", 0.5, 90, 10, 90, 45),
        ("oversample_minority", 0.2, 90, 10, 90, 18),
        ("oversample_minority", 0.5, 60, 40, 60, 40),
        ("oversample_minority", 1.0, 50, 50, 50, 50),
        ("undersample_majority", 0.5, 60, 40, 60, 40),
        ("undersample_majority", 1.0, 50, 50, 50, 50),
        ("oversample_minority", 1.0, 100, 0, 100, 0),
    ],
)
def test_balance_keeps_rows(method, balance, n_majority, n_minority, expected_majority, expected_minority):
    input_df = pd.DataFrame(
        {"Index": np.arange(n_majority + n_minority), "Label": np.arange(n_majority + n_minority) >= n_majority}
    )
    preprocessing = {"oversample_minority": None, "undersample_majority": None, method: balance}

    test_df = balance_data(input_df, [{"proc_column": "Label"}], preprocessing, LocalBackend(), 42)

    assert (~test_df["Label"]).sum() == expected_majority
    assert test_df["Label"].sum() == expected_minority
    # balancing to a higher ratio never removes a row of either class
    assert set(test_df["Index"]) == set(input_df["Index"])

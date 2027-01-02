import pandas as pd
import pytest

from ludwig.backend import LOCAL_BACKEND
from ludwig.data.preprocessing import is_input_feature, precompute_fill_value
from ludwig.features.binary_feature import BinaryFeatureMixin
from tests.integration_tests.utils import text_feature


def test_is_input_feature():
    # Adds encoder when output_feature=False
    assert is_input_feature(text_feature(output_feature=False)) is True
    # Adds decoder when output_feature=True
    assert is_input_feature(text_feature(output_feature=True)) is False


@pytest.mark.parametrize("fallback_true_label", [None, "bot", "human"])
@pytest.mark.parametrize("missing_value_strategy", ["fill_with_true", "fill_with_false"])
def test_fill_value_of_binary_feature_with_unconventional_labels(missing_value_strategy, fallback_true_label):
    """The filled value must be the one that the binary feature reads as True, or as False."""
    column = pd.Series(["human", "bot", None, "bot"], name="account", dtype=object)
    feature = {"name": "account", "column": "account", "type": "binary"}
    preprocessing = {"missing_value_strategy": missing_value_strategy, "fallback_true_label": fallback_true_label}

    fill_value = precompute_fill_value(
        {"account": column}, feature, missing_value_strategy, preprocessing, LOCAL_BACKEND
    )

    metadata = BinaryFeatureMixin.get_feature_meta({}, column.fillna(fill_value), preprocessing, LOCAL_BACKEND, True)
    assert metadata["str2bool"][fill_value] is (missing_value_strategy == "fill_with_true")

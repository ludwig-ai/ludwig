"""Vectors and time series that are lists, as in JSON requests, instead of the strings of CSV files."""

import numpy as np
import pandas as pd
import pytest

from ludwig.api import LudwigModel
from tests.integration_tests.utils import LocalTestBackend


@pytest.mark.parametrize("feature_type", ["vector", "timeseries"])
def test_lists_are_read_like_strings(feature_type, tmp_path):
    lists = [[float(i), i / 2, -1.0] for i in range(30)]
    strings = [" ".join(map(str, values)) for values in lists]
    config = {
        "input_features": [{"name": "x", "type": feature_type}],
        "output_features": [{"name": "y", "type": "number"}],
        "trainer": {"train_steps": 1, "batch_size": 8},
    }
    model = LudwigModel(config, backend=LocalTestBackend())
    model.train(
        dataset=pd.DataFrame({"x": strings, "y": np.arange(30.0)}),
        skip_save_processed_input=True,
        output_directory=str(tmp_path),
    )

    expected, _ = model.predict(dataset=pd.DataFrame({"x": strings}))
    predictions, _ = model.predict(dataset=pd.DataFrame({"x": lists}))

    pd.testing.assert_frame_equal(predictions, expected)

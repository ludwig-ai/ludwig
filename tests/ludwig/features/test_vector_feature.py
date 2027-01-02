import numpy as np
import pandas as pd
import pytest

from ludwig.api import LudwigModel
from tests.integration_tests.utils import LocalTestBackend


@pytest.fixture(params=[False, True], ids=["strings", "lists"])
def read(request):
    return lambda vector: [float(v) for v in vector.split()] if request.param else vector


@pytest.fixture
def model(read, tmp_path):
    vectors = [None if i % 5 == 0 else read("") if i % 5 == 1 else read(f"{i} {i / 2} -1") for i in range(30)]
    config = {
        "input_features": [{"name": "x", "type": "vector"}],
        "output_features": [{"name": "y", "type": "number"}],
        "trainer": {"train_steps": 1, "batch_size": 8},
    }
    model = LudwigModel(config, backend=LocalTestBackend())
    model.train(
        dataset=pd.DataFrame({"x": vectors, "y": np.arange(30.0)}),
        skip_save_processed_input=True,
        output_directory=str(tmp_path),
    )
    return model


def test_missing_vectors_are_read_as_zeros(model, read):
    expected, _ = model.predict(dataset=pd.DataFrame({"x": [read(v) for v in ("0 0 0", "0 0 0", "1 2 3")]}))
    predictions, _ = model.predict(dataset=pd.DataFrame({"x": [None, read(""), read("1 2 3")]}))

    pd.testing.assert_frame_equal(predictions, expected)


def test_missing_vectors_get_the_size_of_the_training_data(model, read):
    expected, _ = model.predict(dataset=pd.DataFrame({"x": [read("0 0 0")]}))
    predictions, _ = model.predict(dataset=pd.DataFrame({"x": [None]}))

    pd.testing.assert_frame_equal(predictions, expected)


@pytest.mark.parametrize(
    "preprocessing, expected",
    [
        ({}, [[1, 2], [3, 4], [5, 6]]),
        ({"missing_value_strategy": "fill_with_const"}, [[1, 2], [0, 0], [0, 0], [3, 4], [5, 6]]),
    ],
    ids=["drop_row", "fill_with_const"],
)
def test_missing_targets_follow_the_strategy(preprocessing, expected, read, tmp_path):
    config = {
        "input_features": [{"name": "x", "type": "number"}],
        "output_features": [{"name": "y", "type": "vector", "preprocessing": preprocessing}],
    }
    data = pd.DataFrame({"x": range(5), "y": [read("1 2"), None, read(""), read("3 4"), read("5 6")]})
    model = LudwigModel(config, backend=LocalTestBackend())
    training_set = model.preprocess(
        training_set=data, skip_save_processed_input=True, output_directory=str(tmp_path)
    ).training_set

    targets = next(v for k, v in training_set.dataset.items() if k.startswith("y_"))
    np.testing.assert_array_equal(targets, expected)

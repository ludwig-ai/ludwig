import numpy as np
import pandas as pd
import pytest
import torch

from ludwig.backend import LOCAL_BACKEND
from ludwig.data.postprocessing import convert_dict_to_df, postprocess
from ludwig.models.predictor import save_prediction_outputs


class LabelFeature:
    """Adds a column with the probabilities of each class, like the output features of categories."""

    def __init__(self, classes: list[str]):
        self.classes = classes

    def postprocess_predictions(self, predictions: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        probabilities = np.stack(predictions["label_probabilities"])
        return predictions.assign(
            **{f"label_probabilities_{c}": probabilities[:, i] for i, c in enumerate(self.classes)}
        )


@pytest.mark.parametrize("classes", [["no", "yes"], ["+", "-"], ["a b", "a-b"], ["<UNK>", "UNK"], ["<a>", "[a]"]])
def test_files_of_classes_with_special_characters(tmp_path, classes: list[str]):
    probabilities = np.array([[0.1, 0.9], [0.7, 0.3], [0.6, 0.4]])
    predictions = pd.DataFrame({"label_probabilities": list(probabilities)})
    features = {"label": LabelFeature(classes)}

    predictions = postprocess(predictions, features, {"label": {}}, str(tmp_path))
    save_prediction_outputs(predictions, features, str(tmp_path), LOCAL_BACKEND)

    expected = [probabilities.tolist(), *probabilities.T.tolist()]
    arrays = {path.stem: np.load(path).tolist() for path in tmp_path.glob("*.npy")}
    assert arrays["label_probabilities"] == expected[0]
    assert sorted(map(str, arrays.values())) == sorted(map(str, expected))
    tables = {path.stem: np.loadtxt(path, delimiter=",").tolist() for path in tmp_path.glob("*.csv")}
    assert tables["label_probabilities"] == expected[0]
    assert sorted(map(str, tables.values())) == sorted(map(str, expected))


def test_distinct_columns_across_prediction_saves(tmp_path):
    raw = pd.DataFrame({"label_probabilities_<a>": [0.25, 0.75]})

    class AddColumn:
        def postprocess_predictions(self, predictions, metadata):
            return predictions.assign(**{"label_probabilities_[a]": [0.9, 0.1]})

    postprocess(raw, {"label": AddColumn()}, {"label": {}}, str(tmp_path))
    arrays = sorted(np.load(path).tolist() for path in tmp_path.glob("*.npy"))
    assert arrays == [[0.25, 0.75], [0.9, 0.1]]


def test_convert_dict_to_df():
    d = {
        "binary_C82EB": {
            "predictions": torch.tensor([True, True, True, False]),
            "probabilities": torch.tensor([[0.4777, 0.5223], [0.4482, 0.5518], [0.4380, 0.5620], [0.5059, 0.4941]]),
        },
        "category_1491D": {
            "predictions": ["NkNUG", "NkNUG", "NkNUG", "NkNUG"],
            "probabilities": torch.tensor(
                [
                    [0.1058, 0.4366, 0.1939, 0.2637],
                    [0.0816, 0.4807, 0.1978, 0.2399],
                    [0.0907, 0.4957, 0.1829, 0.2308],
                    [0.0728, 0.5015, 0.1900, 0.2357],
                ]
            ),
        },
        "num_7B25F": {"predictions": torch.tensor([2.0436, 2.1158, 2.1222, 2.1964])},
    }

    df = convert_dict_to_df(d)

    assert df.shape == (4, 5)
    # Check that all elements in nested lists are stored in each row
    assert all(len(row) == 2 for row in df["binary_C82EB_probabilities"])
    assert all(len(row) == 4 for row in df["category_1491D_probabilities"])

from random import choice
from string import ascii_lowercase, ascii_uppercase, digits

import pandas as pd
import pytest
import torch

from ludwig.backend import LOCAL_BACKEND
from ludwig.constants import ENCODER, ENCODER_OUTPUT
from ludwig.features.bag_feature import BagFeatureMixin, BagInputFeature
from ludwig.schema.features.bag_feature import BagInputFeatureConfig
from ludwig.schema.utils import load_config_with_kwargs
from ludwig.utils.torch_utils import get_torch_device

BATCH_SIZE = 2
SEQ_SIZE = 20
BAG_W_SIZE = 256
EMBEDDING_SIZE = 5

CHARS = ascii_uppercase + ascii_lowercase + digits
VOCAB = ["".join(choice(CHARS) for _ in range(2)) for _ in range(256)]
DEVICE = get_torch_device()


@pytest.fixture(scope="module")
def bag_config():
    return {
        "name": "bag_feature",
        "type": "bag",
        "encoder": {
            "max_len": 5,
            "vocab_size": 10,
            "embedding_size": EMBEDDING_SIZE,
            "vocab": VOCAB,
        },
    }


@pytest.mark.parametrize("encoder", ["embed"])
def test_bag_input_feature(bag_config: dict, encoder: str) -> None:
    bag_config[ENCODER].update({"type": encoder})
    bag_config, _ = load_config_with_kwargs(BagInputFeatureConfig, bag_config)
    bag_input_feature = BagInputFeature(bag_config).to(DEVICE)
    bag_tensor = torch.randn([BATCH_SIZE, SEQ_SIZE, BAG_W_SIZE], dtype=torch.float32).to(DEVICE)
    encoder_output = bag_input_feature(bag_tensor)
    assert encoder_output[ENCODER_OUTPUT].shape[1:][1:] == bag_input_feature.output_shape


@pytest.mark.parametrize(
    "lowercase,expected",
    [
        (True, [{"red": 1, "blue": 1}, {"red": 2}]),
        (False, [{"Red": 1, "Blue": 1}, {"red": 1, "Red": 1}]),
    ],
)
def test_bag_feature_data_lowercase(lowercase: bool, expected: list[dict[str, int]]) -> None:
    column = pd.Series(["Red Blue", "red Red"], name="colors")
    preprocessing = {"tokenizer": "space", "lowercase": lowercase, "most_common": 10}

    metadata = BagFeatureMixin.get_feature_meta({}, column, preprocessing, LOCAL_BACKEND, True)
    data = BagFeatureMixin.feature_data(column, metadata, preprocessing, LOCAL_BACKEND)

    assert [{metadata["idx2str"][i]: row[i] for i in row.nonzero()[0]} for row in data] == expected

from copy import deepcopy

import pandas as pd
import pytest
import torch

from ludwig.backend import LOCAL_BACKEND
from ludwig.constants import ENCODER, ENCODER_OUTPUT
from ludwig.features.set_feature import SetFeatureMixin, SetInputFeature
from ludwig.schema.features.set_feature import SetInputFeatureConfig
from ludwig.schema.utils import load_config_with_kwargs
from ludwig.utils.misc_utils import merge_dict
from ludwig.utils.torch_utils import get_torch_device

BATCH_SIZE = 2
DEVICE = get_torch_device()


@pytest.fixture(scope="module")
def set_config():
    return {
        "name": "set_column_name",
        "type": "set",
        "tied": None,
        "encoder": {
            "type": "embed",
            "vocab": ["a", "b", "c"],
            "representation": "dense",
            "embedding_size": 50,
            "embeddings_trainable": True,
            "pretrained_embeddings": None,
            "embeddings_on_cpu": False,
            "fc_layers": None,
            "num_fc_layers": 0,
            "use_bias": True,
            "weights_initializer": "uniform",
            "bias_initializer": "zeros",
            "norm": None,
            "norm_params": None,
            "activation": "relu",
            "dropout": 0.0,
            "reduce_output": "sum",
        },
    }


def test_set_input_feature(set_config: dict) -> None:
    # setup image input feature definition
    set_def = deepcopy(set_config)

    # pickup any other missing parameters
    defaults = SetInputFeatureConfig(name="foo").to_dict()
    set_def = merge_dict(defaults, set_def)

    # ensure no exceptions raised during build
    set_config, _ = load_config_with_kwargs(SetInputFeatureConfig, set_def)
    input_feature_obj = SetInputFeature(set_config).to(DEVICE)

    # check one forward pass through input feature
    input_tensor = torch.randint(0, 2, size=(BATCH_SIZE, len(set_def[ENCODER]["vocab"])), dtype=torch.int64).to(DEVICE)

    encoder_output = input_feature_obj(input_tensor)
    assert encoder_output[ENCODER_OUTPUT].shape == (BATCH_SIZE, *input_feature_obj.output_shape)


@pytest.mark.parametrize(
    "lowercase,expected",
    [
        (True, [{"red", "blue"}, {"red"}]),
        (False, [{"Red", "Blue"}, {"red", "Red"}]),
    ],
)
def test_set_feature_data_lowercase(lowercase: bool, expected: list[set[str]]) -> None:
    column = pd.Series(["Red Blue", "red Red"], name="colors")
    preprocessing = {"tokenizer": "space", "lowercase": lowercase, "most_common": 10}

    metadata = SetFeatureMixin.get_feature_meta({}, column, preprocessing, LOCAL_BACKEND, True)
    data = SetFeatureMixin.feature_data(column, metadata, preprocessing, LOCAL_BACKEND)

    assert [{metadata["idx2str"][i] for i in row.nonzero()[0]} for row in data] == expected

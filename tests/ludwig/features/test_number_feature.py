from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch

from ludwig.backend import LOCAL_BACKEND
from ludwig.constants import ENCODER_OUTPUT
from ludwig.features.number_feature import (
    _OutlierReplacer,
    Log1pTransformer,
    MinMaxTransformer,
    NumberInputFeature,
    numeric_transformation_registry,
)
from ludwig.schema.features.number_feature import ECDNumberInputFeatureConfig
from ludwig.schema.utils import load_config_with_kwargs
from ludwig.utils.misc_utils import merge_dict
from ludwig.utils.torch_utils import get_torch_device

BATCH_SIZE = 2
DEVICE = get_torch_device()


@pytest.fixture(scope="module")
def number_config():
    return {"name": "number_column_name", "type": "number"}


def test_number_input_feature(
    number_config: dict,
) -> None:
    # setup image input feature definition
    number_def = deepcopy(number_config)

    # pickup any other missing parameters
    defaults = ECDNumberInputFeatureConfig(name="foo").to_dict()
    set_def = merge_dict(defaults, number_def)

    # ensure no exceptions raised during build
    number_config, _ = load_config_with_kwargs(ECDNumberInputFeatureConfig, set_def)
    input_feature_obj = NumberInputFeature(number_config).to(DEVICE)

    # check one forward pass through input feature
    input_tensor = input_feature_obj.create_sample_input(batch_size=BATCH_SIZE)
    assert input_tensor.shape == torch.Size([BATCH_SIZE])
    assert input_tensor.dtype == torch.float32

    encoder_output = input_feature_obj(input_tensor)
    assert encoder_output[ENCODER_OUTPUT].shape == (BATCH_SIZE, *input_feature_obj.output_shape)


def test_outlier_replacer():
    replacer = _OutlierReplacer(
        {"mean": 50, "std": 30, "preprocessing": {"outlier_threshold": 2.0, "computed_outlier_fill_value": 42}}
    )

    t = torch.from_numpy(np.array([10, 20, 1000, -500, 80], dtype=np.float32))
    t_out_expected = torch.from_numpy(np.array([10, 20, 42, 42, 80], dtype=np.float32))

    t_out = replacer(t)
    assert torch.equal(t_out, t_out_expected)


def test_minmax_transformer_constant_column():
    """A constant column has a range of 0, which must not turn every value into NaN."""
    values = np.full(4, 3.0, dtype=np.float32)
    transformer = MinMaxTransformer(min=3.0, max=3.0, name="constant_column")

    np.testing.assert_array_equal(transformer.transform(values), np.zeros(4, dtype=np.float32))
    assert torch.equal(transformer.transform_inference(torch.from_numpy(values)), torch.zeros(4))

    # The transformed values map back to the constant.
    np.testing.assert_array_equal(transformer.inverse_transform(np.zeros(4, dtype=np.float32)), values)
    assert torch.equal(transformer.inverse_transform_inference(torch.zeros(4)), torch.from_numpy(values))


def test_minmax_transformer():
    values = np.array([2.0, 4.0, 6.0], dtype=np.float32)
    transformer = MinMaxTransformer(min=2.0, max=6.0)

    transformed = transformer.transform(values)
    np.testing.assert_array_equal(transformed, np.array([0.0, 0.5, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(transformer.inverse_transform(transformed), values)


def test_log1p_transformer_accepts_zeros():
    """log1p is defined for values above -1, so counts of 0 and the default fill value of 0 must work."""
    values = np.array([0.0, 1.0, 9.0, -0.5], dtype=np.float32)
    transformer = Log1pTransformer(name="count")

    transformed = transformer.transform(values)
    np.testing.assert_allclose(transformed, np.log1p(values))
    np.testing.assert_allclose(transformer.inverse_transform(transformed), values, rtol=1e-6)


@pytest.mark.parametrize("value", [-1.0, -3.0])
def test_log1p_transformer_rejects_values_of_minus_one_or_less(value):
    transformer = Log1pTransformer(name="count")

    with pytest.raises(ValueError, match="greater than -1"):
        transformer.transform(np.array([1.0, value], dtype=np.float32))


@pytest.mark.parametrize("normalization", [None, "zscore"])
def test_normalized_output_feature_warns_about_the_scale_of_its_metrics(normalization, caplog):
    from ludwig.features.number_feature import NumberOutputFeature
    from ludwig.schema.features.number_feature import NumberOutputFeatureConfig
    from ludwig.schema.utils import load_config_with_kwargs

    config = {
        "name": "price",
        "type": "number",
        "input_size": 4,
        "decoder": {"type": "regressor"},
        "preprocessing": {"normalization": normalization},
    }
    config, _ = load_config_with_kwargs(NumberOutputFeatureConfig, config)
    with caplog.at_level("WARNING", logger="ludwig.features.number_feature"):
        NumberOutputFeature(config, {})
    assert ("computed on the normalized values" in caplog.text) == (normalization is not None)


@pytest.mark.parametrize("normalization", [None, "zscore", "minmax", "log1p", "iq"])
def test_output_feature_clips_in_the_units_of_the_data(normalization):
    from ludwig.features.number_feature import NumberOutputFeature
    from ludwig.schema.features.number_feature import NumberOutputFeatureConfig

    config = {
        "name": "price",
        "type": "number",
        "input_size": 4,
        "decoder": {"type": "regressor"},
        "preprocessing": {"normalization": normalization},
        "clip": [1100, 1400],
    }
    config, _ = load_config_with_kwargs(NumberOutputFeatureConfig, config)
    feature = NumberOutputFeature(config, {})

    column = np.array([1000, 1200, 1500], dtype=np.float32)
    transformer = numeric_transformation_registry[normalization]
    metadata = {
        "preprocessing": {"normalization": normalization},
        **transformer.fit_transform_params(column, LOCAL_BACKEND),
    }
    logits = torch.from_numpy(transformer(**metadata).transform(column))

    predictions = feature.predictions({"price::logits": logits}, "price")["predictions"]
    predictions = feature.postprocess_predictions(pd.DataFrame({"price_predictions": predictions.numpy()}), metadata)

    np.testing.assert_allclose(predictions["price_predictions"], [1100, 1200, 1400], rtol=1e-5)

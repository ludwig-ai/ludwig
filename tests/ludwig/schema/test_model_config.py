import contextlib
import os
from tempfile import TemporaryDirectory
from typing import Any

import pytest
import yaml

from ludwig.constants import (
    ACTIVE,
    BASE_MODEL,
    CLIP,
    COLUMN,
    COMBINER,
    DECODER,
    DEFAULT_VALIDATION_METRIC,
    DEFAULTS,
    DEPENDENCIES,
    ENCODER,
    HYPEROPT,
    INPUT_FEATURES,
    INPUT_SIZE,
    LOSS,
    MODEL_ECD,
    MODEL_LLM,
    MODEL_TYPE,
    NAME,
    NUM_CLASSES,
    OPTIMIZER,
    OUTPUT_FEATURES,
    PREPROCESSING,
    PROC_COLUMN,
    REDUCE_DEPENDENCIES,
    REDUCE_INPUT,
    TEXT,
    TIED,
    TRAINER,
    TYPE,
)
from ludwig.encoders.sequence_encoders import StackedParallelCNN
from ludwig.error import ConfigValidationError
from ludwig.schema.decoders.base import ClassifierConfig
from ludwig.schema.encoders.text_encoders import BERTConfig
from ludwig.schema.features.augmentation.image import RandomBlurConfig, RandomRotateConfig
from ludwig.schema.features.image_feature import AUGMENTATION_DEFAULT_OPERATIONS
from ludwig.schema.features.number_feature import NumberOutputFeatureConfig
from ludwig.schema.features.text_feature import TextOutputFeatureConfig
from ludwig.schema.llms.quantization import QuantizationConfig
from ludwig.schema.model_config import ModelConfig
from ludwig.schema.utils import convert_submodules, LudwigBaseConfig

config_sections = {INPUT_FEATURES, OUTPUT_FEATURES, PREPROCESSING, TRAINER, COMBINER, DEFAULTS, HYPEROPT}


def test_config_object():
    config = {
        "input_features": [
            {
                "name": "text_feature",
                "type": "text",
                "preprocessing": {
                    "missing_value_strategy": "drop_row",
                },
                "encoder": {
                    "type": "rnn",
                    "bidirectional": True,
                    "representation": "dense",
                    "num_layers": 2,
                },
            },
            {
                "name": "image_feature_1",
                "type": "image",
                "preprocessing": {
                    "height": 32,
                    "width": 32,
                    "num_channels": 4,
                },
                "encoder": {
                    "type": "stacked_cnn",
                    "num_channels": 4,
                    "fc_dropout": 0.1,
                },
            },
        ],
        "output_features": [
            {
                "name": "category_feature",
                "type": "category",
                "top_k": 3,
                "preprocessing": {
                    "missing_value_strategy": "bfill",
                },
                "decoder": {
                    "type": "classifier",
                    "num_classes": 10,
                    "use_bias": False,
                },
            },
        ],
        "combiner": {
            "type": "concat",
            "output_size": 512,
            "weights_initializer": "xavier_uniform",
            "dropout": 0.2,
        },
        "trainer": {
            "epochs": 50,
            "batch_size": "auto",
            "optimizer": {
                "type": "adam",
                "betas": [0.8, 0.999],
                "eps": 5e-09,
            },
        },
    }

    config_object = ModelConfig.from_dict(config)
    assert config_object.input_features.text_feature.encoder.type == "rnn"
    assert config_object.input_features.text_feature.encoder.num_layers == 2
    assert config_object.input_features.text_feature.preprocessing.missing_value_strategy == "drop_row"

    assert config_object.defaults.text.encoder.type != "rnn"
    assert config_object.defaults.text.preprocessing.missing_value_strategy != "drop_row"

    assert config_object.output_features.category_feature.decoder.num_classes == 10
    assert config_object.output_features.category_feature.top_k == 3

    assert config_object.combiner.output_size == 512
    assert config_object.combiner.weights_initializer == "xavier_uniform"
    assert config_object.combiner.fc_layers is None

    assert config_object.trainer.epochs == 50
    assert config_object.trainer.batch_size == "auto"

    assert config_object.trainer.optimizer.type == "adam"
    assert config_object.trainer.optimizer.betas[0] == 0.8
    assert config_object.trainer.optimizer.betas[1] == 0.999
    assert config_object.trainer.optimizer.eps == 5e-09


def test_config_object_defaults():
    config = {
        "input_features": [
            {"name": "number_feature", "type": "number"},
            {
                "name": "text_feature_1",
                "type": "text",
                "encoder": {
                    "type": "rnn",
                    "activation": "sigmoid",
                },
            },
            {
                "name": "text_feature_2",
                "type": "text",
            },
        ],
        "output_features": [
            {
                "name": "number_output_feature",
                "type": "number",
            },
        ],
        "defaults": {
            "number": {"preprocessing": {"missing_value_strategy": "drop_row"}, "encoder": {"type": "dense"}},
            "text": {
                "preprocessing": {
                    "missing_value_strategy": "drop_row",
                },
                "encoder": {
                    "type": "stacked_parallel_cnn",
                    "activation": "tanh",
                },
            },
        },
    }

    config_object = ModelConfig.from_dict(config)
    assert config_object.input_features.number_feature.preprocessing.missing_value_strategy == "drop_row"
    assert config_object.input_features.number_feature.encoder.type == "dense"

    assert config_object.input_features.text_feature_1.encoder.type == "rnn"
    assert config_object.input_features.text_feature_1.encoder.activation == "sigmoid"
    assert config_object.input_features.text_feature_1.preprocessing.missing_value_strategy == "drop_row"

    assert config_object.input_features.text_feature_2.encoder.type == "stacked_parallel_cnn"
    assert config_object.input_features.text_feature_2.encoder.activation == "tanh"
    assert config_object.input_features.text_feature_2.preprocessing.missing_value_strategy == "drop_row"


def test_config_object_to_config_dict():
    config = {
        "input_features": [
            {"name": "number_feature", "type": "number"},
        ],
        "output_features": [
            {
                "name": "number_output_feature",
                "type": "number",
            },
        ],
    }

    config_object = ModelConfig.from_dict(config)
    config_dict = config_object.to_dict()

    for section in config_sections:
        assert section in config_dict
    assert len(config_dict[DEFAULTS]) == 13
    assert set(config_dict[INPUT_FEATURES][0].keys()) == {
        NAME,
        ACTIVE,
        TYPE,
        COLUMN,
        PROC_COLUMN,
        TIED,
        PREPROCESSING,
        ENCODER,
    }
    assert set(config_dict[OUTPUT_FEATURES][0].keys()) == {
        NAME,
        ACTIVE,
        TYPE,
        COLUMN,
        PROC_COLUMN,
        PREPROCESSING,
        DECODER,
        LOSS,
        REDUCE_INPUT,
        DEPENDENCIES,
        INPUT_SIZE,
        CLIP,
        REDUCE_DEPENDENCIES,
        NUM_CLASSES,
        DEFAULT_VALIDATION_METRIC,
    }


def test_update_config_object():
    config = {
        "input_features": [
            {"name": "text_feature", "type": "text"},
        ],
        "output_features": [
            {
                "name": "number_output_feature",
                "type": "number",
            },
        ],
    }

    config_object = ModelConfig.from_dict(config)

    assert config_object.input_features.text_feature.encoder.type == "parallel_cnn"
    assert config_object.input_features.text_feature.encoder.max_sequence_length is None

    temp_config = {
        "input_features": [
            {"name": "text_feature", "type": "text", "encoder": {"type": "parallel_cnn", "max_sequence_length": 10}},
        ],
        "output_features": [
            {
                "name": "number_output_feature",
                "type": "number",
            },
        ],
    }

    config_object = ModelConfig.from_dict(temp_config)

    assert config_object.input_features.text_feature.encoder.max_sequence_length == 10


@pytest.mark.parametrize("model_type", [MODEL_ECD])
def test_config_object_validation_parameters_defaults(model_type: str):
    config = {
        "input_features": [
            {"name": "category_feature", "type": "category"},
        ],
        "output_features": [
            {
                "name": "number_output_feature",
                "type": "number",
            },
        ],
        "model_type": model_type,
    }

    config_object = ModelConfig.from_dict(config)

    assert config_object.trainer.validation_field == "number_output_feature"
    assert config_object.trainer.validation_metric == NumberOutputFeatureConfig.default_validation_metric


def test_config_object_validation_parameters_multiple_output_features():
    config = {
        "input_features": [
            {"name": "text_feature", "type": "text"},
        ],
        "output_features": [
            {
                "name": "text_output_feature",
                "type": "text",
            },
            {
                "name": "number_output_feature",
                "type": "number",
            },
        ],
    }

    config_object = ModelConfig.from_dict(config)

    assert config_object.trainer.validation_field == "text_output_feature"
    assert config_object.trainer.validation_metric == TextOutputFeatureConfig.default_validation_metric

    # swap features
    tmp = config["output_features"][0]
    config["output_features"][0] = config["output_features"][1]
    config["output_features"][1] = tmp

    config_object = ModelConfig.from_dict(config)

    assert config_object.trainer.validation_field == "number_output_feature"
    assert config_object.trainer.validation_metric == NumberOutputFeatureConfig.default_validation_metric


def test_config_object_validation_parameters_explicitly_set_validation_field():
    config = {
        "input_features": [
            {"name": "text_feature", "type": "text"},
        ],
        "output_features": [
            {
                "name": "text_output_feature",
                "type": "text",
            },
            {
                "name": "number_output_feature",
                "type": "number",
            },
        ],
        "trainer": {
            "validation_field": "combined",
        },
    }

    config_object = ModelConfig.from_dict(config)

    assert config_object.trainer.validation_field == "combined"
    assert config_object.trainer.validation_metric == "loss"


def test_config_object_validation_parameters_explicitly_set_validation_metric():
    config = {
        "input_features": [
            {"name": "text_feature", "type": "text"},
        ],
        "output_features": [
            {
                "name": "text_output_feature",
                "type": "text",
            },
            {
                "name": "number_output_feature",
                "type": "number",
            },
        ],
        "trainer": {
            "validation_metric": NumberOutputFeatureConfig.default_validation_metric,
        },
    }

    config_object = ModelConfig.from_dict(config)

    # We find the output feature that the validation_metric corresponds to.
    assert config_object.trainer.validation_field == "number_output_feature"
    assert config_object.trainer.validation_metric == NumberOutputFeatureConfig.default_validation_metric


def test_config_object_validation_parameters_invalid_metric():
    config = {
        "input_features": [
            {"name": "text_feature", "type": "text"},
        ],
        "output_features": [
            {
                "name": "text_output_feature",
                "type": "text",
            },
        ],
        "trainer": {
            "validation_metric": NumberOutputFeatureConfig.default_validation_metric,
        },
    }

    with pytest.raises(Exception):
        ModelConfig.from_dict(config)


def test_config_object_validation_parameters_metric_conflict():
    config = {
        "input_features": [
            {"name": "text_feature", "type": "text"},
        ],
        "output_features": [
            {
                "name": "number_output_feature1",
                "type": "number",
            },
            {
                "name": "number_output_feature2",
                "type": "number",
            },
        ],
        "trainer": {
            "validation_metric": NumberOutputFeatureConfig.default_validation_metric,
        },
    }

    with pytest.raises(Exception):
        ModelConfig.from_dict(config)


def test_constructors_yaml():
    config = {
        "input_features": [
            {"name": "text_feature", "type": "text", "encoder": {"type": "parallel_cnn", "max_sequence_length": 10}},
        ],
        "output_features": [
            {
                "name": "number_output_feature",
                "type": "number",
            },
        ],
    }

    with TemporaryDirectory() as tmpdir:
        file_path = os.path.join(tmpdir, "test.yaml")
        with open(file_path, "w") as file:
            yaml.dump(config, file)

        config_obj = ModelConfig.from_yaml(file_path)

    for section in config_sections:
        assert hasattr(config_obj, section)


def test_constructors_dict():
    config = {
        "input_features": [
            {"name": "text_feature", "type": "text", "encoder": {"type": "parallel_cnn", "max_sequence_length": 10}},
        ],
        "output_features": [
            {
                "name": "number_output_feature",
                "type": "number",
            },
        ],
    }

    config_obj = ModelConfig.from_dict(config)

    for section in config_sections:
        assert hasattr(config_obj, section)


def test_feature_enabling_disabling():
    config = {
        "input_features": [{"name": "text_feature", "type": "text"}, {"name": "category_feature", "type": "number"}],
        "output_features": [
            {
                "name": "number_output_feature",
                "type": "number",
            },
        ],
    }

    config_obj = ModelConfig.from_dict(config)

    assert config_obj.input_features.text_feature.active
    assert config_obj.input_features.category_feature.active

    config_obj.input_features.text_feature.disable()

    assert not config_obj.input_features.text_feature.active


def test_sequence_combiner():
    config = {
        "input_features": [{"name": "text_feature", "type": "text"}],
        "output_features": [{"name": "number_output_feature", "type": "number"}],
        "combiner": {"type": "sequence", "encoder": {"type": "rnn"}},
    }

    config_obj = ModelConfig.from_dict(config)

    assert config_obj.combiner.type == "sequence"
    assert config_obj.combiner.encoder.type == "rnn"
    assert config_obj.combiner.encoder.cell_type == "rnn"


@pytest.mark.parametrize(
    "session",
    [
        {"sess_id": 0, "encoder": "parallel_cnn", "loss": {"type": "mean_squared_error"}},
        {"sess_id": 1, "encoder": "cnnrnn", "loss": {"type": "mean_absolute_error"}},
        {"sess_id": 2, "encoder": "parallel_cnn", "loss": {"type": "mean_absolute_error"}},
    ],
)
def test_shared_state(session):
    config = {
        "input_features": [
            {"name": "text_feature", "type": "text", "encoder": {"type": session["encoder"]}},
            {"name": "text_feature_2", "type": "text"},
        ],
        "output_features": [
            {"name": "number_output_feature", "type": "number"},
            {"name": "category_feature", "type": "category", "preprocessing": {"missing_value_strategy": "bfill"}},
        ],
        "defaults": {"text": {"encoder": {"type": session["encoder"]}}},
    }

    if session["sess_id"] == 1:
        del config[OUTPUT_FEATURES][1]["preprocessing"]

    if session["sess_id"] == 2:
        del config[INPUT_FEATURES][0]["encoder"]
        del config[DEFAULTS]

    config_obj = ModelConfig.from_dict(config)

    if session["sess_id"] == 0:
        config_obj.input_features.text_feature.encoder.max_sequence_length = 10
        config_obj.input_features.text_feature.tied = "text_feature_2"

        assert config_obj.defaults.text.encoder.max_sequence_length is None  # Test no link w/ defaults config
        assert config_obj.input_features.text_feature.tied == "text_feature_2"  # Test tied set as expected

    if session["sess_id"] == 1:
        config_obj.output_features.number_output_feature.loss.weight = 2.0

        # Test previous edits to config don't carry over
        assert config_obj.output_features.category_feature.preprocessing.missing_value_strategy == "drop_row"
        assert config_obj.defaults.text.encoder.max_sequence_length is None  # Test no link w/ previous encoder config
        assert config_obj.input_features.text_feature.tied is None  # Test no link w/ previous text feature config
        assert config_obj.output_features.number_output_feature.loss.weight == 2.0  # Test loss weight set as expected

    if session["sess_id"] == 2:
        assert config_obj.input_features.text_feature.encoder.type == "parallel_cnn"
        assert config_obj.output_features.number_output_feature.loss.weight == 1.0  # Test no link previous loss config
        assert config_obj.defaults.text.encoder.max_sequence_length is None  # Test no link w/ first encoder config
        assert config_obj.input_features.text_feature.tied is None  # Test no link w/ first tied setting


def test_convert_submodules():
    config = {
        "input_features": [
            {"name": "text_feature", "type": "text"},
        ],
        "output_features": [{"name": "number_output_feature", "type": "number"}],
    }

    config_obj = ModelConfig.from_dict(config)
    trainer = convert_submodules(config_obj.trainer.__dict__)
    input_features = config_obj.input_features.to_list()

    assert not isinstance(trainer[OPTIMIZER], LudwigBaseConfig)
    assert not isinstance(input_features[0][PREPROCESSING], LudwigBaseConfig)


def test_defaults_mixins():
    config = {
        "input_features": [
            {"name": "text_feature", "type": "text"},
        ],
        "output_features": [{"name": "number_output_feature", "type": "number"}],
    }

    config_obj = ModelConfig.from_dict(config)

    assert config_obj.defaults.audio.to_dict().keys() == {ENCODER, PREPROCESSING}
    assert config_obj.defaults.category.to_dict().keys() == {ENCODER, PREPROCESSING, DECODER, LOSS}


def test_initializer_recursion():
    config = {
        "input_features": [
            {
                "name": "category_B9834",
                "type": "category",
                "encoder": {
                    "type": "dense",
                    "embedding_size": 5,
                },
                "column": "category_B9834",
                "proc_column": "category_B9834_mZFLky",
            },
            {
                "name": "number_0F633",
                "type": "number",
                "encoder": {
                    "type": "dense",
                    "norm": "batch",
                    "norm_params": {"momentum": 0.2},
                },
            },
        ],
        "output_features": [
            {
                "name": "binary_52912",
                "type": "binary",
                "column": "binary_52912",
                "proc_column": "binary_52912_mZFLky",
            }
        ],
        "combiner": {"type": "concat", "weights_initializer": {"type": "normal", "stddev": 0}},
    }

    config_obj = ModelConfig.from_dict(config)

    assert isinstance(config_obj.combiner.weights_initializer, dict)


def test_number_feature_zscore_preprocessing_default():
    """Tests that the default value for the number feature preprocessing is 'zscore'."""
    config = {
        "input_features": [
            {
                "name": "number_input_feature1",
                "type": "number",
            },
        ],
        "output_features": [
            {
                "name": "number_output_feature1",
                "type": "number",
            },
        ],
    }

    config_obj = ModelConfig.from_dict(config)

    assert config_obj.input_features.number_input_feature1.preprocessing.normalization == "zscore"


@pytest.mark.parametrize(
    "augmentation,expected",
    [
        (None, []),
        (False, []),
        (True, AUGMENTATION_DEFAULT_OPERATIONS),
        (
            [{"type": "random_blur"}, {"type": "random_rotate", "degree": 30}],
            [RandomBlurConfig(), RandomRotateConfig(degree=30)],
        ),
    ],
)
def test_augmentation_pipeline(augmentation, expected):
    """Tests that augmentation pipeline is correctly deserialized and serialized between config."""
    config = {
        "input_features": [
            {
                "name": "input1",
                "type": "image",
                "augmentation": augmentation,
            },
        ],
        "output_features": [
            {
                "name": "output1",
                "type": "number",
            },
        ],
    }

    if augmentation is None:
        del config["input_features"][0]["augmentation"]

    config_obj = ModelConfig.from_dict(config)
    assert config_obj.input_features[0].augmentation == expected

    # Test serialized dict form is fully rendered
    config_dict = config_obj.to_dict()
    assert len(config_dict["input_features"][0]["augmentation"]) == len(expected)
    for aug in config_dict["input_features"][0]["augmentation"]:
        assert isinstance(aug, dict)

    # Test the serializing and reloading yields the same results
    config_obj2 = ModelConfig.from_dict(config_dict)
    assert config_obj2.input_features[0].augmentation == config_obj.input_features[0].augmentation


@pytest.mark.parametrize(
    "sequence_length, max_sequence_length, max_sequence_length_expected",
    [
        (None, 100, 100),
        (50, 100, 100),
        (100, 50, 100),
    ],
)
def test_preprocessing_max_sequence_length(sequence_length, max_sequence_length, max_sequence_length_expected):
    config = {
        "input_features": [
            {
                "name": "text1",
                "type": "text",
                "preprocessing": {
                    "sequence_length": sequence_length,
                    "max_sequence_length": max_sequence_length,
                },
            },
            {
                "name": "sequence1",
                "type": "sequence",
                "preprocessing": {
                    "sequence_length": sequence_length,
                    "max_sequence_length": max_sequence_length,
                },
            },
        ],
        "output_features": [
            {
                "name": "number1",
                "type": "number",
            },
        ],
    }
    is_corrected = sequence_length is not None and sequence_length > max_sequence_length
    with (
        pytest.warns(UserWarning, match="`max_sequence_length` must be greater than or equal to `sequence_length`")
        if is_corrected
        else contextlib.nullcontext()
    ):
        config_obj = ModelConfig.from_dict(config)
    assert config_obj.input_features[0].preprocessing.max_sequence_length == max_sequence_length_expected
    assert config_obj.input_features[1].preprocessing.max_sequence_length == max_sequence_length_expected


def test_encoder_decoder_values_as_str():
    """Tests that encoder / decoder params provided as strings are properly converted to the correct type."""
    config = {
        "input_features": [
            {"name": "text_input", "type": "text", "encoder": "bert"},
        ],
        "output_features": [{"name": "cat_output", "type": "category", "decoder": "classifier"}],
    }

    config_obj = ModelConfig.from_dict(config)

    assert isinstance(config_obj.input_features[0].encoder, BERTConfig)
    assert isinstance(config_obj.output_features[0].decoder, ClassifierConfig)


@pytest.mark.parametrize(
    "base_model_config,model_name",
    [
        ("bloomz-3b", "bigscience/bloomz-3b"),
        ("vicuna-7b", "lmsys/vicuna-7b-v1.3"),
        ("huggyllama/llama-7b", "huggyllama/llama-7b"),
    ],
)
def test_llm_base_model_config(base_model_config, model_name):
    config = {
        MODEL_TYPE: MODEL_LLM,
        BASE_MODEL: base_model_config,
        INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
        OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text"}],
    }

    config_obj = ModelConfig.from_dict(config)

    assert config_obj.base_model == model_name


@pytest.mark.parametrize(
    "base_model_config",
    [
        None,
        "invalid/model/name",
    ],
)
def test_llm_base_model_config_error(base_model_config):
    config = {
        MODEL_TYPE: MODEL_LLM,
        BASE_MODEL: base_model_config,
        INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
        OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text"}],
    }

    with pytest.raises(ConfigValidationError):
        ModelConfig.from_dict(config)


@pytest.mark.parametrize(
    "bits,expected_qconfig",
    [
        (None, None),
        (4, QuantizationConfig(bits=4)),
        (8, QuantizationConfig(bits=8)),
    ],
)
def test_llm_quantization_config(bits: int | None, expected_qconfig: QuantizationConfig | None):
    config = {
        MODEL_TYPE: MODEL_LLM,
        BASE_MODEL: "bigscience/bloomz-3b",
        "quantization": {"bits": bits},
        INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
        OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text"}],
    }

    if bits is None:
        del config["quantization"]

    config_obj = ModelConfig.from_dict(config)

    assert config_obj.quantization == expected_qconfig


@pytest.mark.parametrize(
    "rope_scaling_config",
    [
        ({"type": "linear"}),
        ({"factor": 2.0}),
        ({"type": "linear", "factor": 1.0}),
    ],
)
def test_llm_rope_scaling_failure_modes(
    rope_scaling_config: dict[str, Any] | None,
):
    config = {
        MODEL_TYPE: MODEL_LLM,
        BASE_MODEL: "HuggingFaceH4/tiny-random-LlamaForCausalLM",
        INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
        OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text"}],
        "model_parameters": {
            "rope_scaling": rope_scaling_config,
        },
    }

    with pytest.raises(ConfigValidationError):
        ModelConfig.from_dict(config)


def test_llm_model_parameters_no_rope_scaling():
    config = {
        MODEL_TYPE: MODEL_LLM,
        BASE_MODEL: "HuggingFaceH4/tiny-random-LlamaForCausalLM",
        INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
        OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text"}],
        "model_parameters": {},
    }

    config_obj = ModelConfig.from_dict(config)
    assert config_obj.model_parameters.rope_scaling is None
    assert config_obj.model_parameters.to_dict() == {}


def test_llm_finetuning_output_feature_config():
    config = {
        MODEL_TYPE: MODEL_LLM,
        BASE_MODEL: "HuggingFaceH4/tiny-random-LlamaForCausalLM",
        INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
        OUTPUT_FEATURES: [{NAME: "category_output", TYPE: "category"}],
        "trainer": {
            "type": "finetune",
        },
    }

    with pytest.raises(ConfigValidationError):
        ModelConfig.from_dict(config)

    config[OUTPUT_FEATURES] = [{NAME: "text_output", TYPE: "text"}]
    ModelConfig.from_dict(config)


def test_config_check_error_is_not_wrapped_by_pydantic():
    """A ConfigValidationError raised by a config check reaches the user with its own message."""
    config = {
        MODEL_TYPE: MODEL_LLM,
        BASE_MODEL: "HuggingFaceH4/tiny-random-LlamaForCausalLM",
        INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
        OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text"}],
        "trainer": {"type": "finetune"},
        "adapter": {"type": "lora", "postprocessor": {"merge_adapter_into_base_model": True}},
        "quantization": {"bits": 4},
    }
    with pytest.raises(ConfigValidationError) as excinfo:
        ModelConfig.from_dict(config)
    assert str(excinfo.value).startswith("This operation will entail merging LoRA layers on a 4-bit quantized model.")


class TestTorchaoQuantization:
    """Schema tests for the torchao quantization backend (PTQ and QAT)."""

    def _llm_base(self) -> dict:
        # Use default (non-finetune) trainer so the adapter-required-with-quantization check
        # doesn't fire — we're testing the quantization schema surface, not the finetune path.
        return {
            MODEL_TYPE: MODEL_LLM,
            BASE_MODEL: "HuggingFaceH4/tiny-random-LlamaForCausalLM",
            INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
            OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text"}],
            "adapter": {"type": "lora", "r": 4},
            "trainer": {"type": "finetune"},
        }

    def test_bnb_backend_backcompat(self):
        cfg = ModelConfig.from_dict({**self._llm_base(), "quantization": {"bits": 4}})
        assert cfg.quantization.backend == "bitsandbytes"
        assert cfg.quantization.bits == 4
        assert cfg.quantization.mode is None
        assert cfg.quantization.qat is False

    def test_torchao_ptq(self):
        cfg = ModelConfig.from_dict(
            {**self._llm_base(), "quantization": {"backend": "torchao", "mode": "int4_weight_only"}}
        )
        assert cfg.quantization.backend == "torchao"
        assert cfg.quantization.mode == "int4_weight_only"
        assert cfg.quantization.qat is False

    def test_torchao_qat(self):
        cfg = ModelConfig.from_dict(
            {
                **self._llm_base(),
                "quantization": {"backend": "torchao", "mode": "int8_weight_only", "qat": True},
            }
        )
        assert cfg.quantization.qat is True
        assert cfg.quantization.mode == "int8_weight_only"

    def test_torchao_requires_mode(self):
        with pytest.raises(ConfigValidationError, match="`quantization.mode` is required"):
            ModelConfig.from_dict({**self._llm_base(), "quantization": {"backend": "torchao"}})

    def test_bnb_rejects_mode(self):
        with pytest.raises(ConfigValidationError, match="only supported for `backend: torchao`"):
            ModelConfig.from_dict(
                {**self._llm_base(), "quantization": {"backend": "bitsandbytes", "mode": "int4_weight_only"}}
            )

    def test_bnb_rejects_qat(self):
        with pytest.raises(ConfigValidationError, match="`quantization.qat: true`"):
            ModelConfig.from_dict({**self._llm_base(), "quantization": {"backend": "bitsandbytes", "qat": True}})

    @pytest.mark.parametrize("mode", ["int4_weight_only", "int8_weight_only", "int8_dynamic", "float8"])
    def test_all_torchao_modes_parse(self, mode):
        cfg = ModelConfig.from_dict({**self._llm_base(), "quantization": {"backend": "torchao", "mode": mode}})
        assert cfg.quantization.mode == mode


class TestTorchaoQuantizationUtil:
    """Unit tests for ludwig.utils.quantization helpers (no torchao install required)."""

    def test_validate_mode_accepts_known(self):
        from ludwig.utils.quantization import _VALID_MODES, _validate_mode

        for mode in _VALID_MODES:
            _validate_mode(mode)  # should not raise

    def test_validate_mode_rejects_unknown(self):
        from ludwig.utils.quantization import _validate_mode

        with pytest.raises(ValueError, match="Unknown quantization mode"):
            _validate_mode("bogus")

    def test_qat_bit_width_int4(self):
        from ludwig.utils.quantization import _qat_bit_width

        assert _qat_bit_width("int4_weight_only") == 4

    def test_qat_bit_width_int8(self):
        from ludwig.utils.quantization import _qat_bit_width

        assert _qat_bit_width("int8_weight_only") == 8
        assert _qat_bit_width("int8_dynamic") == 8

    def test_qat_rejects_float8(self):
        from ludwig.utils.quantization import _qat_bit_width

        with pytest.raises(ValueError, match="QAT is not supported"):
            _qat_bit_width("float8")

    def test_quantize_model_rejects_unknown_mode(self):
        # Don't need torchao installed — _validate_mode fires before the import.
        from ludwig.utils.quantization import quantize_model

        with pytest.raises(ValueError, match="Unknown quantization mode"):
            quantize_model(object(), "bogus")


@pytest.mark.skip(
    reason="TODO(geoffrey, arnav): re-enable this when we have reconciled the config with the backend kwarg in api.py"
)
@pytest.mark.distributed
@pytest.mark.distributed_f
def test_llm_quantization_backend_compatibility():
    config = {
        MODEL_TYPE: MODEL_LLM,
        BASE_MODEL: "HuggingFaceH4/tiny-random-LlamaForCausalLM",
        INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
        OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text"}],
        "quantization": {"bits": 4},
    }

    # Backend not set - defaults to local backend
    ModelConfig.from_dict(config)

    # Backend explicitly set to local backend
    config["backend"] = {"type": "local"}
    ModelConfig.from_dict(config)

    # Backend explicitly set to Ray backend
    config["backend"] = {"type": "ray"}
    with pytest.raises(ConfigValidationError):
        ModelConfig.from_dict(config)

    # Start local ray process
    import ray

    ray.init()

    # Backend not set, but local Ray process is running
    config.pop("backend")
    with pytest.raises(ConfigValidationError):
        ModelConfig.from_dict(config)

    ray.shutdown()


class TestMaxNewTokensOverride:
    def test_max_new_tokens_override_no_changes_to_max_new_tokens(self):
        """Tests that the default value for max_new_tokens is respected when explicitly set in the config."""
        config = {
            MODEL_TYPE: MODEL_LLM,
            BASE_MODEL: "HuggingFaceH4/tiny-random-LlamaForCausalLM",
            INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
            # Default value for generation.max_sequence_length is 32
            OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text"}],
            "generation": {"max_new_tokens": 64},
        }

        config_obj = ModelConfig.from_dict(config)
        assert config_obj.generation.max_new_tokens == 64

    def test_max_new_tokens_override_large_max_sequence_length(self):
        """Tests that the default value for max_new_tokens is overridden when max_sequence_length is set to a large
        value than the default max_new_tokens."""
        config = {
            MODEL_TYPE: MODEL_LLM,
            BASE_MODEL: "HuggingFaceH4/tiny-random-LlamaForCausalLM",
            INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
            # Default value for generation.max_sequence_length is 32
            OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text", "preprocessing": {"max_sequence_length": 100}}],
        }

        config_obj = ModelConfig.from_dict(config)
        assert config_obj.generation.max_new_tokens == 100

    def test_max_new_tokens_override_large_global_max_sequence_length(self):
        """Tests that the default value for max_new_tokens is overridden when global_max_sequence_length is set to
        a larger value than the default max_new_tokens."""
        config = {
            MODEL_TYPE: MODEL_LLM,
            BASE_MODEL: "HuggingFaceH4/tiny-random-LlamaForCausalLM",
            INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
            # Default value for generation.max_sequence_length is 32
            OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text"}],
            PREPROCESSING: {"global_max_sequence_length": 100},
        }

        config_obj = ModelConfig.from_dict(config)
        assert config_obj.generation.max_new_tokens == 100

    def test_max_new_tokens_override_fallback_to_model_window_size(self):
        config = {
            MODEL_TYPE: MODEL_LLM,
            BASE_MODEL: "HuggingFaceH4/tiny-random-LlamaForCausalLM",
            INPUT_FEATURES: [{NAME: "text_input", TYPE: "text"}],
            # Default value for generation.max_sequence_length is 32
            OUTPUT_FEATURES: [{NAME: "text_output", TYPE: "text"}],
        }

        config_obj = ModelConfig.from_dict(config)
        # Base model context length is 2048 tokens by default
        # Since we fallback to setting max_new_tokens to the model context length / 2, we expect it to be 1024 tokens
        assert config_obj.generation.max_new_tokens == 1024


def test_saved_llm_config_loads_back_unchanged():
    """A saved LLM config loads without warnings about its parameters and gives the same config."""
    import warnings

    config = ModelConfig.from_dict(
        {
            MODEL_TYPE: MODEL_LLM,
            BASE_MODEL: "hf-internal-testing/tiny-random-GPTJForCausalLM",
            INPUT_FEATURES: [{NAME: "prompt", TYPE: TEXT}],
            OUTPUT_FEATURES: [{NAME: "response", TYPE: TEXT}],
        }
    ).to_dict()

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        reloaded = ModelConfig.from_dict(config).to_dict()

    assert reloaded == config


def _get_stacked_parallel_cnn_config(encoder: dict, **kwargs) -> dict:
    return {
        "input_features": [{"name": "x", "type": "text", "encoder": {"type": "stacked_parallel_cnn", **encoder}}],
        "output_features": [{"name": "y", "type": "binary"}],
        **kwargs,
    }


def test_layers_of_stacked_parallel_cnn():
    stacked_layers = [[{"filter_size": 2}, {"filter_size": 3}], [{"filter_size": 4, "num_filters": 16}]]
    config = ModelConfig.from_dict(_get_stacked_parallel_cnn_config({"stacked_layers": stacked_layers}))

    encoder_config = config.input_features[0].encoder
    assert encoder_config.stacked_layers == stacked_layers
    encoder = StackedParallelCNN(
        vocab=["a", "b"],
        max_sequence_length=8,
        stacked_layers=encoder_config.stacked_layers,
        num_stacked_layers=encoder_config.num_stacked_layers,
    )
    assert [len(stack.layers) for stack in encoder.parallel_conv1d_stack.stack] == [2, 1]

    # The layers of one stack are not enough.
    with pytest.raises(ConfigValidationError, match="stacked_layers"):
        ModelConfig.from_dict(_get_stacked_parallel_cnn_config({"stacked_layers": stacked_layers[0]}))


def test_saved_stacked_parallel_cnn_without_bias_can_be_loaded():
    """The upgrade of the config of these models adds `stacked_layers`, to keep the bias of the convolutions."""
    config = ModelConfig.from_dict(_get_stacked_parallel_cnn_config({"use_bias": False}, ludwig_version="0.18.13"))
    assert [len(layers) for layers in config.input_features[0].encoder.stacked_layers] == [4, 4, 4]

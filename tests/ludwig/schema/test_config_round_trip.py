"""Checks that the config of each component can be loaded again after it was saved with a model.

A config that cannot be is only noticed after the training, when the model is loaded.
"""

import ast
import json
from pathlib import Path

import pytest

import ludwig.api
import ludwig.schema
from ludwig.error import ConfigValidationError
from ludwig.schema import utils as schema_utils
from ludwig.schema.combiners.utils import combiner_config_registry
from ludwig.schema.decoders.utils import decoder_config_registry
from ludwig.schema.encoders.utils import encoder_config_registry, get_encoder_cls
from ludwig.schema.features.audio_feature import AudioInputFeatureConfig
from ludwig.schema.features.loss.loss import get_loss_schema_registry
from ludwig.schema.features.preprocessing.vector import VectorOutputPreprocessingConfig
from ludwig.schema.llms.peft import adapter_registry
from ludwig.schema.model_types.base import ModelConfig
from ludwig.schema.optimizers import optimizer_registry
from ludwig.schema.split import split_config_registry
from ludwig.schema.trainer import _llm_trainer_schema_registry, trainer_schema_registry
from ludwig.schema.utils import LudwigBaseConfig

CONFIG_CLASSES = {
    *(config_cls for encoders in encoder_config_registry.values() for config_cls in encoders.values()),
    *(config_cls for decoders in decoder_config_registry.values() for config_cls in decoders.values()),
    *combiner_config_registry.values(),
    *get_loss_schema_registry().values(),
    *adapter_registry.values(),
    *(config_cls for _, config_cls in optimizer_registry.values()),
    *split_config_registry.values(),
    *trainer_schema_registry.values(),
    *_llm_trainer_schema_registry.values(),
}
# These have parameters without default.
REQUIRED = {
    "AutoTransformerConfig": {"pretrained_model_name_or_path": "bert-base-uncased"},
    "ComparatorCombinerConfig": {"entity_1": ["a"], "entity_2": ["b"]},
}


@pytest.mark.parametrize("config_cls", sorted(CONFIG_CLASSES, key=lambda cls: cls.__name__), ids=lambda c: c.__name__)
def test_saved_config_can_be_loaded(config_cls):
    config = config_cls.model_validate(REQUIRED.get(config_cls.__name__, {}))

    saved_config = json.loads(json.dumps(config.to_dict()))

    assert config_cls.model_validate(saved_config).to_dict() == config.to_dict()


def test_saved_tf_idf_weights_can_be_loaded():
    weights = {"common": -1.5, "rare": 0.25}
    config = get_encoder_cls("ecd", "text", "tf_idf").model_validate({"str2idf": weights})
    assert config.str2idf == weights


def _get_schema_modules() -> list[Path]:
    return sorted(Path(ludwig.schema.__file__).parent.rglob("*.py"))


def test_annotations_match_the_fields():
    """Annotations are enforced. A field for fractions that is annotated as an integer rejects its documented values."""
    expected_types = {"Float": "float", "Integer": "int", "Boolean": "bool"}
    mismatches = []
    for path in _get_schema_modules():
        for node in ast.walk(ast.parse(path.read_text())):
            if not (isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Call)):
                continue
            factory, annotation = ast.unparse(node.value.func).split(".")[-1], ast.unparse(node.annotation)
            for kind, expected_type in expected_types.items():
                if kind in factory and "Tuple" not in factory and expected_type not in annotation:
                    mismatches.append(f"{path.name}:{node.lineno} {ast.unparse(node.target)}: {annotation}")
    assert not mismatches


@pytest.mark.parametrize(
    "preprocessing, error", [({"window_length_in_s": "long"}, "window_length_in_s"), ({"norm": 5}, "norm")]
)
def test_invalid_preprocessing_is_an_error(preprocessing, error):
    """The error was once ignored, which left a config without the defaults of all other parameters."""
    config = {
        "input_features": [{"name": "a", "type": "audio", "preprocessing": preprocessing}],
        "output_features": [{"name": "b", "type": "binary"}],
    }
    with pytest.raises(ConfigValidationError, match=error):
        ModelConfig.from_dict(config)
    # The features are validated on their own as well. Pydantic wraps the error of a nested config.
    with pytest.raises(ValueError, match=f"Invalid params for `preprocessing`.*{error}"):
        AudioInputFeatureConfig.model_validate(config["input_features"][0])


def test_inherited_fields_keep_their_limits_options_and_descriptions():
    class Parent(LudwigBaseConfig):
        size: int = schema_utils.PositiveInteger(default=1, description="A size.")
        mode: str = schema_utils.StringOptions(["a", "b"], default="a", description="A mode.")
        other: int = schema_utils.PositiveInteger(default=1, description="Another size.")

    class Child(Parent):
        other: int = schema_utils.Integer(default=-1, description="Can be negative.")

    assert Child().to_dict() == {"size": 1, "mode": "a", "other": -1}
    assert Child.size == 1
    for name in ("size", "mode"):
        assert Child.model_fields[name].description == Parent.model_fields[name].description
    for invalid in ({"size": 0}, {"mode": "c"}):
        with pytest.raises(ValueError):
            Child(**invalid)


def test_limits_of_optimizers_that_inherit_from_others():
    config = {
        "input_features": [{"name": "a", "type": "number"}],
        "output_features": [{"name": "b", "type": "binary"}],
        "trainer": {"optimizer": {"type": "adam_8bit", "eps": -1.0}},
    }
    with pytest.raises(ConfigValidationError, match="eps"):
        ModelConfig.from_dict(config)


@pytest.mark.parametrize("fill_value", ["", "0 0 1", "-1.5 +2 0.", " 1e-3 .5 -2E+4 "])
def test_fill_values_of_vectors_can_be_any_numbers(fill_value):
    assert VectorOutputPreprocessingConfig(fill_value=fill_value).fill_value == fill_value
    with pytest.raises(ValueError):
        VectorOutputPreprocessingConfig(fill_value=fill_value + " one")


def test_configs_with_the_default_metric_of_an_earlier_version_can_be_loaded():
    text = {"name": "t", "type": "text", "default_validation_metric": "perplexity"}
    config = {"input_features": [{"name": "a", "type": "number"}], "output_features": [text], "ludwig_version": "0.8"}
    assert ModelConfig.from_dict(config).output_features[0].default_validation_metric == "loss"

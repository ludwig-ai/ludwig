"""Helpers for encoders with pretrained Hugging Face models.

The weights of a trained encoder are part of the saved Ludwig model, so loading it does not need the original pretrained
model. It needs the architecture though, which is why the config of the encoder contains it.
"""

import inspect
import json
import logging

logger = logging.getLogger(__name__)

# The default configs of Hugging Face are those of the default models of Ludwig, except for these parameters. With them,
# loading a model that was trained from a default model does not need the Hugging Face Hub.
_DEFAULT_MODEL_PARAMETERS = {
    "dinov2": {"image_size": 518},
    "whisper": {
        "d_model": 512,
        "encoder_layers": 6,
        "encoder_attention_heads": 8,
        "encoder_ffn_dim": 2048,
        "decoder_layers": 6,
        "decoder_attention_heads": 8,
        "decoder_ffn_dim": 2048,
    },
}


def is_in_checkpoint(saved_weights_in_checkpoint: bool, model_name: str, architecture: dict | None) -> bool:
    """Returns whether the weights are loaded later.

    A config that is copied from a trained model says so as well, but not if another pretrained model was chosen since.

    Args:
        saved_weights_in_checkpoint: The value in the config of the encoder.
        model_name: Name or path of the pretrained model.
        architecture: The saved architecture, or None if there is none.

    Example:
        >>> is_in_checkpoint(True, "roberta-large", {"model_name": "roberta-base", "config": {}})
        False
    """
    return saved_weights_in_checkpoint and (not architecture or architecture["model_name"] == model_name)


def get_architecture(model_name: str, model) -> dict:
    """Returns what is needed to build the model again without its weights.

    Args:
        model_name: Name or path of the pretrained model.
        model: The Hugging Face model.

    Example:
        >>> get_architecture("roberta-large", model)["config"]["hidden_size"]
        1024
    """
    # The same values as in a saved Ludwig model: JSON does not have integer keys, which `id2label` has, for example.
    return {"model_name": model_name, "config": json.loads(model.config.to_json_string(use_diff=True))}


def load_config_or_default(config_cls, model_name: str, default_config):
    """Returns the config of a pretrained model of the Hugging Face Hub, or the default config if it is not available.

    Only models that were saved before Ludwig 0.18.3 need this, because they do not have the architecture.

    Args:
        config_cls: The class of the config.
        model_name: Name or path of the pretrained model.
        default_config: The config to use if the one of the model cannot be loaded.

    Example:
        >>> load_config_or_default(RobertaConfig, "roberta-large", RobertaConfig()).hidden_size
        1024
    """
    try:
        return config_cls.from_pretrained(model_name)
    except OSError as error:
        logger.warning(
            f"Could not load the config of `{model_name}`, so the model is assumed to have the architecture of the "
            f"default model of the encoder. Its predictions are wrong if it does not. Error: {error}"
        )
        return default_config


def get_config(config_cls, encoder_cls: type, model_name: str, use_pretrained: bool, architecture: dict | None):
    """Returns the config of a model whose weights are loaded later, or that starts with random weights.

    Args:
        config_cls: The class of the config.
        encoder_cls: The class of the encoder. The default of its parameter `pretrained_model_name_or_path` is the
            default model.
        model_name: Name or path of the pretrained model.
        use_pretrained: Whether the encoder was created with pretrained weights.
        architecture: The saved architecture, or None if there is none.

    Example:
        >>> get_config(HubertConfig, HuBERTEncoder, "facebook/hubert-base-ls960", False, None).hidden_size
        768
    """
    if architecture and architecture["model_name"] == model_name:
        return config_cls.from_dict(architecture["config"])
    if not use_pretrained:
        return config_cls()
    default_config = config_cls(**_DEFAULT_MODEL_PARAMETERS.get(config_cls.model_type, {}))
    if model_name == inspect.signature(encoder_cls.__init__).parameters["pretrained_model_name_or_path"].default:
        return default_config
    return load_config_or_default(config_cls, model_name, default_config)

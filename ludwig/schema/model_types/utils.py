import copy
import logging
import sys
import warnings
from collections.abc import Collection, Mapping
from typing import Any, TYPE_CHECKING

from transformers import AutoConfig

from ludwig.api_annotations import DeveloperAPI
from ludwig.constants import (
    ANOMALY,
    CATEGORY,
    COMBINED,
    DECODER,
    DEFAULTS,
    ENCODER,
    GRID_SEARCH,
    INPUT_FEATURES,
    LOSS,
    MODEL_ECD,
    MODEL_LLM,
    OUTPUT_FEATURES,
    PARAMETERS,
    PREPROCESSING,
    SEQUENCE,
    SPACE,
    TEXT,
    TYPE,
)
from ludwig.error import ConfigValidationError
from ludwig.features.feature_utils import compute_feature_hash
from ludwig.schema.features.utils import output_config_registry
from ludwig.schema.hyperopt.scheduler import BaseHyperbandSchedulerConfig
from ludwig.schema.llms.generation import LLMGenerationConfig
from ludwig.schema.trainer import ECDTrainerConfig
from ludwig.types import HyperoptConfigDict, ModelConfigDict
from ludwig.utils.data_utils import get_sanitized_feature_name
from ludwig.utils.llm_utils import get_context_len

if TYPE_CHECKING:
    from ludwig.schema.model_types.base import ModelConfig


logger = logging.getLogger(__name__)


@DeveloperAPI
def get_default_combiner_type(num_input_features: int, output_feature_types: Collection[str] = ()) -> str:
    """Returns the type of the combiner of ECD models whose config does not have one.

    Args:
        num_input_features: The number of input features.
        output_feature_types: The types of the output features.

    Returns:
        ``ft_transformer`` for three or more features, for its better accuracy, otherwise ``concat``. Anomaly detection
        always uses ``concat``: it learns to map normal examples to one point, and a transformer can do so for any input.

    Example:
        >>> get_default_combiner_type(3)
        'ft_transformer'
        >>> get_default_combiner_type(3, ["anomaly"])
        'concat'
    """
    if num_input_features < 3 or set(output_feature_types) == {ANOMALY}:
        return "concat"
    return "ft_transformer"


@DeveloperAPI
def merge_with_defaults(config_dict: ModelConfigDict) -> ModelConfigDict:
    # Recursive merge of the features, except that if we find a dictionary containing
    # an explicit "type" key, we ignore defaults if they don't match.
    defaults = config_dict.get(DEFAULTS)
    if not defaults:
        return config_dict

    config_dict = copy.deepcopy(config_dict)
    _merge_features_(config_dict.get(INPUT_FEATURES, []), defaults, {DECODER, LOSS})
    _merge_features_(config_dict.get(OUTPUT_FEATURES, []), defaults, {ENCODER, PREPROCESSING})
    return config_dict


def _merge_features_(features: list[dict[str, Any]], defaults: dict[str, Any], exclude_keys: set[str]):
    for feature in features:
        ftype = feature.get(TYPE)
        if not ftype:
            continue

        default_feature = defaults.get(ftype, {})
        merged_feature = _merge_dict_with_types(default_feature, feature, exclude_keys)

        # In-place replacement of the old feature with the new
        feature.clear()
        feature.update(merged_feature)


def _merge_dict_with_types(dct: dict[str, Any], merge_dct: dict[str, Any], exclude_keys: set[str]) -> dict[str, Any]:
    dct = copy.deepcopy(dct)
    dct = {k: v for k, v in dct.items() if k not in exclude_keys}

    for k, v in merge_dct.items():
        # TODO(travis): below type comparison is not perfect, as it doesn't consider the case where the default type
        # is omitted while the encoder type is explicitly set to the default type, in which case they
        # should resolve to equal, but will be considered different.
        if (
            k in dct
            and isinstance(dct[k], dict)
            and isinstance(v, Mapping)
            and dct[k].get(TYPE) == v.get(TYPE, dct[k].get(TYPE))
        ):
            dct[k] = _merge_dict_with_types(dct[k], v, exclude_keys)
        else:
            dct[k] = v
    return dct


@DeveloperAPI
def merge_fixed_preprocessing_params(config: "ModelConfig"):
    """Update preprocessing parameters if encoders require fixed preprocessing parameters."""
    for feature in config.input_features:
        feature.encoder.set_fixed_preprocessing_params(config.model_type, feature.preprocessing)


def set_validation_parameters(config: "ModelConfig"):
    """Sets validation-related parameters used for early stopping, determining the best hyperopt trial, etc."""
    if not config.output_features:
        return

    # First set the validation field so we know what feature we're validating on
    if not config.trainer.validation_field:
        if config.trainer.validation_metric is None or config.trainer.validation_metric == LOSS:
            # Loss is valid for all features.
            config.trainer.validation_field = config.output_features[0].name
        else:
            # Determine the proper validation field for the user, like if the user specifies "accuracy" but forgets to
            # change the validation field from "combined" to the name of the feature that produces accuracy metrics.
            from ludwig.utils.metric_utils import describe_available_metrics, get_feature_to_metric_names_map

            feature_to_metric_names_map = get_feature_to_metric_names_map(config.output_features.to_list())
            validation_field = None
            for feature_name, metric_names in feature_to_metric_names_map.items():
                if config.trainer.validation_metric in metric_names:
                    if validation_field is None:
                        validation_field = feature_name
                    else:
                        raise ConfigValidationError(
                            f"The validation_metric: '{config.trainer.validation_metric}' corresponds to multiple "
                            f"possible validation_fields, '{validation_field}' and '{feature_name}'. Please explicitly "
                            "specify the validation_field that should be used with the validation_metric "
                            f"'{config.trainer.validation_metric}'."
                        )
            if validation_field is None:
                validation_metric = config.trainer.validation_metric
                feature_types = dict.fromkeys(output_feature.type for output_feature in config.output_features)
                raise ConfigValidationError(
                    f"No output feature has the validation metric `{validation_metric}`. "
                    + " ".join(
                        describe_available_metrics(feature_type, validation_metric) for feature_type in feature_types
                    )
                )

            config.trainer.validation_field = validation_field

    # If the field is combined, then make sure the metric is loss and then return
    if config.trainer.validation_field == COMBINED:
        # Only loss is supported for combined
        if not config.trainer.validation_metric:
            config.trainer.validation_metric = LOSS
        elif config.trainer.validation_metric != LOSS:
            raise ConfigValidationError(
                f"Must set validation_metric=loss when validation_field=combined, "
                f"found validation_metric={config.trainer.validation_metric}"
            )
        return

    # Field is not combined, so use the default validation metric for the single feature
    validation_features = [f for f in config.output_features if f.name == config.trainer.validation_field]
    if len(validation_features) > 1:
        raise ConfigValidationError(
            f"Found more than one feature matching validation field: {config.trainer.validation_field}"
        )
    if len(validation_features) == 0:
        raise ConfigValidationError(
            f"No output feature found matching validation field: {config.trainer.validation_field}"
        )

    validation_feature = validation_features[0]
    if not config.trainer.validation_metric:
        # The user has not explicitly set any validation fields.
        # Default to using the first output feature's default validation metric.
        out_type = validation_feature.type
        config.trainer.validation_metric = output_config_registry(config.model_type)[out_type].default_validation_metric


def set_derived_feature_columns_(config_obj: "ModelConfig"):
    """Assigns column and proc_column values to features that do not have them set.

    Proc_column is set to a hash of the feature's preprocessing configuration.
    """
    for feature in config_obj.input_features:
        if feature.column is None:
            feature.column = feature.name
        if feature.proc_column is None:
            feature.proc_column = compute_feature_hash(feature.to_dict())

    for feature in config_obj.output_features:
        if feature.column is None:
            feature.column = feature.name
        if feature.proc_column is None:
            feature.proc_column = compute_feature_hash(feature.to_dict())


def sanitize_and_filter_combiner_entities_(config: "ModelConfig"):
    if config.model_type != MODEL_ECD or config.combiner.type != "comparator":
        return

    input_feature_names = {input_feature.name for input_feature in config.input_features}

    # Sanitize feature names.
    config.combiner.entity_1 = [get_sanitized_feature_name(fname) for fname in config.combiner.entity_1]
    config.combiner.entity_2 = [get_sanitized_feature_name(fname) for fname in config.combiner.entity_2]

    entity_1_excluded = {fname for fname in config.combiner.entity_1 if fname not in input_feature_names}
    if entity_1_excluded:
        logger.warning(
            f"Excluding `entity_1` features {entity_1_excluded} from the comparator combiner because they are not "
            f"present in the `input_features`."
        )

    config.combiner.entity_1 = [fname for fname in config.combiner.entity_1 if fname not in entity_1_excluded]

    entity_2_excluded = {fname for fname in config.combiner.entity_2 if fname not in input_feature_names}
    if entity_2_excluded:
        logger.warning(
            f"Excluding `entity_2` features {entity_2_excluded} from the comparator combiner because they are not "
            f"present in the `input_features`."
        )

    config.combiner.entity_2 = [fname for fname in config.combiner.entity_2 if fname not in entity_2_excluded]


def set_hyperopt_defaults_(config: "ModelConfig"):
    """This function was migrated from defaults.py with the intention of setting some hyperopt defaults while the
    hyperopt section of the config object is not fully complete.

    Returns:
        None -> modifies trainer and hyperopt sections
    """
    if not config.hyperopt:
        return

    # Set default num_samples based on search space if not set by user
    if config.hyperopt.executor.num_samples is None:
        _contains_grid_search_params = contains_grid_search_parameters(config.hyperopt.to_dict())
        if _contains_grid_search_params:
            logger.info(
                "Setting hyperopt num_samples to 1 to prevent duplicate trials from being run. Duplicate trials are"
                " created when there are hyperopt parameters that use the `grid_search` search space.",
            )
            config.hyperopt.executor.num_samples = 1
        else:
            logger.info("Setting hyperopt num_samples to 10.")
            config.hyperopt.executor.num_samples = 10

    scheduler = config.hyperopt.executor.scheduler
    if scheduler.type == "fifo":
        # FIFO scheduler has no constraints
        return

    # Disable early stopping when using a scheduler. We achieve this by setting the parameter
    # to -1, which ensures the condition to apply early stopping is never met.
    early_stop = config.trainer.early_stop
    # Only an early stop set in the config is worth a warning, not the default one.
    if "early_stop" in config.trainer.model_fields_set and early_stop is not None and early_stop != -1:
        warnings.warn("Can't utilize `early_stop` while using a hyperopt scheduler. Setting early stop to -1.")
    config.trainer.early_stop = -1

    if isinstance(config.trainer, ECDTrainerConfig) and isinstance(scheduler, BaseHyperbandSchedulerConfig):
        # TODO(travis): explore similar constraints for other model types that may not have epochs
        max_t = scheduler.max_t
        time_attr = scheduler.time_attr
        epochs = config.trainer.epochs
        if max_t is not None:
            if time_attr == "time_total_s":
                if epochs is None:
                    # Continue training until time limit hit
                    config.trainer.epochs = sys.maxsize
                # else continue training until either time or trainer epochs limit hit
            elif epochs is not None and epochs != max_t:
                raise ValueError(
                    "Cannot set trainer `epochs` when using hyperopt scheduler w/different training_iteration `max_t`. "
                    "Unset one of these parameters in your config or make sure their values match."
                )
            else:
                # Run trainer until scheduler epochs limit hit
                config.trainer.epochs = max_t
        elif epochs is not None:
            scheduler.max_t = epochs  # run scheduler until trainer epochs limit hit


def set_preprocessing_parameters(config: "ModelConfig") -> None:
    """Reconcile conflicting preprocessing parameters in place."""
    _set_max_sequence_length(config)


def _set_max_sequence_length(config: "ModelConfig") -> None:
    """Ensures that `max_sequence_length` is never less than `sequence_length`."""

    types_with_sequence_length = [SEQUENCE, TEXT]
    for input_feature in config.input_features:
        if input_feature.type in types_with_sequence_length:
            sequence_length = input_feature.preprocessing.sequence_length
            max_sequence_length = input_feature.preprocessing.max_sequence_length
            if sequence_length is not None and sequence_length > max_sequence_length:
                warnings.warn(
                    "if `sequence_length` is not None, `max_sequence_length` must be greater than or equal "
                    "to `sequence_length`. Setting `max_sequence_length` to `sequence_length`."
                )
                input_feature.preprocessing.max_sequence_length = sequence_length


def set_tagger_decoder_parameters(config: "ModelConfig") -> None:
    """Overrides the reduce_input parameter for text and sequence output features when a tagger decoder is used.
    This is done to ensure that the decoder correctly gets a 3D tensor as input.

    Returns:
        None -> modifies output_features
    """
    for output_feature in config.output_features:
        if output_feature.type in {TEXT, SEQUENCE} and output_feature.decoder.type == "tagger":
            if output_feature.reduce_input is not None:
                warnings.warn(
                    "reduce_input must be set to `None` when using a tagger decoder for your output feature. "
                    f"Setting reduce_input to `None` for `{output_feature.name}`."
                )
                output_feature.reduce_input = None


def set_llm_parameters(config: "ModelConfig") -> None:
    if config.model_type != MODEL_LLM:
        return

    # Set max_new_tokens in generation config to the max sequence length of the output features. This goes first,
    # because the text decoders take max_new_tokens from it.
    _set_generation_max_new_tokens(config)

    # Set preprocessing parameters for text features for LLM model type
    _set_llm_tokenizers(config)

    # HACK(Arnav): Set Mixtral target modules when using LoRA
    # GitHub issue: https://github.com/ludwig-ai/ludwig/issues/3853
    # PEFT PR: https://github.com/huggingface/peft/pull/1376
    _set_mixtral_target_modules(config)

    # HACK(Arnav): Set Phi-2 target modules when using LoRA
    # GitHub issue: https://github.com/ludwig-ai/ludwig/issues/3910
    # PEFT PR: https://github.com/huggingface/peft/pull/1375
    _set_phi2_target_modules(config)

    # HACK(Arnav): Set Phi-3 target modules when using LoRA
    _set_phi3_target_modules(config)

    # HACK(Arnav): Set Gemma target modules when using LoRA
    # GitHub issue: https://github.com/ludwig-ai/ludwig/issues/3937
    # PEFT PR: https://github.com/huggingface/peft/pull/1499
    _set_gemma_target_modules(config)


def _set_llm_tokenizers(config: "ModelConfig") -> None:
    """Sets the tokenizers for the LLM model to the pretrained model name or path. This ensures that they use the
    correct shared vocabulary from the tokenizer.

    This also ensures padding is correctly set to left padding to prevent the LLM from trying to continue to sequence
    based on the right padding tokens, which might exist based on sequence length.
    """
    pretrained_model_name_or_path = config.base_model
    if not isinstance(pretrained_model_name_or_path, str) or pretrained_model_name_or_path is None:
        raise ValueError("Must set `base_model` when using the LLM model.")

    for input_feature in config.input_features:
        if input_feature.type == TEXT:
            input_feature.preprocessing.tokenizer = "hf_tokenizer"
            input_feature.preprocessing.pretrained_model_name_or_path = pretrained_model_name_or_path
            input_feature.preprocessing.padding = "left"

    for output_feature in config.output_features:
        if output_feature.type == TEXT:
            # Add tokenizer parameters to preprocessing so it can be used during post processing
            output_feature.preprocessing.tokenizer = "hf_tokenizer"
            output_feature.preprocessing.pretrained_model_name_or_path = pretrained_model_name_or_path
            output_feature.preprocessing.padding = "left"

            # Add tokenizer parameters to decoder so it can be used during the forward pass
            output_feature.decoder.pretrained_model_name_or_path = pretrained_model_name_or_path
            output_feature.decoder.max_new_tokens = config.generation.max_new_tokens
        elif output_feature.type == CATEGORY:
            # Tokenizer parameters
            output_feature.decoder.tokenizer = "hf_tokenizer"
            output_feature.decoder.pretrained_model_name_or_path = pretrained_model_name_or_path
            # Parameters for building decoder vocabulary
            output_feature.decoder.fallback_label = output_feature.preprocessing.fallback_label


def _get_maximum_possible_sequence_length(config: "ModelConfig", default_max_sequence_length: int) -> int:
    """Returns the maximum possible sequence length for the LLM model based on the model config."""
    max_possible_sequence_length = default_max_sequence_length
    if config.output_features[0].preprocessing.max_sequence_length is not None:
        # Note: We don't need to check for max between feature.preprocessing.max_sequence_length and
        # defaults.text.preprocessing.max_sequence_length because the latter is only applied to input features.
        max_possible_sequence_length = max(
            default_max_sequence_length, config.output_features[0].preprocessing.max_sequence_length
        )
    elif config.preprocessing.global_max_sequence_length is not None:
        # This is not perfect since it includes tokens from both input + output features, but this at least
        # ensures that max possible of the sequence length is used. It is very likely that the model learns
        # to generate sequences than this value.
        max_possible_sequence_length = max(
            max_possible_sequence_length, config.preprocessing.global_max_sequence_length
        )
    elif max_possible_sequence_length == default_max_sequence_length:
        # It's possible that both max_sequence_length and global_max_sequence_length are not set, in which case
        # we should fall back to the window size of the pretrained model. By this point, because of schema validation
        # checks, we know that the base_model exists so we can safely grab the base model's config.
        # TODO (Arnav): Figure out how to factor in rope scaling factor into this calculation.
        model_config = AutoConfig.from_pretrained(config.base_model)
        max_possible_sequence_length = get_context_len(model_config)
        # Artifically leave a buffer of half the total model window size to trade off
        # runtime while likely covering a majority of the max sequence length.
        max_possible_sequence_length = max_possible_sequence_length // 2
    return max_possible_sequence_length


def _set_generation_max_new_tokens(config: "ModelConfig") -> None:
    """Sets the max_new_tokens parameter in the generation config to the max sequence length of the output
    features.

    This ensures that the generation config is set to the correct value for the LLM model type.
    """
    _DEFAULT_MAX_SEQUENCE_LENGTH = LLMGenerationConfig().max_new_tokens
    if config.generation.max_new_tokens != _DEFAULT_MAX_SEQUENCE_LENGTH:
        # Max new tokens is explicitly set by user, so don't override
        return

    if config.output_features[0].type != TEXT:
        # This is trickier to set for other output features, so don't override for now.
        # TODO: Add better support for category output features
        return

    max_possible_sequence_length = _get_maximum_possible_sequence_length(config, _DEFAULT_MAX_SEQUENCE_LENGTH)

    logger.info(
        f"Setting generation max_new_tokens to {max_possible_sequence_length} to correspond with the max "
        "sequence length assigned to the output feature or the global max sequence length. This will ensure that "
        "the correct number of tokens are generated at inference time. To override this behavior, set "
        "`generation.max_new_tokens` to a different value in your Ludwig config."
    )
    config.generation.max_new_tokens = max_possible_sequence_length


def _set_mixtral_target_modules(config: "ModelConfig") -> None:
    """If the base model is Mixtral 7x8, LoRA is enabled and the target modules are not set, set the target modules
    to q_proj and v_proj."""
    if config.base_model not in {"mistralai/Mixtral-8x7B-v0.1", "mistralai/Mixtral-8x7B-Instruct-v0.1"}:
        return

    if not config.adapter:
        return

    if config.adapter.type != "lora" or config.adapter.target_modules:
        return

    target_modules = ["q_proj", "v_proj"]

    logger.info(f"Setting adapter target modules to {target_modules} for Mixtral 7x8 base model with LoRA adapter.")
    config.adapter.target_modules = target_modules


def _set_phi2_target_modules(config: "ModelConfig") -> None:
    """If the base model is Phi-2, LoRA is enabled and the target modules are not set, set the target modules to
    maximize performance."""
    if config.base_model not in {
        "microsoft/phi-1",
        "microsoft/phi-1_5",
        "microsoft/phi-2",
    }:
        return

    if not config.adapter:
        return

    if config.adapter.type != "lora" or config.adapter.target_modules:
        return

    target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]

    logger.info(f"Setting adapter target modules to {target_modules} for Phi-2 base model with LoRA adapter.")
    config.adapter.target_modules = target_modules


def _set_phi3_target_modules(config: "ModelConfig") -> None:
    if config.base_model not in {
        "microsoft/Phi-3-mini-4k-instruct",
        "microsoft/Phi-3-mini-128k-instruct",
    }:
        return

    if not config.adapter:
        return

    if config.adapter.type != "lora" or config.adapter.target_modules:
        return

    target_modules = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]

    logger.info(f"Setting adapter target modules to {target_modules} for Phi-3 base model with LoRA adapter.")
    config.adapter.target_modules = target_modules


def _set_gemma_target_modules(config: "ModelConfig") -> None:
    """If the base model is Gemma, LoRA is enabled and the target modules are not set, set the target modules to
    maximize performance."""
    if config.base_model not in {"google/gemma-2b", "google/gemma-2b-it", "google/gemma-7b", "google/gemma-7b-it"}:
        return

    if not config.adapter:
        return

    if config.adapter.type != "lora" or config.adapter.target_modules:
        return

    target_modules = ["q_proj", "v_proj"]
    config.adapter.target_modules = target_modules


@DeveloperAPI
def contains_grid_search_parameters(hyperopt_config: HyperoptConfigDict) -> bool:
    """Returns True if any hyperopt parameter in the config is using the grid_search space."""
    for _, param_info in hyperopt_config[PARAMETERS].items():
        if param_info.get(SPACE, None) == GRID_SEARCH:
            return True
    return False

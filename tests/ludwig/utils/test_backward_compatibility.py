import contextlib
import copy
import math
import re
from typing import Any

import pytest
import torch

from ludwig.constants import (
    BATCH_SIZE,
    BFILL,
    CLASS_WEIGHTS,
    DEFAULTS,
    EVAL_BATCH_SIZE,
    EXECUTOR,
    HYPEROPT,
    INPUT_FEATURES,
    LEARNING_RATE_SCHEDULER,
    LOSS,
    NUMBER,
    OUTPUT_FEATURES,
    PREPROCESSING,
    SCHEDULER,
    SPLIT,
    TRAINER,
    TYPE,
)
from ludwig.decoders.image_decoders import SegFormerDecoder
from ludwig.encoders.sequence_encoders import ParallelCNN, StackedCNN, StackedCNNRNN, StackedParallelCNN
from ludwig.encoders.timeseries_encoders import PatchTSTEncoder
from ludwig.schema.model_config import ModelConfig
from ludwig.schema.trainer import ECDTrainerConfig
from ludwig.utils.backward_compatibility import (
    _keep_bias_of_convolutions_in_cnn_encoders,
    _keep_encoder_of_sequence_combiner,
    _keep_sequences_of_h3_rnn_encoders,
    _remove_bin_edges_of_encoders,
    _remove_ignored_calibration_of_decoders,
    _remove_number_of_layers_that_cnn_encoders_ignored,
    _remove_options_that_combiners_ignored,
    _remove_options_that_losses_ignored,
    _remove_packing_of_inference_only_trainer,
    _remove_parameters_that_encoders_ignored,
    _replace_names_of_no_reduction,
    _set_feature_map_size_of_segformer_decoders,
    _update_backend_cache_credentials,
    _upgrade_encoder_decoder_params,
    _upgrade_feature,
    _upgrade_preprocessing_split,
    config_transformation_registry,
    upgrade_config_dict_to_latest_version,
    upgrade_missing_value_strategy,
    upgrade_model_progress,
)
from ludwig.utils.trainer_utils import TrainerMetric
from ludwig.utils.version_transformation import VersionTransformation, VersionTransformationRegistry


@contextlib.contextmanager
def expect_deprecation_warnings(*messages: str):
    """Asserts that the block emits a DeprecationWarning matching each of `messages` (regular expressions).

    The upgrades tested here warn about every deprecated parameter they rewrite; checking the warnings both tests
    them and keeps them out of the test output.

    Example:
        >>> with expect_deprecation_warnings("renamed `backend.credentials.cache`"):
        ...     _update_backend_cache_credentials({"cache_credentials": {}})
    """
    with pytest.warns(DeprecationWarning) as record:
        yield
    warned = [str(warning.message) for warning in record if issubclass(warning.category, DeprecationWarning)]
    for message in messages:
        assert any(re.search(message, w) for w in warned), f"No deprecation warning matches {message!r}: {warned}"


def test_preprocessing_backward_compatibility():
    # From v0.5.3.
    preprocessing_config = {
        "force_split": False,
        "split_probabilities": [0.7, 0.1, 0.2],
        "stratify": None,
    }

    with expect_deprecation_warnings("`preprocessing.split_probabilities`", "`preprocessing.force_split`"):
        _upgrade_preprocessing_split(preprocessing_config)

    assert preprocessing_config == {
        "split": {"probabilities": [0.7, 0.1, 0.2], "type": "random"},
    }


def test_audio_feature_backward_compatibility():
    # From v0.5.3.

    audio_feature_preprocessing_config = {
        "name": "audio_feature",
        "type": "audio",
        "preprocessing": {
            "audio_file_length_limit_in_s": 7.5,
            "missing_value_strategy": BFILL,
            "in_memory": True,
            "padding_value": 0,
            "norm": None,
            "audio_feature": {
                "type": "fbank",
                "window_length_in_s": 0.04,
                "window_shift_in_s": 0.02,
                "num_fft_points": None,
                "window_type": "hamming",
                "num_filter_bands": 80,
            },
        },
    }

    global_preprocessing_config = {
        "audio": {
            "audio_file_length_limit_in_s": 7.5,
            "missing_value_strategy": BFILL,
            "in_memory": True,
            "padding_value": 0,
            "norm": None,
            "audio_feature": {
                "type": "fbank",
                "window_length_in_s": 0.04,
                "window_shift_in_s": 0.02,
                "num_fft_points": None,
                "window_type": "hamming",
                "num_filter_bands": 80,
            },
        },
    }

    with expect_deprecation_warnings("`audio_feature`"):
        _upgrade_feature(audio_feature_preprocessing_config)
    with expect_deprecation_warnings("`audio_feature`"):
        _upgrade_preprocessing_split(global_preprocessing_config)

    assert global_preprocessing_config == {
        "audio": {
            "audio_file_length_limit_in_s": 7.5,
            "missing_value_strategy": BFILL,
            "in_memory": True,
            "padding_value": 0,
            "norm": None,
            "type": "fbank",
            "window_length_in_s": 0.04,
            "window_shift_in_s": 0.02,
            "num_fft_points": None,
            "window_type": "hamming",
            "num_filter_bands": 80,
        }
    }

    assert audio_feature_preprocessing_config == {
        "name": "audio_feature",
        "type": "audio",
        "preprocessing": {
            "audio_file_length_limit_in_s": 7.5,
            "missing_value_strategy": BFILL,
            "in_memory": True,
            "padding_value": 0,
            "norm": None,
            "type": "fbank",
            "window_length_in_s": 0.04,
            "window_shift_in_s": 0.02,
            "num_fft_points": None,
            "window_type": "hamming",
            "num_filter_bands": 80,
        },
    }


def test_encoder_decoder_backwards_compatibility():
    old_config = {
        "input_features": [
            {
                "name": "text_feature",
                "type": "text",
                "preprocessing": {
                    "missing_value_strategy": "drop_row",
                },
                "encoder": "rnn",
                "bidirectional": True,
                "representation": "dense",
                "num_layers": 2,
            },
            {
                "name": "image_feature_1",
                "type": "image",
                "preprocessing": {
                    "height": 7.5,
                    "width": 7.5,
                    "num_channels": 4,
                },
                "encoder": "resnet",
                "num_channels": 4,
                "dropout": 0.1,
                "resnet_size": 100,
            },
            {
                "name": "image_feature_2",
                "type": "image",
                "tied": "image_feature_1",
                "preprocessing": {
                    "height": 7.5,
                    "width": 7.5,
                    "num_channels": 4,
                },
                "encoder": "resnet",
            },
        ],
        "output_features": [
            {
                "name": "category_feature",
                "type": "category",
                "top_k": 3,
                "preprocessing": {
                    "missing_value_strategy": BFILL,
                },
                "decoder": "classifier",
                "num_classes": 10,
                "use_bias": False,
            },
            {
                "name": "binary_feature",
                "type": "binary",
                "dependencies": ["category_feature"],
                "loss": {
                    "type": "cross_entropy",
                },
                "reduce_dependencies": "mean",
                "decoder": "regressor",
                "use_bias": True,
                "bias_initializer": "constant",
            },
            {
                "name": "vector_feature",
                "type": "vector",
                "decoder": "projector",
                "num_fc_layers": 5,
                "output_size": 128,
                "activation": "tanh",
                "dropout": 0.1,
            },
        ],
    }

    for feature in old_config[INPUT_FEATURES]:
        with expect_deprecation_warnings("encoder specific parameters should now be nested"):
            _upgrade_encoder_decoder_params(feature, True)

    for feature in old_config[OUTPUT_FEATURES]:
        with expect_deprecation_warnings("decoder specific parameters should now be nested"):
            _upgrade_encoder_decoder_params(feature, False)

    assert old_config == {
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
                    "height": 7.5,
                    "width": 7.5,
                    "num_channels": 4,
                },
                "encoder": {
                    "type": "resnet",
                    "num_channels": 4,
                    "dropout": 0.1,
                    "resnet_size": 100,
                },
            },
            {
                "name": "image_feature_2",
                "type": "image",
                "tied": "image_feature_1",
                "preprocessing": {
                    "height": 7.5,
                    "width": 7.5,
                    "num_channels": 4,
                },
                "encoder": {"type": "resnet"},
            },
        ],
        "output_features": [
            {
                "name": "category_feature",
                "type": "category",
                "num_classes": 10,
                "top_k": 3,
                "preprocessing": {
                    "missing_value_strategy": BFILL,
                },
                "decoder": {
                    "type": "classifier",
                    "fc_use_bias": False,
                    "use_bias": False,
                },
            },
            {
                "name": "binary_feature",
                "type": "binary",
                "dependencies": ["category_feature"],
                "loss": {
                    "type": "cross_entropy",
                },
                "reduce_dependencies": "mean",
                "decoder": {
                    "type": "regressor",
                    "fc_use_bias": True,
                    "fc_bias_initializer": "constant",
                    "bias_initializer": "constant",
                    "use_bias": True,
                },
            },
            {
                "name": "vector_feature",
                "type": "vector",
                "decoder": {
                    "type": "projector",
                    "num_fc_layers": 5,
                    "fc_output_size": 128,
                    "fc_activation": "tanh",
                    "fc_dropout": 0.1,
                    "output_size": 128,
                    "activation": "tanh",
                    "dropout": 0.1,
                },
            },
        ],
    }


def test_deprecated_field_aliases():
    config = {
        "ludwig_version": "0.4",
        INPUT_FEATURES: [{"name": "num_in", "type": "numerical"}],
        OUTPUT_FEATURES: [{"name": "num_out", "type": "numerical"}],
        HYPEROPT: {
            "parameters": {
                "training.learning_rate": {
                    "space": "loguniform",
                    "lower": 0.001,
                    "upper": 0.1,
                },
            },
            "goal": "minimize",
            "sampler": {"type": "grid", "num_samples": 2, "scheduler": {"type": "fifo"}},
            "executor": {
                "type": "grid",
                "search_alg": "bohb",
            },
        },
        PREPROCESSING: {
            "numerical": {
                "fill_value": 2,
                "missing_value_strategy": "fill_with_const",
            },
        },
        "training": {
            "epochs": 2,
            "eval_batch_size": 0,
            "reduce_learning_rate_on_plateau": 2,
            "reduce_learning_rate_on_plateau_patience": 5,
            "decay": True,
            "learning_rate_warmup_epochs": 2,
        },
    }

    with expect_deprecation_warnings(
        'Feature type "numerical" renamed to "number"',
        'Config section "training" renamed to "trainer"',
        'executor type "grid" not supported',
        '"sampler" is no longer supported',
        'Moved "num_samples" from "sampler" to "executor"',
        'Moved "scheduler" from "sampler" to "executor"',
        "`trainer.eval_batch_size` value `0` changed to `None`",
        "preprocessing configuration for `numerical` feature type",
        "`trainer.reduce_learning_rate_on_plateau` has been moved",
        "`trainer.learning_rate_warmup_epochs` has been moved",
    ):
        updated_config = upgrade_config_dict_to_latest_version(config)

    assert updated_config["input_features"][0][TYPE] == NUMBER
    assert updated_config["output_features"][0][TYPE] == NUMBER

    # "numerical" preprocssing directive should be translated to "number" and moved into the defaults section.
    assert PREPROCESSING not in updated_config
    assert updated_config[DEFAULTS][NUMBER][PREPROCESSING]["fill_value"] == 2

    assert "training" not in updated_config
    assert updated_config[TRAINER]["epochs"] == 2
    assert updated_config[TRAINER][EVAL_BATCH_SIZE] is None

    assert LEARNING_RATE_SCHEDULER in updated_config[TRAINER]
    assert updated_config[TRAINER][LEARNING_RATE_SCHEDULER]["reduce_on_plateau"] == 2
    assert updated_config[TRAINER][LEARNING_RATE_SCHEDULER]["reduce_on_plateau_patience"] == 5
    assert updated_config[TRAINER][LEARNING_RATE_SCHEDULER]["decay"] == "exponential"
    assert updated_config[TRAINER][LEARNING_RATE_SCHEDULER]["warmup_evaluations"] == 2

    hparams = updated_config[HYPEROPT]["parameters"]
    assert "training.learning_rate" not in hparams
    assert "trainer.learning_rate" in hparams

    assert "sampler" not in updated_config[HYPEROPT]

    assert updated_config[HYPEROPT]["executor"]["type"] == "ray"
    assert "num_samples" in updated_config[HYPEROPT]["executor"]
    assert "scheduler" in updated_config[HYPEROPT]["executor"]

    ModelConfig.from_dict(updated_config)


@pytest.mark.parametrize("force_split", [None, False, True])
@pytest.mark.parametrize("stratify", [None, "cat_in"])
def test_deprecated_split_aliases(stratify, force_split):
    split_probabilities = [0.6, 0.2, 0.2]
    config = {
        "ludwig_version": "0.4",
        INPUT_FEATURES: [{"name": "num_in", "type": "number"}, {"name": "cat_in", "type": "category"}],
        OUTPUT_FEATURES: [{"name": "num_out", "type": "number"}],
        PREPROCESSING: {
            "force_split": force_split,
            "split_probabilities": split_probabilities,
            "stratify": stratify,
        },
    }

    expected_warnings = ["`preprocessing.split_probabilities`"]
    if force_split is not None:
        expected_warnings.append("`preprocessing.force_split`")
    if stratify is not None:
        expected_warnings.append("`preprocessing.stratify`")
    with expect_deprecation_warnings(*expected_warnings):
        updated_config = upgrade_config_dict_to_latest_version(config)

    assert "force_split" not in updated_config[PREPROCESSING]
    assert "split_probabilities" not in updated_config[PREPROCESSING]
    assert "stratify" not in updated_config[PREPROCESSING]

    assert SPLIT in updated_config[PREPROCESSING]
    split = updated_config[PREPROCESSING][SPLIT]

    assert split["probabilities"] == split_probabilities
    if stratify is None:
        if force_split:
            assert split.get(TYPE) == "random"
    else:
        assert split.get(TYPE) == "stratify"
        assert split.get("column") == stratify


@pytest.mark.parametrize("use_scheduler", [True, False])
def test_deprecated_hyperopt_sampler_early_stopping(use_scheduler):
    sampler = {
        "type": "ray",
        "num_samples": 2,
    }

    if use_scheduler:
        sampler[SCHEDULER] = {
            "type": "async_hyperband",
            "max_t": 200,
            "time_attr": "time_total_s",
            "grace_period": 72,
            "reduction_factor": 5,
        }

    config = {
        INPUT_FEATURES: [
            {
                "type": "category",
                "name": "cat_input_feature",
            },
        ],
        OUTPUT_FEATURES: [
            {
                "type": "number",
                "name": "num_output_feature",
            },
        ],
        "hyperopt": {
            "search_alg": {
                "type": "variant_generator",
            },
            "executor": {
                "type": "ray",
                "time_budget_s": 200,
                "cpu_resources_per_trial": 1,
            },
            "sampler": sampler,
            "parameters": {
                "trainer.batch_size": {
                    "space": "choice",
                    "categories": [64, 128, 256],
                },
                "trainer.learning_rate": {
                    "space": "loguniform",
                    "lower": 0.001,
                    "upper": 0.1,
                },
            },
        },
    }

    expected_warnings = ['"sampler" is no longer supported', 'Moved "num_samples" from "sampler" to "executor"']
    if use_scheduler:
        expected_warnings.append('Moved "scheduler" from "sampler" to "executor"')
    with expect_deprecation_warnings(*expected_warnings):
        updated_config = upgrade_config_dict_to_latest_version(config)
    if use_scheduler:
        assert SCHEDULER in updated_config[HYPEROPT][EXECUTOR]

    merged_config = ModelConfig.from_dict(updated_config).to_dict()

    # When a scheulder is provided, early stopping in the rendered config needs to be disabled to allow the
    # hyperopt scheduler to manage trial lifecycle.
    expected_early_stop = -1 if use_scheduler else ECDTrainerConfig().early_stop
    assert merged_config[TRAINER]["early_stop"] == expected_early_stop


def test_validate_old_model_config():
    old_valid_config = {
        "input_features": [
            {"name": "feature_1", "type": "category"},
            {"name": "Sex", "type": "category", "encoder": "dense"},
        ],
        "output_features": [
            {"name": "Survived", "type": "category"},
        ],
    }

    old_invalid_config = {
        "input_features": [
            {"name": "feature_1", "type": "category"},
            {"name": "Sex", "type": "category", "encoder": "fake_encoder"},
        ],
        "output_features": [
            {"name": "Survived", "type": "category"},
        ],
    }

    with expect_deprecation_warnings("encoder specific parameters should now be nested"):
        ModelConfig.from_dict(old_valid_config)

    with pytest.raises(Exception), expect_deprecation_warnings("encoder specific parameters should now be nested"):
        ModelConfig.from_dict(old_invalid_config)


@pytest.mark.parametrize("missing_value_strategy", ["backfill", "pad"])
def test_update_missing_value_strategy(missing_value_strategy: str):
    old_valid_config = {
        "input_features": [
            {
                "name": "input_feature_1",
                "type": "category",
                "preprocessing": {"missing_value_strategy": missing_value_strategy},
            }
        ],
        "output_features": [
            {"name": "output_feature_1", "type": "category"},
        ],
    }

    with expect_deprecation_warnings(f"instead of `{missing_value_strategy}` as the missing value strategy"):
        updated_config = upgrade_missing_value_strategy(old_valid_config)

    expected_config = copy.deepcopy(old_valid_config)
    if missing_value_strategy == "backfill":
        expected_config["input_features"][0]["preprocessing"]["missing_value_strategy"] = "bfill"
    else:
        expected_config["input_features"][0]["preprocessing"]["missing_value_strategy"] = "ffill"

    assert updated_config == expected_config


def test_update_increase_batch_size_on_plateau_max():
    old_valid_config = {
        "input_features": [{"name": "input_feature_1", "type": "category"}],
        "output_features": [{"name": "output_feature_1", "type": "category"}],
        "trainer": {
            "increase_batch_size_on_plateau_max": 256,
        },
    }

    with (
        expect_deprecation_warnings('"increase_batch_size_on_plateau_max" renamed to "max_batch_size"'),
        pytest.warns(UserWarning, match='Setting "max_batch_size" config param'),
    ):
        updated_config = upgrade_config_dict_to_latest_version(old_valid_config)
    del updated_config["ludwig_version"]

    expected_config = copy.deepcopy(old_valid_config)
    del expected_config["trainer"]["increase_batch_size_on_plateau_max"]
    expected_config["trainer"]["max_batch_size"] = 256

    assert updated_config == expected_config


def test_old_class_weights_default():
    old_config = {
        "input_features": [
            {
                "name": "input_feature_1",
                "type": "category",
            }
        ],
        "output_features": [
            {"name": "output_feature_1", "type": "category", "loss": {"class_weights": 1}},
        ],
    }

    new_config = {
        "input_features": [
            {
                "name": "input_feature_1",
                "type": "category",
            }
        ],
        "output_features": [
            {"name": "output_feature_1", "type": "category", "loss": {"class_weights": None}},
        ],
    }

    upgraded_config = upgrade_config_dict_to_latest_version(old_config)
    del upgraded_config["ludwig_version"]
    assert new_config == upgraded_config

    old_config[OUTPUT_FEATURES][0][LOSS][CLASS_WEIGHTS] = [0.5, 0.8, 1]
    new_config[OUTPUT_FEATURES][0][LOSS][CLASS_WEIGHTS] = [0.5, 0.8, 1]

    upgraded_config = upgrade_config_dict_to_latest_version(old_config)
    del upgraded_config["ludwig_version"]
    assert new_config == upgraded_config


def test_upgrade_model_progress():
    old_model_progress = {
        "batch_size": 64,
        "best_eval_metric": 0.5,
        "best_increase_batch_size_eval_metric": math.inf,
        "best_reduce_learning_rate_eval_metric": math.inf,
        "epoch": 2,
        "last_improvement": 1,
        "last_improvement_epoch": 1,
        "best_eval_metric_epoch": 1,
        "last_increase_batch_size": 0,
        "last_increase_batch_size_epoch": 0,
        "last_increase_batch_size_eval_metric_improvement": 0,
        "last_learning_rate_reduction": 0,
        "last_learning_rate_reduction_epoch": 0,
        "last_reduce_learning_rate_eval_metric_improvement": 0,
        "learning_rate": 0.001,
        "num_increases_batch_size": 0,
        "num_reductions_learning_rate": 0,
        "steps": 224,
        "test_metrics": {
            "combined": {"loss": [0.59, 0.56]},
            "delinquent": {
                "accuracy": [0.77, 0.78],
            },
        },
        "train_metrics": {"combined": {"loss": [0.58, 0.55]}, "delinquent": {"roc_auc": [0.53, 0.54]}},
        "vali_metrics": {"combined": {"loss": [0.59, 0.60]}, "delinquent": {"roc_auc": [0.53, 0.44]}},
    }

    new_model_progress = upgrade_model_progress(old_model_progress)

    assert new_model_progress == {
        "batch_size": 64,
        "best_eval_metric_value": 0.5,
        "best_increase_batch_size_eval_metric": float("inf"),
        "epoch": 2,
        "last_improvement_steps": 64,
        "best_eval_metric_steps": 0,
        "best_eval_metric_epoch": 1,
        "last_increase_batch_size": 0,
        "last_increase_batch_size_eval_metric_improvement": 0,
        "last_learning_rate_reduction": 0,
        "learning_rate": 0.001,
        "num_increases_batch_size": 0,
        "num_reductions_learning_rate": 0,
        "steps": 224,
        "test_metrics": {
            "combined": {
                "loss": [TrainerMetric(epoch=1, step=64, value=0.59), TrainerMetric(epoch=2, step=128, value=0.56)]
            },
            "delinquent": {
                "accuracy": [TrainerMetric(epoch=1, step=64, value=0.77), TrainerMetric(epoch=2, step=128, value=0.78)]
            },
        },
        "train_metrics": {
            "combined": {
                "loss": [TrainerMetric(epoch=1, step=64, value=0.58), TrainerMetric(epoch=2, step=128, value=0.55)]
            },
            "delinquent": {
                "roc_auc": [TrainerMetric(epoch=1, step=64, value=0.53), TrainerMetric(epoch=2, step=128, value=0.54)]
            },
        },
        "last_learning_rate_reduction_steps": 0,
        "last_increase_batch_size_steps": 0,
        "validation_metrics": {
            "combined": {
                "loss": [TrainerMetric(epoch=1, step=64, value=0.59), TrainerMetric(epoch=2, step=128, value=0.6)]
            },
            "delinquent": {
                "roc_auc": [TrainerMetric(epoch=1, step=64, value=0.53), TrainerMetric(epoch=2, step=128, value=0.44)]
            },
        },
        "tune_checkpoint_num": 0,
        "checkpoint_number": 0,
        "best_eval_metric_checkpoint_number": 0,
        "best_eval_train_metrics": {},
        "best_eval_validation_metrics": {},
        "best_eval_test_metrics": {},
    }

    # Verify that we don't make changes to already-valid model progress dicts.
    # To do so, we modify the batch size value and re-run the upgrade on the otherwise-valid `new_model_progress` dict.
    new_model_progress["batch_size"] = 1
    unchanged_model_progress = upgrade_model_progress(new_model_progress)
    assert unchanged_model_progress == new_model_progress


def test_upgrade_model_progress_already_valid():
    # Verify that we don't make changes to already-valid model progress dicts.
    valid_model_progress = {
        BATCH_SIZE: 128,
        "best_eval_metric_checkpoint_number": 7,
        "best_eval_metric_epoch": 6,
        "best_eval_metric_steps": 35,
        "best_eval_metric_value": 0.719,
        "best_eval_test_metrics": {
            "Survived": {"accuracy": 0.634, "loss": 3.820, "roc_auc": 0.598},
            "combined": {"loss": 3.820},
        },
        "best_eval_train_metrics": {
            "Survived": {"accuracy": 0.682, "loss": 4.006, "roc_auc": 0.634},
            "combined": {"loss": 4.006},
        },
        "best_eval_validation_metrics": {
            "Survived": {"accuracy": 0.719, "loss": 4.396, "roc_auc": 0.667},
            "combined": {"loss": 4.396},
        },
        "best_increase_batch_size_eval_metric": float("inf"),
        "checkpoint_number": 12,
        "epoch": 12,
        "last_increase_batch_size": 0,
        "last_increase_batch_size_eval_metric_improvement": 0,
        "last_increase_batch_size_steps": 0,
        "last_learning_rate_reduction": 0,
        "last_learning_rate_reduction_steps": 0,
        "learning_rate": 0.001,
        "num_increases_batch_size": 0,
        "num_reductions_learning_rate": 0,
        "steps": 60,
        "test_metrics": {
            "Survived": {
                "accuracy": [
                    [0, 5, 0.651],
                    [1, 10, 0.651],
                ],
                "loss": [
                    [0, 5, 4.130],
                    [1, 10, 4.074],
                ],
                "roc_auc": [
                    [0, 5, 0.574],
                    [1, 10, 0.595],
                ],
            },
            "combined": {
                "loss": [
                    [0, 5, 4.130],
                    [1, 10, 4.074],
                ]
            },
        },
        "train_metrics": {
            "Survived": {
                "accuracy": [
                    [0, 5, 0.6875],
                    [1, 10, 0.6875],
                ],
                "loss": [
                    [0, 5, 4.417],
                    [1, 10, 4.344],
                ],
                "roc_auc": [
                    [0, 5, 0.628],
                    [1, 10, 0.629],
                ],
            },
            "combined": {
                "loss": [
                    [0, 5, 4.417],
                    [1, 10, 4.344],
                ]
            },
        },
        "tune_checkpoint_num": 0,
        "validation_metrics": {
            "Survived": {
                "accuracy": [
                    [0, 5, 0.696],
                    [1, 10, 0.696],
                ],
                "loss": [
                    [0, 5, 4.494],
                    [1, 10, 4.473],
                ],
                "roc_auc": [
                    [0, 5, 0.675],
                    [1, 10, 0.671],
                ],
            },
            "combined": {
                "loss": [
                    [0, 5, 4.494],
                    [1, 10, 4.473],
                ]
            },
        },
    }

    unchanged_model_progress = upgrade_model_progress(valid_model_progress)
    assert unchanged_model_progress == valid_model_progress


def test_cache_credentials_backward_compatibility():
    # From v0.6.3.
    creds = {"s3": {"client_kwargs": {}}}
    backend = {"type": "local", "cache_dir": "/foo/bar", "cache_credentials": creds}

    with expect_deprecation_warnings("`backend.cache_credentials` has been renamed"):
        _update_backend_cache_credentials(backend)

    assert backend == {"type": "local", "cache_dir": "/foo/bar", "credentials": {"cache": creds}}


@pytest.mark.parametrize(
    "encoder,upgraded_type",
    [
        ({"type": "resnet"}, "resnet"),
        ({"type": "vit"}, "vit"),
        ({"type": "_resnet_legacy"}, "resnet"),
        ({"type": "_vit_legacy"}, "vit"),
    ],
    ids=["resnet", "vit", "resnet_legacy_internal", "vit_legacy_internal"],
)
def test_legacy_image_encoders(encoder: dict[str, Any], upgraded_type: str):
    config = {
        "input_features": [{"name": "image1", "type": "image", "encoder": encoder}],
        "output_features": [{"name": "binary1", "type": "binary"}],
    }

    is_legacy = encoder["type"] != upgraded_type
    with expect_deprecation_warnings("has been removed") if is_legacy else contextlib.nullcontext():
        updated_config = upgrade_config_dict_to_latest_version(config)

    expected_encoder = {
        **encoder,
        **{"type": upgraded_type},
    }
    assert updated_config["input_features"][0]["encoder"] == expected_encoder


def test_load_config_missing_hyperopt():
    old_valid_config = {
        "input_features": [
            {"name": "feature_1", "type": "category"},
            {"name": "Sex", "type": "category", "encoder": "dense"},
        ],
        "output_features": [
            {"name": "Survived", "type": "category"},
        ],
        "combiner": {"type": "concat"},
        "trainer": {},
        "hyperopt": {},
    }

    with expect_deprecation_warnings(r"Config section `hyperopt: \{\}` is deprecated"):
        config_obj = ModelConfig.from_dict(old_valid_config)
    assert config_obj.hyperopt is None
    assert config_obj.to_dict()[HYPEROPT] is None


def test_type_removed_from_defaults_config():
    config = {
        "input_features": [
            {"name": "feature_1", "type": "category"},
            {"name": "Sex", "type": "category"},
        ],
        "output_features": [
            {"name": "Survived", "type": "category"},
        ],
        "defaults": {
            "binary": {
                "encoder": {
                    "type": "passthrough",
                },
                "preprocessing": {
                    "missing_value_strategy": "fill_with_false",
                },
                "type": "binary",
            },
            "category": {
                "encoder": {
                    "type": "onehot",
                },
                "preprocessing": {
                    "missing_value_strategy": "fill_with_const",
                    "most_common": 10000,
                },
                "type": "category",
            },
        },
        "model_type": "ecd",
    }

    config_obj = ModelConfig.from_dict(config).to_dict()

    for feature_type in config_obj.get("defaults"):
        assert "type" not in config_obj["defaults"][feature_type]


@pytest.mark.parametrize("trainer_type, is_kept", [("none", False), ("finetune", True)])
def test_packing_of_inference_only_trainer_is_removed(trainer_type, is_kept):
    trainer = {"type": trainer_type, "packing": True, "packing_max_sequences_per_pack": 8}
    assert ("packing" in _remove_packing_of_inference_only_trainer(trainer)) is is_kept


def test_sequence_combiner_of_saved_model_keeps_its_encoder():
    encoder = {"type": "stacked_cnn", "num_filters": 32, "filter_size": 3}
    config = {"combiner": {"type": "sequence", "encoder": encoder}}

    # Saved models did not use the parameters of the encoder, and were trained with a filter size of 5.
    upgraded_config = _keep_encoder_of_sequence_combiner(copy.deepcopy({**config, "ludwig_version": "0.18.2"}))
    assert upgraded_config["combiner"]["encoder"] == {"type": "stacked_cnn", "filter_size": 5}

    # Users expect that the parameters of a new config are used.
    assert _keep_encoder_of_sequence_combiner(copy.deepcopy(config)) == config

    # The config of a new model gets the current version before it is upgraded a second time.
    new_config = {**config, "ludwig_version": "0.18.3"}
    assert _keep_encoder_of_sequence_combiner(copy.deepcopy(new_config)) == new_config


@pytest.mark.parametrize(
    "encoder,upgraded_encoder",
    [
        (
            {"type": "deberta", "use_pretrained": False, "vocab_size": 100, "hidden_size": 64, "layer_norm_eps": 1e-12},
            {
                "type": "deberta",
                "use_pretrained": False,
                "vocab_size": 100,
                "relative_attention": False,
                "position_biased_input": True,
                "norm_rel_ebd": "none",
            },
        ),
        ({"type": "mamba2", "representation": "sparse", "d_model": 32}, {"type": "mamba2", "d_model": 32}),
        ({"type": "rnn", "representation": "sparse"}, {"type": "rnn", "representation": "sparse"}),
    ],
)
def test_parameters_that_encoders_ignored_are_removed_from_saved_models(encoder, upgraded_encoder):
    def upgrade(**version):
        config = {"input_features": [{"name": "text", "type": "text", "encoder": dict(encoder)}], **version}
        return _remove_parameters_that_encoders_ignored(config)["input_features"][0]["encoder"]

    assert upgrade(ludwig_version="0.18.2") == upgraded_encoder
    assert upgrade(ludwig_version="0.18.3") == encoder
    assert upgrade() == encoder


@pytest.mark.parametrize(
    "loss, upgraded_loss",
    [
        (
            {"type": "softmax_cross_entropy", "class_weights": [1, 2], "confidence_penalty": 0.1, "robust_lambda": 3},
            {"type": "softmax_cross_entropy", "class_weights": [1, 2]},
        ),
        (
            {"type": "next_token_softmax_cross_entropy", "class_weights": [1]},
            {"type": "next_token_softmax_cross_entropy"},
        ),
        (
            {"type": "binary_weighted_cross_entropy", "confidence_penalty": 0.1, "robust_lambda": 3},
            {"type": "binary_weighted_cross_entropy", "confidence_penalty": 0.1, "robust_lambda": 1},
        ),
    ],
)
def test_options_that_losses_ignored_are_removed_from_saved_models(loss, upgraded_loss):
    def upgrade(**version):
        config = {"output_features": [{"name": "label", "type": "category", "loss": dict(loss)}], **version}
        return _remove_options_that_losses_ignored(config)["output_features"][0]["loss"]

    assert upgrade(ludwig_version="0.18.3") == upgraded_loss
    assert upgrade(ludwig_version="0.18.4") == loss
    assert upgrade() == loss


@pytest.mark.parametrize("name", ["none", "None"])
def test_names_of_no_reduction_are_replaced(name):
    assert _replace_names_of_no_reduction({"encoder": {"reduce_output": name}}) == {"encoder": {"reduce_output": None}}


def test_transformation_of_nested_section():
    registry = VersionTransformationRegistry()
    registry.register(
        VersionTransformation(
            transform=lambda text: {**text, "is_upgraded": True}, version="0.2", prefixes=["defaults.text"]
        )
    )
    upgraded_config = registry.update_config({"defaults": {"text": {}, "number": {}}}, "0.1", "0.2")
    assert upgraded_config["defaults"] == {"text": {"is_upgraded": True}, "number": {}}


def test_options_that_combiners_ignored_are_removed_from_saved_models():
    def upgrade(combiner_type, **version):
        config = {"combiner": {"type": combiner_type, "num_layers": 3, "fc_residual": True}, **version}
        return _remove_options_that_combiners_ignored(config)["combiner"]

    assert upgrade("cross_attention", ludwig_version="0.18.19") == {"type": "cross_attention"}
    # This combiner used the number of layers.
    assert upgrade("transformer", ludwig_version="0.18.19") == {"type": "transformer", "num_layers": 3}
    for version in ({}, {"ludwig_version": "0.18.20"}):
        assert upgrade("transformer", **version) == {"type": "transformer", "num_layers": 3, "fc_residual": True}
    assert _remove_options_that_combiners_ignored({"ludwig_version": "0.18.19"}) == {"ludwig_version": "0.18.19"}


def test_calibration_that_was_ignored_is_removed_from_saved_models():
    def upgrade(**version):
        decoder = {"type": "classifier", "calibration": "temperature_scaling"}
        config = {"output_features": [{"name": "label", "type": "category", "decoder": decoder}], **version}
        return _remove_ignored_calibration_of_decoders(config)["output_features"][0]["decoder"]

    assert "calibration" not in upgrade(ludwig_version="0.18.3")
    assert "calibration" in upgrade(ludwig_version="0.18.4")
    assert "calibration" in upgrade()


def test_saved_segformer_decoders_keep_their_feature_map():
    def upgrade(decoder, **version):
        config = {
            "output_features": [{"name": "mask", "type": "image", "decoder": decoder}],
            "defaults": {"image": {"decoder": decoder}},
            **version,
        }
        config = _set_feature_map_size_of_segformer_decoders(copy.deepcopy(config))
        assert config["defaults"]["image"]["decoder"] == config["output_features"][0]["decoder"]
        return config["output_features"][0]["decoder"]

    decoder = {"type": "segformer", "hidden_size": 8}
    upgraded = upgrade(decoder, ludwig_version="0.18.19")
    assert upgraded == {**decoder, "feature_map_size": 1}
    assert upgrade(decoder, ludwig_version="0.18.20") == upgrade(decoder) == decoder
    assert upgrade({"type": "fpn"}, ludwig_version="0.18.19") == {"type": "fpn"}

    # These are the shapes of the saved weights.
    del upgraded["type"]
    weights = SegFormerDecoder(input_size=6, height=32, width=32, num_classes=3, **upgraded).state_dict()
    assert {name: tuple(weight.shape) for name, weight in weights.items() if name.endswith("weight")} == {
        "mlp.0.weight": (8, 6),
        "mlp.3.weight": (8, 8),
        "classifier.weight": (3, 8, 1, 1),
    }


def test_renamed_bin_edges_are_removed():
    config = {
        "input_features": [{"name": "x", "type": "number", "encoder": {"type": "ple", "ple_bin_edges": None}}],
        "defaults": {"number": {"encoder": {"type": "bins", "bins_bin_edges": None}}},
    }
    assert _remove_bin_edges_of_encoders(config) == {
        "input_features": [{"name": "x", "type": "number", "encoder": {"type": "ple"}}],
        "defaults": {"number": {"encoder": {"type": "bins"}}},
    }


def test_number_of_layers_that_cnn_encoders_ignored_is_removed_from_saved_models():
    def upgrade(feature_type="text", **version):
        encoders = [
            {"type": "stacked_cnn", "num_conv_layers": 2},
            {"type": "stacked_parallel_cnn", "num_stacked_layers": 2},
            {"type": "cnnrnn", "num_conv_layers": 2},
        ]
        config = {
            "input_features": [{"name": str(i), "type": feature_type, "encoder": e} for i, e in enumerate(encoders)],
            "defaults": {feature_type: {"encoder": dict(encoders[0])}},
            "combiner": {"type": "sequence", "encoder": {"type": "parallel_cnn", "num_conv_layers": 2}},
            **version,
        }
        config = _remove_number_of_layers_that_cnn_encoders_ignored(config)
        sections = [*config["input_features"], config["defaults"][feature_type], config["combiner"]]
        return [section["encoder"] for section in sections]

    stacked, stacked_parallel, cnnrnn, default, combiner = upgrade(ludwig_version="0.18.13")
    assert stacked == default == {"type": "stacked_cnn"}
    assert stacked_parallel == {"type": "stacked_parallel_cnn"}
    assert combiner == {"type": "parallel_cnn"}
    assert "num_conv_layers" not in cnnrnn
    assert len(cnnrnn["conv_layers"]) == 6

    # The encoder of images used the number, and so do the others now.
    assert upgrade("image", ludwig_version="0.18.13")[0] == {"type": "stacked_cnn", "num_conv_layers": 2}
    for version in ({}, {"ludwig_version": "0.18.14"}):
        assert upgrade(**version)[0] == {"type": "stacked_cnn", "num_conv_layers": 2}


def test_bias_of_convolutions_in_cnn_encoders_is_kept_in_saved_models():
    def upgrade(encoder, feature_type="text", **version):
        config = {"input_features": [{"name": "x", "type": feature_type, "encoder": encoder}], **version}
        return _keep_bias_of_convolutions_in_cnn_encoders(copy.deepcopy(config))["input_features"][0]["encoder"]

    parallel = upgrade({"type": "parallel_cnn", "use_bias": False}, ludwig_version="0.18.13")
    assert parallel == {
        "type": "parallel_cnn",
        "use_bias": False,
        "conv_layers": [{"filter_size": size, "use_bias": True} for size in (2, 3, 4, 5)],
    }
    stacked_parallel = upgrade({"type": "stacked_parallel_cnn", "use_bias": False}, ludwig_version="0.18.13")
    assert [len(layers) for layers in stacked_parallel["stacked_layers"]] == [4, 4, 4]
    assert all(layer["use_bias"] for layers in stacked_parallel["stacked_layers"] for layer in layers)

    # The bias of a layer was also ignored.
    layers = [{"filter_size": 3, "use_bias": False}, {"filter_size": 5}]
    upgraded = upgrade({"type": "stacked_cnn", "conv_layers": layers}, ludwig_version="0.18.13")
    assert upgraded["conv_layers"] == [{"filter_size": 3, "use_bias": True}, {"filter_size": 5}]

    # Encoders with a bias, of images, or of new models are left as they are.
    for encoder, feature_type, version in [
        ({"type": "stacked_cnn"}, "text", {"ludwig_version": "0.18.13"}),
        ({"type": "stacked_cnn", "use_bias": False}, "image", {"ludwig_version": "0.18.13"}),
        ({"type": "stacked_cnn", "use_bias": False}, "text", {"ludwig_version": "0.18.14"}),
        ({"type": "stacked_cnn", "use_bias": False}, "text", {}),
    ]:
        assert upgrade(encoder, feature_type, **version) == encoder


@pytest.mark.parametrize(
    "encoder_class,encoder,saved_filter_sizes",
    [
        (ParallelCNN, {"type": "parallel_cnn"}, [2, 3, 4, 5]),
        (StackedCNN, {"type": "stacked_cnn"}, [7, 7, 3, 3, 3, 3]),
        (StackedCNN, {"type": "stacked_cnn", "num_conv_layers": 2}, [7, 7, 3, 3, 3, 3]),
        (StackedParallelCNN, {"type": "stacked_parallel_cnn", "num_stacked_layers": 2}, [2, 3, 4, 5] * 3),
        (StackedCNNRNN, {"type": "cnnrnn"}, [5, 5]),
        (StackedCNNRNN, {"type": "cnnrnn", "num_conv_layers": 2}, [7, 7, 3, 3, 3, 3]),
    ],
)
def test_saved_cnn_encoders_without_bias_keep_their_convolutions(
    encoder_class: type, encoder: dict, saved_filter_sizes: list[int]
):
    """The 0.18.14 upgrades together build the convolutions of the saved weights, which have a bias.

    Before 0.18.14, the convolutions of these encoders ignored both the number of layers and `use_bias`.
    """
    saved_config = {
        "input_features": [{"name": "x", "type": "text", "encoder": {**encoder, "use_bias": False}}],
        "ludwig_version": "0.18.13",
    }
    upgraded = config_transformation_registry.update_config(saved_config, "0.18.13", "0.18.14")
    parameters = {name: value for name, value in upgraded["input_features"][0]["encoder"].items() if name != "type"}
    upgraded_encoder = encoder_class(vocab=list("abcd"), max_sequence_length=32, **parameters)

    conv_layers = [layer for layer in upgraded_encoder.modules() if isinstance(layer, torch.nn.Conv1d)]
    assert [layer.kernel_size for layer in conv_layers] == [(size,) for size in saved_filter_sizes]
    assert all(layer.bias is not None for layer in conv_layers)
    # The other layers keep having no bias (the encoder with a recurrent stack has no fully connected layers).
    linear_layers = [layer for layer in upgraded_encoder.modules() if isinstance(layer, torch.nn.Linear)]
    assert all(layer.bias is None for layer in linear_layers)
    assert linear_layers or encoder_class is StackedCNNRNN


def test_saved_patchtst_encoders_keep_their_patches():
    def upgrade(**version):
        encoder = {"type": "patchtst", "d_model": 16, "num_heads": 2, "num_layers": 1}
        config = {"input_features": [{"name": "x", "type": "timeseries", "encoder": encoder}], **version}
        config = config_transformation_registry.update_config(config, "0.18.17", "0.18.18")
        parameters = {name: value for name, value in config["input_features"][0]["encoder"].items() if name != "type"}
        return PatchTSTEncoder(max_sequence_length=30, **parameters)

    # The saved weights have a position for each of the 2 patches that fit 30 values.
    assert upgrade(ludwig_version="0.18.17").pos_embed.shape == (1, 2, 16)
    for version in ({}, {"ludwig_version": "0.18.18"}):
        assert upgrade(**version).pos_embed.shape == (1, 3, 16)


def test_saved_h3_rnn_encoders_keep_their_sequences():
    def upgrade(encoder, feature_type="h3", **version):
        config = {
            "input_features": [{"name": "x", "type": feature_type, "encoder": encoder}],
            "defaults": {feature_type: {"encoder": encoder}},
            **version,
        }
        config = _keep_sequences_of_h3_rnn_encoders(copy.deepcopy(config))
        assert config["defaults"][feature_type]["encoder"] == config["input_features"][0]["encoder"]
        return config["input_features"][0]["encoder"]

    for encoder in ({"type": "rnn"}, {"type": "rnn", "reduce_output": "last"}):
        assert upgrade(encoder, ludwig_version="0.18.19") == {"type": "rnn", "reduce_output": None}
        assert upgrade(encoder, "text", ludwig_version="0.18.19") == encoder
        assert upgrade(encoder, ludwig_version="0.18.20") == encoder
        assert upgrade(encoder) == encoder
    assert upgrade({"type": "embed"}, ludwig_version="0.18.19") == {"type": "embed"}

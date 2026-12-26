# Copyright (c) 2023 Predibase, Inc., 2019 Uber Technologies, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import contextlib
import logging
import multiprocessing
import os
import random
import shutil
import sys
import tempfile
import traceback
import uuid


def strtobool(val):
    val = str(val).strip().lower()
    if val in ("y", "yes", "t", "true", "on", "1"):
        return 1
    elif val in ("n", "no", "f", "false", "off", "0"):
        return 0
    else:
        raise ValueError(f"invalid truth value {val!r}")


from typing import Any, TYPE_CHECKING  # noqa: E402

import cloudpickle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from ludwig.api import LudwigModel  # noqa: E402
from ludwig.backend import LocalBackend  # noqa: E402
from ludwig.constants import (  # noqa: E402
    AUDIO,
    BAG,
    BATCH_SIZE,
    BINARY,
    CATEGORY,
    CATEGORY_DISTRIBUTION,
    COLUMN,
    DATE,
    DECODER,
    ENCODER,
    H3,
    IMAGE,
    MODEL_ECD,
    NAME,
    NUMBER,
    PROC_COLUMN,
    SEQUENCE,
    SET,
    SPLIT,
    TEXT,
    TIMESERIES,
    TRAINER,
    TYPE,
    VECTOR,
)
from ludwig.data.dataset_synthesizer import build_synthetic_dataset, DATETIME_FORMATS  # noqa: E402
from ludwig.experiment import experiment_cli  # noqa: E402
from ludwig.features.feature_utils import compute_feature_hash  # noqa: E402
from ludwig.globals import MODEL_FILE_NAME, PREDICTIONS_PARQUET_FILE_NAME  # noqa: E402
from ludwig.schema.decoders.utils import get_decoder_cls  # noqa: E402
from ludwig.schema.encoders.text_encoders import HFEncoderConfig  # noqa: E402
from ludwig.schema.encoders.utils import get_encoder_classes, get_encoder_cls  # noqa: E402
from ludwig.schema.features.utils import get_input_feature_cls, get_output_feature_cls  # noqa: E402
from ludwig.trainers.trainer import Trainer  # noqa: E402
from ludwig.utils import fs_utils  # noqa: E402
from ludwig.utils.data_utils import read_csv, replace_file_extension, use_credentials  # noqa: E402

if TYPE_CHECKING:
    from ludwig.data.dataset.base import Dataset
    from ludwig.schema.model_types.base import ModelConfig

logger = logging.getLogger(__name__)

# Used in sequence-related unit tests (encoders, features) as well as end-to-end integration tests.
# Missing: passthrough encoder.
ENCODERS = ["embed", "rnn", "parallel_cnn", "cnnrnn", "stacked_parallel_cnn", "stacked_cnn", "transformer"]
TEXT_ENCODERS = ENCODERS + ["tf_idf"]

HF_ENCODERS_SHORT = ["distilbert"]

HF_ENCODERS = [name for name, cls in get_encoder_classes(MODEL_ECD, TEXT).items() if issubclass(cls, HFEncoderConfig)]

RAY_BACKEND_CONFIG = {
    "type": "ray",
    "processor": {
        "parallelism": 2,
    },
    "trainer": {
        "use_gpu": False,
        "num_workers": 1,
        "resources_per_worker": {
            "CPU": 0.1,
            "GPU": 0,
        },
    },
}


class LocalTestBackend(LocalBackend):
    @property
    def supports_multiprocessing(self):
        return False


# Simulates running training on a separate node from the driver process
class FakeRemoteBackend(LocalBackend):
    def create_trainer(self, **kwargs) -> "BaseTrainer":
        return FakeRemoteTrainer(**kwargs)

    @property
    def supports_multiprocessing(self):
        return False


class FakeRemoteTrainer(Trainer):
    def train(self, *args, save_path=MODEL_FILE_NAME, **kwargs):
        with tempfile.TemporaryDirectory() as tmpdir:
            return super().train(*args, save_path=tmpdir, **kwargs)


def parse_flag_from_env(key, default=False):
    try:
        value = os.environ[key]
    except KeyError:
        # KEY isn't set, default to `default`.
        _value = default
    else:
        # KEY is set, convert it to True or False.
        try:
            if isinstance(value, bool):
                return 1 if value else 0
            _value = strtobool(value)
        except ValueError:
            # More values are supported, but let's keep the message simple.
            raise ValueError(f"If set, {key} must be yes or no.")
    return _value


_run_private_tests = parse_flag_from_env("RUN_PRIVATE", default=False)


private_test = pytest.mark.skipif(
    not _run_private_tests,
    reason="Skipping: this test is marked private, set RUN_PRIVATE=1 in your environment to run",
)


def private_param(param):
    """Wrap param to mark it as private, meaning it requires credentials to run.

    Private tests are skipped by default. Set the RUN_PRIVATE environment variable to a truth value to run them.
    """
    return pytest.param(
        *param,
        marks=pytest.mark.skipif(
            not _run_private_tests,
            reason="Skipping: this test is marked private, set RUN_PRIVATE=1 in your environment to run",
        ),
    )


def generate_data(
    input_features,
    output_features,
    filename="test_csv.csv",
    num_examples=25,
    nan_percent=0.0,
    with_split=False,
):
    """Helper method to generate synthetic data based on input, output feature specs.

    :param num_examples: number of examples to generate
    :param input_features: schema
    :param output_features: schema
    :param filename: path to the file where data is stored
    :param nan_percent: percent of values in a feature to be NaN
    :param with_split: If True, then new column "split" is created, containing integer values as follows:
        0 -- for training set;
        1 -- for validation set;
        2 -- for test set.

    :return:
    """
    df = generate_data_as_dataframe(input_features, output_features, num_examples, nan_percent, with_split=with_split)
    df.to_csv(filename, index=False)
    return filename


def generate_data_as_dataframe(
    input_features,
    output_features,
    num_examples=25,
    nan_percent=0.0,
    with_split=False,
) -> pd.DataFrame:
    """Helper method to generate synthetic data based on input, output feature specs.

    Args:
        input_features: schema
        output_features: schema
        num_examples: number of examples to generate
        nan_percent: percent of values in a feature to be NaN
        with_split: If True, then new column "split" is created, containing integer values as follows:
            0 -- for training set;
            1 -- for validation set;
            2 -- for test set.

    Returns:
        A pandas DataFrame
    """
    features = with_generation_parameters(input_features + output_features)
    df = build_synthetic_dataset(num_examples, features)
    data = [next(df) for _ in range(num_examples + 1)]

    df = pd.DataFrame(data[1:], columns=data[0])

    # Add "split" column to DataFrame
    if with_split:
        num_val_examples = max(2, int(num_examples * 0.1))
        num_test_examples = max(2, int(num_examples * 0.1))
        num_train_examples = num_examples - num_val_examples - num_test_examples
        df["split"] = [0] * num_train_examples + [1] * num_val_examples + [2] * num_test_examples

    return df


# Data-generation parameters of the dataset synthesizer. Tests pass them to the feature helpers below (e.g.
# `category_feature(decoder={"vocab_size": 2})`), but most encoders and decoders do not accept them and Ludwig warns
# about them, so the helpers keep them in `_generation_parameters_by_feature_name` and remove them from the encoder or
# decoder unless it accepts them. `generate_data` hands them back to the synthesizer, so the same feature dicts serve
# as data spec and as model config.
NESTED_GENERATION_PARAMETERS = ("vocab_size", "max_len", "min_len")
TOP_LEVEL_GENERATION_PARAMETERS = NESTED_GENERATION_PARAMETERS + ("bool2str", "destination_folder")
_generation_parameters_by_feature_name: dict[str, dict[str, Any]] = {}


def generation_parameters(feature: dict) -> dict[str, Any]:
    """Returns the data-generation parameters that a feature helper moved out of `feature`.

    Args:
        feature: a feature built by one of the helpers of this module.

    Returns:
        The generation parameters of the feature, e.g. `{"vocab_size": 2}`; empty if it has none.

    Example:
        >>> feature = category_feature(decoder={"vocab_size": 2})
        >>> generation_parameters(feature)["vocab_size"]
        2
    """
    return _generation_parameters_by_feature_name.get(feature[NAME], {})


def with_generation_parameters(features: list[dict]) -> list[dict]:
    """Returns copies of the features with their data-generation parameters at the top level, for the synthesizer.

    Args:
        features: features built by the helpers of this module, or hand-written feature dicts.

    Returns:
        Shallow copies of the features, extended with the parameters returned by `generation_parameters`.

    Example:
        >>> feature = category_feature(decoder={"vocab_size": 2})
        >>> with_generation_parameters([feature])[0]["vocab_size"]
        2
    """
    return [{**feature, **generation_parameters(feature)} for feature in features]


def _module_parameter_names(feature_type: str, section: str, module_type: str | None) -> set[str] | None:
    """Returns the parameter names accepted by an ECD encoder or decoder, or None if the module is unknown.

    Without a `module_type`, the default encoder or decoder of the feature type is used.
    """
    try:
        if module_type is None:
            get_feature_cls = get_input_feature_cls if section == ENCODER else get_output_feature_cls
            module_type = get_feature_cls(MODEL_ECD, feature_type).model_fields[section].default_factory().type
        get_schema_cls = get_encoder_cls if section == ENCODER else get_decoder_cls
        return set(get_schema_cls(MODEL_ECD, feature_type, module_type).model_fields)
    except (KeyError, ValueError, TypeError, AttributeError):
        return None


def _finalize_feature(feature: dict, overrides: dict, size_defaults: dict | None = None) -> dict:
    """Completes a feature built by one of the helpers below.

    Applies the caller's `overrides`, records the generation parameters in `_generation_parameters_by_feature_name`
    and removes the ones that the encoder or decoder does not accept, adds the `size_defaults` that the encoder or
    decoder accepts (the helpers default to small layers for every module type a test may switch to), and sets the
    column names.

    Args:
        feature: the helper's default feature dict.
        overrides: the keyword arguments passed to the helper; nested dicts update the defaults recursively.
        size_defaults: per section (encoder or decoder), default parameters applied only when the caller did not set
            them and the module accepts them.

    Returns:
        The completed feature dict.
    """
    recursive_update(feature, overrides)

    generation = {}
    for section in (ENCODER, DECODER):
        section_parameters = feature.get(section)
        if not isinstance(section_parameters, dict):
            continue
        supported = _module_parameter_names(feature[TYPE], section, section_parameters.get(TYPE)) or set()
        for parameter in NESTED_GENERATION_PARAMETERS:
            if parameter in section_parameters:
                generation[parameter] = section_parameters[parameter]
                if parameter not in supported:
                    del section_parameters[parameter]
        for parameter, default in (size_defaults or {}).get(section, {}).items():
            if parameter in supported:
                section_parameters.setdefault(parameter, default)
    for parameter in TOP_LEVEL_GENERATION_PARAMETERS:
        if parameter in feature:
            generation[parameter] = feature.pop(parameter)
    _generation_parameters_by_feature_name[feature[NAME]] = generation

    feature[COLUMN] = feature[NAME]
    feature[PROC_COLUMN] = compute_feature_hash(feature)
    return feature


def recursive_update(dictionary, values):
    for k, v in values.items():
        if isinstance(v, dict):
            dictionary[k] = recursive_update(dictionary.get(k, {}), v)
        else:
            dictionary[k] = v
    return dictionary


def random_string(length=5):
    return uuid.uuid4().hex[:length].upper()


def number_feature(normalization=None, **kwargs):
    feature = {
        "name": f"{NUMBER}_{random_string()}",
        "type": NUMBER,
        "preprocessing": {"normalization": normalization},
    }
    return _finalize_feature(feature, kwargs)


def category_feature(output_feature=False, **kwargs):
    if DECODER in kwargs:
        output_feature = True
    feature = {
        "name": f"{CATEGORY}_{random_string()}",
        "type": CATEGORY,
    }
    if output_feature:
        feature.update(
            {
                DECODER: {"type": "classifier", "vocab_size": 10},
            }
        )
    else:
        feature.update(
            {
                ENCODER: {"vocab_size": 10},
            }
        )
    return _finalize_feature(feature, kwargs, size_defaults={ENCODER: {"embedding_size": 5}})


def text_feature(output_feature: bool = False, name: str = None, **kwargs):
    if DECODER in kwargs:
        output_feature = True
    if name is not None:
        feature_name = name
    else:
        feature_name = f"{TEXT}_{random_string()}"
    feature = {
        "name": feature_name,
        "type": TEXT,
    }
    if output_feature:
        feature.update(
            {
                DECODER: {"type": "generator", "vocab_size": 5, "max_len": 7},
            }
        )
    else:
        feature.update(
            {
                ENCODER: {"type": "parallel_cnn", "vocab_size": 5, "min_len": 7, "max_len": 7},
            }
        )
    return _finalize_feature(feature, kwargs, size_defaults={ENCODER: {"embedding_size": 8, "state_size": 8}})


def set_feature(output_feature=False, **kwargs):
    if DECODER in kwargs:
        output_feature = True
    feature = {
        "name": f"{SET}_{random_string()}",
        "type": SET,
    }
    if output_feature:
        feature.update(
            {
                DECODER: {"type": "classifier", "vocab_size": 10, "max_len": 5},
            }
        )
    else:
        feature.update(
            {
                ENCODER: {"type": "embed", "vocab_size": 10, "max_len": 5},
            }
        )
    return _finalize_feature(feature, kwargs, size_defaults={ENCODER: {"embedding_size": 5}})


def sequence_feature(output_feature=False, **kwargs):
    if DECODER in kwargs:
        output_feature = True
    feature = {
        "name": f"{SEQUENCE}_{random_string()}",
        "type": SEQUENCE,
    }
    if output_feature:
        feature.update(
            {
                DECODER: {
                    "type": "generator",
                    "vocab_size": 10,
                    "max_len": 7,
                }
            }
        )
    else:
        feature.update(
            {
                ENCODER: {"type": "embed", "vocab_size": 10, "max_len": 7},
            }
        )
    size_defaults = {"embedding_size": 8, "output_size": 8, "state_size": 8, "num_filters": 8, "hidden_size": 8}
    return _finalize_feature(feature, kwargs, size_defaults={ENCODER: size_defaults})


def image_feature(folder, **kwargs):
    feature = {
        "name": f"{IMAGE}_{random_string()}",
        "type": IMAGE,
        "preprocessing": {"in_memory": True, "height": 12, "width": 12, "num_channels": 3},
        "destination_folder": folder,
    }
    # Image output features have a decoder instead of an encoder.
    if DECODER not in kwargs:
        feature[ENCODER] = {"type": "stacked_cnn"}
    return _finalize_feature(feature, kwargs)


def audio_feature(folder, **kwargs):
    # Default params are intentionally small for fast test execution.
    # With 0.5s audio and window_shift=0.02s → ~23 frames; filter_size=8 fits safely.
    # Tests that need specific preprocessing (e.g. fbank-80, 3s files) pass their own overrides.
    feature = {
        "name": f"{AUDIO}_{random_string()}",
        "type": AUDIO,
        "preprocessing": {
            "type": "fbank",
            "window_length_in_s": 0.04,
            "window_shift_in_s": 0.02,
            "num_filter_bands": 8,
            "audio_file_length_limit_in_s": 0.5,
            "missing_value_strategy": "bfill",
            "in_memory": True,
            "padding_value": 0.0,
            "norm": None,
        },
        ENCODER: {
            "type": "stacked_cnn",
            "should_embed": False,
            "conv_layers": [
                {"filter_size": 8, "pool_size": 2, "num_filters": 8},
            ],
            "output_size": 8,
        },
        "destination_folder": folder,
    }
    return _finalize_feature(feature, kwargs)


def timeseries_feature(**kwargs):
    feature = {
        "name": f"{TIMESERIES}_{random_string()}",
        "type": TIMESERIES,
    }

    output_feature = DECODER in kwargs
    if output_feature:
        feature.update(
            {
                DECODER: {"type": "projector"},
            }
        )
    else:
        feature.update(
            {
                ENCODER: {"type": "parallel_cnn", "max_len": 7},
            }
        )

    return _finalize_feature(feature, kwargs)


def binary_feature(**kwargs):
    feature = {
        "name": f"{BINARY}_{random_string()}",
        "type": BINARY,
    }
    return _finalize_feature(feature, kwargs)


def bag_feature(**kwargs):
    feature = {
        "name": f"{BAG}_{random_string()}",
        "type": BAG,
        ENCODER: {"type": "embed", "max_len": 5, "vocab_size": 10},
    }
    return _finalize_feature(feature, kwargs, size_defaults={ENCODER: {"embedding_size": 5}})


def date_feature(**kwargs):
    feature = {
        "name": f"{DATE}_{random_string()}",
        "type": DATE,
        "preprocessing": {
            "datetime_format": random.choice(list(DATETIME_FORMATS.keys())),
        },
    }
    return _finalize_feature(feature, kwargs)


def h3_feature(**kwargs):
    feature = {
        "name": f"{H3}_{random_string()}",
        "type": H3,
    }
    return _finalize_feature(feature, kwargs)


def vector_feature(**kwargs):
    feature = {
        "name": f"{VECTOR}_{random_string()}",
        "type": VECTOR,
        "preprocessing": {
            "vector_size": 5,
        },
    }
    return _finalize_feature(feature, kwargs)


def category_distribution_feature(**kwargs):
    feature = {
        "name": f"{CATEGORY_DISTRIBUTION}_{random_string()}",
        "type": CATEGORY_DISTRIBUTION,
        "preprocessing": {
            "vocab": ["a", "b", "c"],
        },
        DECODER: {"type": "classifier"},
    }
    return _finalize_feature(feature, kwargs)


def run_experiment(
    input_features=None, output_features=None, config=None, skip_save_processed_input=True, backend=None, **kwargs
):
    """Helper method to avoid code repetition in running an experiment. Deletes the data saved to disk related to
    running an experiment.

    :param input_features: list of input feature dictionaries
    :param output_features: list of output feature dictionaries
    :param config: A dictionary containing the Ludwig model configuration
    :param skip_save_processed_input: (bool, default: `False`) if input
    dataset is provided it is preprocessed and cached by saving an HDF5
    and JSON files to avoid running the preprocessing again. If this
    parameter is `False`, the HDF5 and JSON file are not saved.
    :param backend: (Union[Backend, str]) `Backend` or string name
    **kwargs you may also pass extra parameters to the experiment as keyword
    arguments
    :return: None
    """
    if input_features is None and output_features is None and config is None:
        raise ValueError("Cannot run test experiment without features nor config.")

    if config is None:
        config = {
            "input_features": input_features,
            "output_features": output_features,
            "combiner": {"type": "concat", "output_size": 14},
            TRAINER: {"epochs": 2, BATCH_SIZE: 128},
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        args = {
            "config": config,
            "backend": backend or LocalTestBackend(),
            "skip_save_training_description": True,
            "skip_save_training_statistics": True,
            "skip_save_processed_input": skip_save_processed_input,
            "skip_save_progress": True,
            "skip_save_unprocessed_output": True,
            "skip_save_model": True,
            "skip_save_predictions": True,
            "skip_save_eval_stats": True,
            "skip_collect_predictions": True,
            "skip_collect_overall_stats": True,
            "skip_save_log": True,
            "output_directory": tmpdir,
        }
        args.update(kwargs)

        return experiment_cli(**args)


def generate_output_features_with_dependencies(main_feature, dependencies):
    """Generates multiple output features specifications with dependencies.

    Example usage:
        generate_output_features_with_dependencies('sequence_feature', ['category_feature', 'number_feature'])

    Args:
        main_feature: feature identifier, valid values 'category_feature', 'sequence_feature', 'number_feature'
        dependencies: list of dependencies for 'main_feature', do not li
    """

    output_features = [
        category_feature(decoder={"type": "classifier", "vocab_size": 2}, reduce_input="sum", output_feature=True),
        sequence_feature(decoder={"type": "generator", "vocab_size": 10, "max_len": 5}, output_feature=True),
        number_feature(),
    ]

    # value portion of dictionary is a tuple: (position, feature_name)
    #   position: location of output feature in the above output_features list
    #   feature_name: Ludwig generated feature name
    feature_names = {
        "category_feature": (0, output_features[0]["name"]),
        "sequence_feature": (1, output_features[1]["name"]),
        "number_feature": (2, output_features[2]["name"]),
    }

    # generate list of dependencies with real feature names
    generated_dependencies = [feature_names[feat_name][1] for feat_name in dependencies]

    # specify dependencies for the main_feature
    output_features[feature_names[main_feature][0]]["dependencies"] = generated_dependencies

    return output_features


def generate_output_features_with_dependencies_complex():
    """Generates multiple output features specifications with dependencies."""

    tf = text_feature(decoder={"vocab_size": 4, "max_len": 5, "type": "generator"})
    sf = sequence_feature(decoder={"vocab_size": 4, "max_len": 5, "type": "generator"}, dependencies=[tf["name"]])
    nf = number_feature(dependencies=[tf["name"]])
    vf = vector_feature(dependencies=[sf["name"], nf["name"]])
    set_f = set_feature(decoder={"type": "classifier", "vocab_size": 4}, dependencies=[tf["name"], vf["name"]])
    cf = category_feature(
        decoder={"type": "classifier", "vocab_size": 4}, dependencies=[sf["name"], nf["name"], set_f["name"]]
    )

    # The correct order ids[tf, sf, nf, vf, set_f, cf]
    # shuffling it to test the robustness of the topological sort
    output_features = [nf, tf, set_f, vf, cf, sf]

    return output_features


def _subproc_wrapper(fn, queue, *args, **kwargs):
    fn = cloudpickle.loads(fn)
    try:
        results = fn(*args, **kwargs)
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        results = e
    queue.put(results)


def spawn(fn):
    def wrapped_fn(*args, **kwargs):
        ctx = multiprocessing.get_context("spawn")
        queue = ctx.Queue()

        p = ctx.Process(target=_subproc_wrapper, args=(cloudpickle.dumps(fn), queue, *args), kwargs=kwargs)

        p.start()
        p.join()
        results = queue.get()
        if isinstance(results, Exception):
            raise RuntimeError(
                f"Spawned subprocess raised {type(results).__name__}, check log output above for stack trace."
            )
        return results

    return wrapped_fn


def get_weights(model: torch.nn.Module) -> list[torch.Tensor]:
    return [param.data for param in model.parameters()]


def has_no_grad(
    val: np.ndarray | torch.Tensor | str | list,
):
    """Checks if two values are close to each other."""
    if isinstance(val, list):
        return all(has_no_grad(v) for v in val)
    if isinstance(val, torch.Tensor):
        return not val.requires_grad
    return True


def is_all_close(
    val1: np.ndarray | torch.Tensor | str | list,
    val2: np.ndarray | torch.Tensor | str | list,
    tolerance=1e-4,
):
    """Checks if two values are close to each other."""
    if isinstance(val1, list):
        return all(is_all_close(v1, v2, tolerance) for v1, v2 in zip(val1, val2))
    if isinstance(val1, str):
        return val1 == val2
    if isinstance(val1, torch.Tensor):
        val1 = val1.cpu().detach().numpy()
    if isinstance(val2, torch.Tensor):
        val2 = val2.cpu().detach().numpy()
    return val1.shape == val2.shape and np.allclose(val1, val2, atol=tolerance)


def is_all_tensors_cuda(val: np.ndarray | torch.Tensor | str | list) -> bool:
    if isinstance(val, list):
        return all(is_all_tensors_cuda(v) for v in val)

    if isinstance(val, torch.Tensor):
        return val.is_cuda
    return True


def run_api_experiment(input_features, output_features, data_csv):
    """Helper method to avoid code repetition in running an experiment.

    :param input_features: input schema
    :param output_features: output schema
    :param data_csv: path to data
    :return: None
    """
    config = {
        "input_features": input_features,
        "output_features": output_features,
        "combiner": {"type": "concat", "output_size": 14},
        TRAINER: {"epochs": 2, BATCH_SIZE: 128},
    }

    model = LudwigModel(config)
    output_dir = None

    try:
        # Training with csv
        output_dir = model.train(
            dataset=data_csv, skip_save_processed_input=True, skip_save_progress=True, skip_save_unprocessed_output=True
        ).output_directory
        model.predict(dataset=data_csv)

        model_dir = os.path.join(output_dir, MODEL_FILE_NAME)
        loaded_model = LudwigModel.load(model_dir)

        # Necessary before call to get_weights() to materialize the weights
        loaded_model.predict(dataset=data_csv)

        model_weights = get_weights(model.model)
        loaded_weights = get_weights(loaded_model.model)
        for model_weight, loaded_weight in zip(model_weights, loaded_weights):
            assert torch.allclose(model_weight, loaded_weight)
    finally:
        # Remove results/intermediate data saved to disk
        shutil.rmtree(output_dir, ignore_errors=True)

    try:
        # Training with dataframe
        data_df = read_csv(data_csv)
        output_dir = model.train(
            dataset=data_df, skip_save_processed_input=True, skip_save_progress=True, skip_save_unprocessed_output=True
        ).output_directory
        model.predict(dataset=data_df)
    finally:
        shutil.rmtree(output_dir, ignore_errors=True)


def add_nans_to_df_in_place(df: pd.DataFrame, nan_percent: float):
    """Adds nans to a pandas dataframe in-place."""
    if nan_percent == 0:
        # No-op if nan_percent is 0
        return None
    if nan_percent < 0 or nan_percent > 1:
        raise ValueError("nan_percent must be between 0 and 1")

    num_rows = len(df)
    num_nans_per_col = int(round(nan_percent * num_rows))
    for col in df.columns:
        if col == SPLIT:  # do not add NaNs to the split column
            continue
        if pd.api.types.is_bool_dtype(df[col]):
            # pandas >= 3 refuses to upcast bool columns when assigning NaN, so do it explicitly.
            df[col] = df[col].astype(object)
        col_idx = df.columns.get_loc(col)
        for row_idx in random.sample(range(num_rows), num_nans_per_col):
            df.iloc[row_idx, col_idx] = np.nan
    return None


def read_csv_with_nan(path, nan_percent=0.0):
    """Converts `nan_percent` of samples in each row of the CSV at `path` to NaNs."""
    df = pd.read_csv(path)
    add_nans_to_df_in_place(df, nan_percent)
    return df


def create_data_set_to_use(data_format, raw_data, nan_percent=0.0):
    # helper function for generating training and test data with specified format
    # handles all data formats except for hdf5
    # assumes raw_data is a csv dataset generated by
    # tests.integration_tests.utils.generate_data() function

    # support for writing to a fwf dataset based on this stackoverflow posting:
    # https://stackoverflow.com/questions/16490261/python-pandas-write-dataframe-to-fixed-width-file-to-fwf
    from tabulate import tabulate

    def to_fwf(df: pd.DataFrame, fname: str):
        content = tabulate(df.values.tolist(), list(df.columns), tablefmt="plain")
        open(fname, "w").write(content)

    pd.DataFrame.to_fwf = to_fwf

    dataset_to_use = None

    if data_format == "csv":
        # Replace the original CSV with a CSV with NaNs
        dataset_to_use = raw_data
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_csv(dataset_to_use, index=False)

    elif data_format in {"df", "dict"}:
        dataset_to_use = read_csv_with_nan(raw_data, nan_percent=nan_percent)
        if data_format == "dict":
            dataset_to_use = dataset_to_use.to_dict(orient="list")

    elif data_format == "excel":
        dataset_to_use = replace_file_extension(raw_data, "xlsx")
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_excel(dataset_to_use, index=False)

    elif data_format == "excel_xls":
        dataset_to_use = replace_file_extension(raw_data, "xls")
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_excel(dataset_to_use, index=False)

    elif data_format == "feather":
        dataset_to_use = replace_file_extension(raw_data, "feather")
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_feather(dataset_to_use)

    elif data_format == "fwf":
        dataset_to_use = replace_file_extension(raw_data, "fwf")
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_fwf(dataset_to_use)

    elif data_format == "html":
        dataset_to_use = replace_file_extension(raw_data, "html")
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_html(dataset_to_use, index=False)

    elif data_format == "json":
        dataset_to_use = replace_file_extension(raw_data, "json")
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_json(dataset_to_use, orient="records")

    elif data_format == "jsonl":
        dataset_to_use = replace_file_extension(raw_data, "jsonl")
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_json(dataset_to_use, orient="records", lines=True)

    elif data_format == "parquet":
        dataset_to_use = replace_file_extension(raw_data, "parquet")
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_parquet(dataset_to_use, index=False)

    elif data_format == "pickle":
        dataset_to_use = replace_file_extension(raw_data, "pickle")
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_pickle(dataset_to_use)

    elif data_format == "stata":
        dataset_to_use = replace_file_extension(raw_data, "stata")
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_stata(dataset_to_use)

    elif data_format == "tsv":
        dataset_to_use = replace_file_extension(raw_data, "tsv")
        read_csv_with_nan(raw_data, nan_percent=nan_percent).to_csv(dataset_to_use, sep="\t", index=False)

    elif data_format == "pandas+numpy_images":
        df = read_csv_with_nan(raw_data, nan_percent=nan_percent)
        processed_df_rows = []
        for _, row in df.iterrows():
            processed_df_row = {}
            for feature_name, raw_feature in row.items():
                if "image" in feature_name and not (isinstance(raw_feature, float) and np.isnan(raw_feature)):
                    feature = np.array(Image.open(raw_feature))
                else:
                    feature = raw_feature
                processed_df_row[feature_name] = feature
            processed_df_rows.append(processed_df_row)
        dataset_to_use = pd.DataFrame(processed_df_rows)

    else:
        ValueError(f"'{data_format}' is an unrecognized data format")

    return dataset_to_use


def augment_dataset_with_none(
    df: pd.DataFrame, first_row_none: bool = False, last_row_none: bool = False, nan_cols: list | None = None
) -> pd.DataFrame:
    """Optionally sets the first and last rows of nan_cols of the given dataframe to nan.

    :param df: dataframe containg input features/output features
    :type df: pd.DataFrame
    :param first_row_none: indicates whether to set the first rowin the dataframe to np.nan
    :type first_row_none: bool
    :param last_row_none: indicates whether to set the last row in the dataframe to np.nan
    :type last_row_none: bool
    :param nan_cols: a list of columns in the dataframe to explicitly set the first or last rows to np.nan
    :type nan_cols: list
    """
    nan_cols = nan_cols if nan_cols is not None else []

    if first_row_none:
        for col in nan_cols:
            df.iloc[0, df.columns.get_loc(col)] = np.nan
    if last_row_none:
        for col in nan_cols:
            df.iloc[-1, df.columns.get_loc(col)] = np.nan
    return df


def train_with_backend(
    backend,
    config,
    dataset=None,
    training_set=None,
    validation_set=None,
    test_set=None,
    predict=True,
    evaluate=True,
    callbacks=None,
    skip_save_processed_input=True,
    skip_save_predictions=True,
    required_metrics=None,
):
    model = LudwigModel(config, backend=backend, callbacks=callbacks)
    with tempfile.TemporaryDirectory() as output_directory:
        model.train(
            dataset=dataset,
            training_set=training_set,
            validation_set=validation_set,
            test_set=test_set,
            skip_save_processed_input=skip_save_processed_input,
            skip_save_progress=True,
            skip_save_unprocessed_output=True,
            skip_save_log=True,
            output_directory=output_directory,
        )

        if dataset is None:
            dataset = training_set

        if predict:
            preds, _ = model.predict(
                dataset=dataset, skip_save_predictions=skip_save_predictions, output_directory=output_directory
            )
            assert preds is not None

            if not skip_save_predictions:
                read_preds = model.backend.df_engine.read_predictions(
                    os.path.join(output_directory, PREDICTIONS_PARQUET_FILE_NAME)
                )
                # call compute to ensure preds materialize correctly
                read_preds = read_preds.compute()
                assert read_preds is not None

        if evaluate:
            eval_stats, eval_preds, _ = model.evaluate(
                dataset=dataset, collect_overall_stats=False, collect_predictions=True
            )
            assert eval_preds is not None
            assert_all_required_metrics_exist(eval_stats, required_metrics)

            # Test that eval_stats are approx equal when using local backend
            with tempfile.TemporaryDirectory() as tmpdir:
                model.save(tmpdir)
                local_model = LudwigModel.load(tmpdir, backend=LocalTestBackend())
                local_eval_stats, _, _ = local_model.evaluate(
                    dataset=dataset, collect_overall_stats=False, collect_predictions=False
                )

                # Filter out metrics that are not being aggregated correctly for now
                # TODO(travis): https://github.com/ludwig-ai/ludwig/issues/1956
                # Filter out next_token_perplexity since it is only relevant for LLMs
                def filter(stats):
                    return {
                        k: {
                            metric_name: value
                            for metric_name, value in v.items()
                            if metric_name
                            not in {
                                "loss",
                                "root_mean_squared_percentage_error",
                                "jaccard",
                                "token_accuracy",
                                "next_token_perplexity",
                            }
                        }
                        for k, v in stats.items()
                    }

                for (feature_name_from_eval, metrics_dict_from_eval), (
                    feature_name_from_local,
                    metrics_dict_from_local,
                ) in zip(filter(eval_stats).items(), filter(local_eval_stats).items()):
                    for (metric_name_from_eval, metric_value_from_eval), (
                        metric_name_from_local,
                        metric_value_from_local,
                    ) in zip(metrics_dict_from_eval.items(), metrics_dict_from_local.items()):
                        assert metric_name_from_eval == metric_name_from_local, (
                            f"Metric mismatch between eval and local. Metrics from eval: "
                            f"{metrics_dict_from_eval.keys()}. Metrics from local: {metrics_dict_from_local.keys()}"
                        )
                        if (
                            metric_value_from_eval == metric_value_from_eval
                            and feature_name_from_eval == feature_name_from_eval
                        ):
                            # Check for equality if the values are non-nans.
                            assert np.isclose(
                                metric_value_from_eval, metric_value_from_local, rtol=1e-03, atol=1e-04
                            ), (
                                f"Metric {metric_name_from_eval} for feature {feature_name_from_eval}: "
                                f"{metric_value_from_eval} != {metric_value_from_local}"
                            )

        return model


def assert_all_required_metrics_exist(
    feature_to_metrics_dict: dict[str, dict[str, Any]], required_metrics: dict[str, set] | None = None
):
    """Checks that all `required_metrics` exist in the dictionary returned during Ludwig model evaluation.

    `feature_to_metrics_dict` is a dict where the feature name is a key and the value is a dictionary of metrics:

        {
            "binary_1234": {
                "accuracy": 0.5,
                "loss": 0.5,
            },
            "numerical_1234": {
                "mean_squared_error": 0.5,
                "loss": 0.5,
            }
        }

    `required_metrics` is a dict where the feature name is a key and the value is a set of metric names:

        {
            "binary_1234": {"accuracy"},
            "numerical_1234": {"mean_squared_error"},
        }

    Args:
        feature_to_metrics_dict: dictionary of output feature to a dictionary of metrics
        required_metrics: optional dictionary of output feature to a set of metrics names. If None, then function
            returns True immediately.
    Returns:
        None. Raises an AssertionError if any required metrics are missing.
    """
    if required_metrics is None:
        return

    for feature_name, metrics_dict in feature_to_metrics_dict.items():
        if feature_name in required_metrics:
            required_metric_names = set(required_metrics[feature_name])
            metric_names = set(metrics_dict.keys())
            assert required_metric_names.issubset(metric_names), (
                f"required metrics {required_metric_names} not in metrics {metric_names} for feature {feature_name}"
            )


def assert_preprocessed_dataset_shape_and_dtype_for_feature(
    feature_name: str,
    preprocessed_dataset: "Dataset",
    config_obj: "ModelConfig",
    expected_dtype: np.dtype,
    expected_shape: tuple,
):
    """Asserts that the preprocessed dataset has the correct shape and dtype for a given feature type.

    Args:
        feature_name: the name of the feature to check
        preprocessed_dataset: the preprocessed dataset
        config_obj: the model config object
        expected_dtype: the expected dtype
        expected_shape: the expected shape
    Returns:
        None.
    Raises:
        AssertionError if the preprocessed dataset does not have the correct shape and dtype for the given feature type.
    """
    if_configs = [if_config for if_config in config_obj.input_features if if_config.name == feature_name]
    # fail fast if given `feature_name`` is not found or is not unique
    if len(if_configs) != 1:
        raise ValueError(f"feature_name {feature_name} found {len(if_configs)} times in config_obj")
    if_config = if_configs[0]

    if_config_proc_column = if_config.proc_column
    for result in [
        preprocessed_dataset.training_set,
        preprocessed_dataset.validation_set,
        preprocessed_dataset.test_set,
    ]:
        result_df = result.to_df()
        result_df_proc_col = result_df[if_config_proc_column]

        # Check that the proc col is of the correct dtype
        result_df_proc_col_dtypes = set(result_df_proc_col.map(lambda x: x.dtype))
        assert all([expected_dtype == dtype for dtype in result_df_proc_col_dtypes]), (
            f"proc dtype should be {expected_dtype}, got the following set of values: {result_df_proc_col_dtypes}"
        )

        # Check that the proc col is of the right dimensions
        result_df_proc_col_shapes = set(result_df_proc_col.map(lambda x: x.shape))
        assert all(expected_shape == shape for shape in result_df_proc_col_shapes), (
            f"proc shape should be {expected_shape}, got the following set of values: {result_df_proc_col_shapes}"
        )


@contextlib.contextmanager
def remote_tmpdir(fs_protocol, bucket):
    if bucket is None:
        with tempfile.TemporaryDirectory() as tmpdir:
            yield f"{fs_protocol}://{tmpdir}"
        return

    prefix = f"tmp_{uuid.uuid4().hex}"
    tmpdir = f"{fs_protocol}://{bucket}/{prefix}"
    try:
        with use_credentials(minio_test_creds()):
            fs_utils.makedirs(f"{fs_protocol}://{bucket}", exist_ok=True)
        yield tmpdir
    finally:
        try:
            with use_credentials(minio_test_creds()):
                fs_utils.delete(tmpdir, recursive=True)
        except Exception as e:
            logger.info(f"failed to delete remote tempdir: {e!s}")


def minio_test_creds():
    return {
        "s3": {
            "client_kwargs": {
                "endpoint_url": os.environ.get("LUDWIG_MINIO_ENDPOINT", "http://localhost:9000"),
                "aws_access_key_id": os.environ.get("LUDWIG_MINIO_ACCESS_KEY", "minio"),
                "aws_secret_access_key": os.environ.get("LUDWIG_MINIO_SECRET_KEY", "minio123"),
            }
        }
    }


def clear_huggingface_cache():
    cache_path = os.environ.get("TRANSFORMERS_CACHE")

    if cache_path is None:
        try:
            from huggingface_hub.constants import HF_HUB_CACHE

            cache_path = HF_HUB_CACHE.rstrip("/")
        except ImportError:
            cache_path = os.path.expanduser("~/.cache/huggingface")
        while not cache_path.endswith("huggingface") and cache_path:
            cache_path = "/".join(cache_path.split("/")[:-1])

    du = shutil.disk_usage(cache_path)

    logger.info(f"Current disk usage {du} ({100 * du.free / du.total}% usage)")

    # only clean up cache if less than 25% of disk space is used.
    if du.free / du.total > 0.25:
        return

    logger.info(
        f"Clearing HuggingFace cache under path: `{cache_path}`. "
        f"Free disk space is {100 * du.free / du.total}% of total disk space."
    )
    for root, dirs, files in os.walk(cache_path):
        for f in files:
            os.unlink(os.path.join(root, f))
        for d in dirs:
            shutil.rmtree(os.path.join(root, d))


def run_test_suite(config, dataset, backend):
    with tempfile.TemporaryDirectory() as tmpdir:
        model = LudwigModel(config, backend=backend)
        output_dir = model.train(dataset=dataset, output_directory=tmpdir).output_directory

        model_dir = os.path.join(output_dir, MODEL_FILE_NAME)
        loaded_model = LudwigModel.load(model_dir, backend=backend)
        loaded_model.predict(dataset=dataset)
        return loaded_model

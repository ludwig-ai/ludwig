#! /usr/bin/env python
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
import argparse
import logging
import sys

import pandas as pd

from ludwig.api import LudwigModel
from ludwig.backend import ALL_BACKENDS, Backend, initialize_backend
from ludwig.callbacks import Callback
from ludwig.constants import AUDIO, IMAGE, NAME, TYPE
from ludwig.contrib import add_contrib_callback_args
from ludwig.data.dataset.pandas import PandasDataset
from ludwig.data.lazy_utils import find_undecodable_files, is_lazy_column
from ludwig.globals import LUDWIG_VERSION
from ludwig.utils.data_utils import load_yaml, parse_yaml
from ludwig.utils.defaults import default_random_seed
from ludwig.utils.print_utils import get_logging_level_registry, print_ludwig

logger = logging.getLogger(__name__)


class UndecodableDataError(ValueError):
    """Raised when the data check finds image or audio files that cannot be decoded."""


def check_media_files(datasets: dict[str, PandasDataset | None]) -> None:
    """Decode all image and audio files that training would decode lazily, and report all that fail at once.

    Args:
        datasets: Split name -> preprocessed split, or None if there is no such split.

    Raises:
        UndecodableDataError: If any file cannot be read or decoded. The message lists all of them.

    Example:
        >>> preprocessed = model.preprocess(dataset="data.csv")  # doctest: +SKIP
        >>> check_media_files({"training": preprocessed.training_set})  # doctest: +SKIP
    """
    failures = []
    num_checked = 0
    eager_features = set()
    for split_name, dataset in datasets.items():
        if dataset is None:
            continue
        for proc_column, feature in dataset.features.items():
            if feature[TYPE] not in {AUDIO, IMAGE}:
                continue
            column = dataset.dataset[proc_column]
            if not is_lazy_column(column):
                eager_features.add(feature[NAME])
                continue
            logger.info(f"Checking {len(column)} files of feature `{feature[NAME]}` in the {split_name} set")
            num_checked += len(column)
            failures += [
                f"{split_name} set, row {file.row}, feature `{feature[NAME]}`: {file.path}: {file.reason}"
                for file in find_undecodable_files(column)
            ]

    if eager_features:
        # Preprocessing has decoded these already, and only their arrays are left.
        logger.warning(
            f"The data check does not cover the features {sorted(eager_features)}, because they are decoded eagerly. "
            "Preprocessing fails if it cannot process one of their files, but replaces unreadable files with a default."
        )
    if failures:
        raise UndecodableDataError(
            f"{len(failures)} of {num_checked} image and audio files cannot be decoded:\n" + "\n".join(failures)
        )
    logger.info(f"Data check passed: decoded {num_checked} image and audio files")


def preprocess_cli(
    preprocessing_config: str | dict | None = None,
    dataset: str | dict | pd.DataFrame = None,
    training_set: str | dict | pd.DataFrame = None,
    validation_set: str | dict | pd.DataFrame = None,
    test_set: str | dict | pd.DataFrame = None,
    training_set_metadata: str | dict | None = None,
    data_format: str | None = None,
    random_seed: int = default_random_seed,
    logging_level: int = logging.INFO,
    callbacks: list[Callback] | None = None,
    backend: Backend | str = None,
    check_data: bool = False,
    **kwargs,
) -> None:
    """Preprocess a dataset and cache the result to disk.

    Args:
        preprocessing_config: In-memory config dict or path to a YAML config
            file. Only preprocessing settings are used; encoder/decoder/
            combiner/training parameters are ignored.
        dataset: Source containing the entire dataset. If it has a split
            column, it will be used for splitting (0: train, 1: validation,
            2: test); otherwise the dataset will be randomly split.
        training_set: Source containing training data.
        validation_set: Source containing validation data.
        test_set: Source containing test data.
        training_set_metadata: Metadata JSON file or loaded metadata dict.
        data_format: Format to interpret data sources. Inferred automatically
            if not specified. Valid values: ``'auto'``, ``'csv'``,
            ``'excel'``, ``'feather'``, ``'fwf'``, ``'hdf5'``,
            ``'html'``, ``'json'``, ``'jsonl'``, ``'parquet'``,
            ``'pickle'``, ``'sas'``, ``'spss'``, ``'stata'``, ``'tsv'``.
        random_seed: Random seed for splits and any other random function.
        logging_level: Log level sent to stderr.
        callbacks: List of ``Callback`` objects providing hooks into the
            Ludwig pipeline.
        backend: Backend or string name of the backend to use.
        check_data: Whether to decode all image and audio files once after
            preprocessing, to find those that training could not use. Not
            supported by the Ray backend.

    Raises:
        ValueError: If `check_data` is set with the Ray backend.
        UndecodableDataError: If `check_data` is set and finds files that
            cannot be decoded.

    Example:
        >>> preprocess_cli("config.yaml", dataset="data.csv", check_data=True)  # doctest: +SKIP
    """
    model = LudwigModel(
        config=preprocessing_config,
        logging_level=logging_level,
        callbacks=callbacks,
        backend=backend,
    )
    if check_data and model.backend.BACKEND_TYPE == "ray":
        raise ValueError("The data check does not support the Ray backend. Run it with `--backend local`.")
    preprocessed = model.preprocess(
        dataset=dataset,
        training_set=training_set,
        validation_set=validation_set,
        test_set=test_set,
        training_set_metadata=training_set_metadata,
        data_format=data_format,
        skip_save_processed_input=False,
        random_seed=random_seed,
    )
    if check_data:
        check_media_files(
            {
                "training": preprocessed.training_set,
                "validation": preprocessed.validation_set,
                "test": preprocessed.test_set,
            }
        )


def cli(sys_argv):
    parser = argparse.ArgumentParser(
        description="This script preprocess a dataset", prog="ludwig preprocess", usage="%(prog)s [options]"
    )

    # ---------------
    # Data parameters
    # ---------------
    parser.add_argument(
        "--dataset",
        help="input data file path. "
        "If it has a split column, it will be used for splitting "
        "(0: train, 1: validation, 2: test), "
        "otherwise the dataset will be randomly split",
    )
    parser.add_argument("--training_set", help="input train data file path")
    parser.add_argument("--validation_set", help="input validation data file path")
    parser.add_argument("--test_set", help="input test data file path")

    parser.add_argument(
        "--training_set_metadata",
        help="input metadata JSON file path. An intermediate preprocessed file "
        "containing the mappings of the input file created "
        "the first time a file is used, in the same directory "
        "with the same name and a .json extension",
    )

    parser.add_argument(
        "--data_format",
        help="format of the input data",
        default="auto",
        choices=[
            "auto",
            "csv",
            "excel",
            "feather",
            "fwf",
            "hdf5",
            "htmltables",
            "json",
            "jsonl",
            "parquet",
            "pickle",
            "sas",
            "spss",
            "stata",
            "tsv",
        ],
    )

    # ----------------
    # Model parameters
    # ----------------
    preprocessing_def = parser.add_mutually_exclusive_group(required=True)
    preprocessing_def.add_argument(
        "-pc",
        "--preprocessing_config",
        dest="preprocessing_config",
        type=load_yaml,
        help="YAML file describing the preprocessing. "
        "Ignores --preprocessing_config."
        "Uses the same format of config, "
        "but ignores encoder specific parameters, "
        "decoder specific parameters, combiner and training parameters",
    )
    preprocessing_def.add_argument(
        "-pcs",
        "--preprocessing_config_str",
        type=parse_yaml,
        help="preproceesing config. "
        "Uses the same format of config, "
        "but ignores encoder specific parameters, "
        "decoder specific parameters, combiner and training parameters",
    )

    # ------------------
    # Runtime parameters
    # ------------------
    parser.add_argument(
        "-rs",
        "--random_seed",
        type=int,
        default=42,
        help="a random seed that is going to be used anywhere there is a call "
        "to a random number generator: data splitting, parameter "
        "initialization and training set shuffling",
    )
    parser.add_argument(
        "-b",
        "--backend",
        help="specifies backend to use for parallel / distributed execution, defaults to local execution",
        choices=ALL_BACKENDS,
    )
    parser.add_argument(
        "--check_data",
        action="store_true",
        help="after preprocessing, decode all image and audio files once and list those that cannot be decoded, "
        "which training would only find when it reaches them. Exits with an error if there are any. "
        "Not supported by the ray backend",
    )
    parser.add_argument(
        "-l",
        "--logging_level",
        default="info",
        help="the level of logging to use",
        choices=["critical", "error", "warning", "info", "debug", "notset"],
    )

    add_contrib_callback_args(parser)
    args = parser.parse_args(sys_argv)

    args.callbacks = args.callbacks or []
    for callback in args.callbacks:
        callback.on_cmdline("preprocess", *sys_argv)

    args.logging_level = get_logging_level_registry()[args.logging_level]
    logging.getLogger("ludwig").setLevel(args.logging_level)
    global logger
    logger = logging.getLogger("ludwig.preprocess")

    args.backend = initialize_backend(args.backend)
    if args.backend.is_coordinator():
        print_ludwig("Preprocess", LUDWIG_VERSION)

    try:
        preprocess_cli(**vars(args))
    except UndecodableDataError as error:
        # The traceback would hide the list of files, which is what the user needs.
        logger.error(error)
        sys.exit(1)


if __name__ == "__main__":
    cli(sys.argv[1:])

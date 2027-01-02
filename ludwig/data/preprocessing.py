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
import contextlib
import json
import logging
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch

from ludwig.api_annotations import DeveloperAPI
from ludwig.backend import Backend, LOCAL_BACKEND
from ludwig.config_validation.preprocessing import check_global_max_sequence_length_fits_prompt_template
from ludwig.constants import (
    ANOMALY,
    BFILL,
    CHECKSUM,
    COLUMN,
    DEFAULTS,
    DROP_ROW,
    ENCODER,
    FFILL,
    FILL_WITH_CONST,
    FILL_WITH_FALSE,
    FILL_WITH_MEAN,
    FILL_WITH_MODE,
    FILL_WITH_TRUE,
    FULL,
    META,
    MIN_DATASET_SPLIT_ROWS,
    MODEL_ECD,
    NAME,
    NUMBER,
    PREPROCESSING,
    PROC_COLUMN,
    SPLIT,
    SRC,
    TEST,
    TEXT,
    TRAINING,
    TRAINING_RANDOM_SEED,
    TYPE,
    VALIDATION,
)
from ludwig.data.cache.manager import DatasetCache
from ludwig.data.cache.types import wrap
from ludwig.data.concatenate_datasets import concatenate_df, concatenate_files, concatenate_splits
from ludwig.data.dataset.base import Dataset
from ludwig.data.prompt import format_input_with_prompt, index_column
from ludwig.data.split import DatetimeSplitter, FORECAST_SPLIT_COL, get_splitter, split_dataset
from ludwig.data.utils import get_input_and_output_features, set_fixed_split
from ludwig.datasets import load_dataset_uris
from ludwig.features.feature_registries import get_base_type_registry
from ludwig.models.embedder import create_embed_batch_size_evaluator, create_embed_transform_fn
from ludwig.schema.encoders.utils import get_encoder_cls
from ludwig.schema.features.preprocessing.anomaly import UNLABELED
from ludwig.schema.model_types.base import ModelConfig
from ludwig.types import FeatureConfigDict, ModelConfigDict, PreprocessingConfigDict, TrainingSetMetadataDict
from ludwig.utils import data_utils, strings_utils
from ludwig.utils.backward_compatibility import upgrade_metadata
from ludwig.utils.data_utils import (
    CACHEABLE_FORMATS,
    CSV_FORMATS,
    DATA_TEST_PARQUET_FP,
    DATA_TRAIN_HDF5_FP,  # legacy, kept for backward compat
    DATA_TRAIN_PARQUET_FP,
    DATA_VALIDATION_PARQUET_FP,
    DATAFRAME_FORMATS,
    DICT_FORMATS,
    EXCEL_FORMATS,
    FEATHER_FORMATS,
    figure_data_format,
    FWF_FORMATS,
    HDF5_FORMATS,
    HTML_FORMATS,
    JSON_FORMATS,
    JSONL_FORMATS,
    ORC_FORMATS,
    override_in_memory_flag,
    PARQUET_FORMATS,
    PICKLE_FORMATS,
    read_csv,
    read_excel,
    read_feather,
    read_fwf,
    read_html,
    read_json,
    read_jsonl,
    read_orc,
    read_parquet,
    read_pickle,
    read_sas,
    read_spss,
    read_stata,
    read_tsv,
    sanitize_column_names,
    SAS_FORMATS,
    SPSS_FORMATS,
    STATA_FORMATS,
    TSV_FORMATS,
)
from ludwig.utils.dataframe_utils import is_dask_series_or_df
from ludwig.utils.defaults import (
    default_prediction_preprocessing_parameters,
    default_random_seed,
    default_training_preprocessing_parameters,
)
from ludwig.utils.fs_utils import file_lock, path_exists
from ludwig.utils.misc_utils import get_from_registry, merge_dict
from ludwig.utils.preference_data import check_preference_columns, get_preference_features, parse_preference_labels
from ludwig.utils.types import DataFrame, Series

# Opt-in to future pandas behavior: fillna/ffill/bfill will no longer silently downcast dtypes.
# This is the default (and the option is deprecated) in pandas >= 3.
if int(pd.__version__.split(".")[0]) < 3:
    pd.set_option("future.no_silent_downcasting", True)

REPARTITIONING_FEATURE_TYPES = {"image", "audio"}

logger = logging.getLogger(__name__)


def _get_config_dict(config: ModelConfig | ModelConfigDict) -> ModelConfigDict:
    """Return a plain config dict from either a ModelConfig or an existing dict.

    When a ModelConfig is provided, serializes it once via to_dict(). When a plain dict is provided, returns it as-is —
    avoids round-tripping through from_dict(), which would re-run JSON schema validation and reject numpy scalar types.
    """
    if isinstance(config, ModelConfig):
        return config.to_dict()
    return config


class DataFormatPreprocessor:
    """Dispatches preprocessing for a single data format.

    Subclasses implement `preprocess_for_training` and `preprocess_for_prediction`.
    `prepare_processed_data` is only needed for cacheable formats (Parquet, HDF5).
    """

    def preprocess_for_training(
        self,
        config,
        features,
        dataset=None,
        training_set=None,
        validation_set=None,
        test_set=None,
        training_set_metadata=None,
        skip_save_processed_input=False,
        preprocessing_params=default_training_preprocessing_parameters,
        backend=LOCAL_BACKEND,
        random_seed=default_random_seed,
        callbacks=None,
    ):
        raise NotImplementedError

    def preprocess_for_prediction(
        self,
        config,
        dataset,
        features,
        preprocessing_params,
        training_set_metadata,
        backend,
        callbacks,
        required_columns=None,
        random_seed=default_random_seed,
    ):
        raise NotImplementedError

    def prepare_processed_data(
        self,
        features,
        dataset=None,
        training_set=None,
        validation_set=None,
        test_set=None,
        training_set_metadata=None,
        skip_save_processed_input=False,
        preprocessing_params=default_training_preprocessing_parameters,
        backend=LOCAL_BACKEND,
        random_seed=default_random_seed,
    ):
        raise NotImplementedError


class FileBasedPreprocessor(DataFormatPreprocessor):
    """Preprocessor for tabular file formats, parameterized by a reader function.

    All tabular file formats (CSV, TSV, JSON, Parquet, etc.) share identical
    training and prediction logic; only the reader function differs. Use this
    class via the `data_format_preprocessor_registry` rather than directly.
    """

    def __init__(self, read_fn: Callable):
        self._read_fn = read_fn

    def preprocess_for_training(
        self,
        config,
        features,
        dataset=None,
        training_set=None,
        validation_set=None,
        test_set=None,
        training_set_metadata=None,
        skip_save_processed_input=False,
        preprocessing_params=default_training_preprocessing_parameters,
        backend=LOCAL_BACKEND,
        random_seed=default_random_seed,
        callbacks=None,
    ):
        return _preprocess_file_for_training(
            config,
            features,
            dataset,
            training_set,
            validation_set,
            test_set,
            read_fn=self._read_fn,
            training_set_metadata=training_set_metadata,
            skip_save_processed_input=skip_save_processed_input,
            preprocessing_params=preprocessing_params,
            backend=backend,
            random_seed=random_seed,
            callbacks=callbacks,
        )

    def preprocess_for_prediction(
        self,
        config,
        dataset,
        features,
        preprocessing_params,
        training_set_metadata,
        backend,
        callbacks,
        required_columns=None,
        random_seed=default_random_seed,
    ):
        dataset_df = self._read_fn(dataset, backend.df_engine.df_lib)
        training_set_metadata[SRC] = dataset
        dataset, training_set_metadata = build_dataset(
            config,
            dataset_df,
            features,
            preprocessing_params,
            mode="prediction",
            required_columns=required_columns,
            random_seed=random_seed,
            metadata=training_set_metadata,
            backend=backend,
            callbacks=callbacks,
        )
        return dataset, training_set_metadata, None


class ParquetPreprocessor(FileBasedPreprocessor):
    """Parquet-specific preprocessor with cache-path bookkeeping in prepare_processed_data."""

    def __init__(self):
        super().__init__(read_parquet)

    def prepare_processed_data(
        self,
        features,
        dataset=None,
        training_set=None,
        validation_set=None,
        test_set=None,
        training_set_metadata=None,
        skip_save_processed_input=False,
        preprocessing_params=default_training_preprocessing_parameters,
        backend=LOCAL_BACKEND,
        random_seed=default_random_seed,
    ):
        test_set = test_set if test_set and path_exists(test_set) else None
        if test_set and isinstance(test_set, str) and DATA_TEST_PARQUET_FP not in training_set_metadata:
            training_set_metadata[DATA_TEST_PARQUET_FP] = test_set

        validation_set = validation_set if validation_set and path_exists(validation_set) else None
        if (
            validation_set
            and isinstance(validation_set, str)
            and DATA_VALIDATION_PARQUET_FP not in training_set_metadata
        ):
            training_set_metadata[DATA_VALIDATION_PARQUET_FP] = validation_set

        if training_set and isinstance(training_set, str) and DATA_TRAIN_PARQUET_FP not in training_set_metadata:
            training_set_metadata[DATA_TRAIN_PARQUET_FP] = training_set
        return training_set, test_set, validation_set, training_set_metadata


class DictPreprocessor(DataFormatPreprocessor):
    def preprocess_for_training(
        self,
        config,
        features,
        dataset=None,
        training_set=None,
        validation_set=None,
        test_set=None,
        training_set_metadata=None,
        skip_save_processed_input=False,
        preprocessing_params=default_training_preprocessing_parameters,
        backend=LOCAL_BACKEND,
        random_seed=default_random_seed,
        callbacks=None,
    ):
        num_overrides = override_in_memory_flag(features, True)
        if num_overrides > 0:
            logger.warning("Using in_memory = False is not supported with {} data format.".format("dict"))

        df_engine = backend.df_engine
        if dataset is not None:
            dataset = df_engine.from_pandas(pd.DataFrame(dataset))
        if training_set is not None:
            training_set = df_engine.from_pandas(pd.DataFrame(training_set))
        if validation_set is not None:
            validation_set = df_engine.from_pandas(pd.DataFrame(validation_set))
        if test_set is not None:
            test_set = df_engine.from_pandas(pd.DataFrame(test_set))

        return _preprocess_df_for_training(
            config,
            features,
            dataset,
            training_set,
            validation_set,
            test_set,
            training_set_metadata=training_set_metadata,
            preprocessing_params=preprocessing_params,
            backend=backend,
            random_seed=random_seed,
        )

    def preprocess_for_prediction(
        self,
        config,
        dataset,
        features,
        preprocessing_params,
        training_set_metadata,
        backend,
        callbacks,
        required_columns=None,
        random_seed=default_random_seed,
    ):
        dataset, training_set_metadata = build_dataset(
            config,
            pd.DataFrame(dataset),
            features,
            preprocessing_params,
            mode="prediction",
            required_columns=required_columns,
            random_seed=random_seed,
            metadata=training_set_metadata,
            backend=backend,
            callbacks=callbacks,
        )
        return dataset, training_set_metadata, None


class DataFramePreprocessor(DataFormatPreprocessor):
    def preprocess_for_training(
        self,
        config,
        features,
        dataset=None,
        training_set=None,
        validation_set=None,
        test_set=None,
        training_set_metadata=None,
        skip_save_processed_input=False,
        preprocessing_params=default_training_preprocessing_parameters,
        backend=LOCAL_BACKEND,
        random_seed=default_random_seed,
        callbacks=None,
    ):
        num_overrides = override_in_memory_flag(features, True)
        if num_overrides > 0:
            logger.warning("Using in_memory = False is not supported with {} data format.".format("dataframe"))

        if isinstance(dataset, pd.DataFrame):
            dataset = backend.df_engine.from_pandas(dataset)

        return _preprocess_df_for_training(
            config,
            features,
            dataset,
            training_set,
            validation_set,
            test_set,
            training_set_metadata=training_set_metadata,
            preprocessing_params=preprocessing_params,
            backend=backend,
            random_seed=random_seed,
            callbacks=callbacks,
        )

    def preprocess_for_prediction(
        self,
        config,
        dataset,
        features,
        preprocessing_params,
        training_set_metadata,
        backend,
        callbacks,
        required_columns=None,
        random_seed=default_random_seed,
    ):
        if isinstance(dataset, pd.DataFrame):
            dataset = backend.df_engine.from_pandas(dataset)

        dataset, training_set_metadata = build_dataset(
            config,
            dataset,
            features,
            preprocessing_params,
            mode="prediction",
            required_columns=required_columns,
            random_seed=random_seed,
            metadata=training_set_metadata,
            backend=backend,
            callbacks=callbacks,
        )
        return dataset, training_set_metadata, None


class HDF5Preprocessor(DataFormatPreprocessor):
    def preprocess_for_training(
        self,
        config,
        features,
        dataset=None,
        training_set=None,
        validation_set=None,
        test_set=None,
        training_set_metadata=None,
        skip_save_processed_input=False,
        preprocessing_params=default_training_preprocessing_parameters,
        backend=LOCAL_BACKEND,
        random_seed=default_random_seed,
        callbacks=None,
    ):
        return self.prepare_processed_data(
            features,
            dataset,
            training_set,
            validation_set,
            test_set,
            training_set_metadata,
            skip_save_processed_input,
            preprocessing_params,
            backend,
            random_seed,
        )

    def preprocess_for_prediction(
        self,
        config,
        dataset,
        features,
        preprocessing_params,
        training_set_metadata,
        backend,
        callbacks,
        required_columns=None,
        random_seed=default_random_seed,
    ):
        hdf5_fp = dataset
        dataset = load_hdf5(dataset, preprocessing_params, backend, split_data=False, shuffle_training=False)
        return dataset, training_set_metadata, hdf5_fp

    def prepare_processed_data(
        self,
        features,
        dataset=None,
        training_set=None,
        validation_set=None,
        test_set=None,
        training_set_metadata=None,
        skip_save_processed_input=False,
        preprocessing_params=default_training_preprocessing_parameters,
        backend=LOCAL_BACKEND,
        random_seed=default_random_seed,
    ):
        if dataset is None and training_set is None:
            raise ValueError("One of `dataset` or `training_set` must be not None")
        not_none_set = dataset if dataset is not None else training_set

        if not training_set_metadata:
            raise ValueError("When providing HDF5 data, training_set_metadata must not be None.")

        logger.info("Using full hdf5 and json")

        if DATA_TRAIN_HDF5_FP not in training_set_metadata:
            logger.warning(
                "data_train_hdf5_fp not present in training_set_metadata. "
                f"Adding it with the current HDF5 file path {not_none_set}"
            )
            training_set_metadata[DATA_TRAIN_HDF5_FP] = not_none_set

        elif training_set_metadata[DATA_TRAIN_HDF5_FP] != not_none_set:
            logger.warning(
                f"data_train_hdf5_fp in training_set_metadata is {training_set_metadata[DATA_TRAIN_HDF5_FP]}, "
                f"different from the current HDF5 file path {not_none_set}. "
                "Replacing it"
            )
            training_set_metadata[DATA_TRAIN_HDF5_FP] = not_none_set

        if dataset is not None:
            training_set, test_set, validation_set = load_hdf5(
                dataset, preprocessing_params, backend, shuffle_training=True
            )

        elif training_set is not None:
            kwargs = {"preprocessing_params": preprocessing_params, "backend": backend, "split_data": False}
            training_set = load_hdf5(training_set, shuffle_training=True, **kwargs)

            if validation_set is not None:
                validation_set = load_hdf5(validation_set, shuffle_training=False, **kwargs)

            if test_set is not None:
                test_set = load_hdf5(test_set, shuffle_training=False, **kwargs)

        return training_set, test_set, validation_set, training_set_metadata


data_format_preprocessor_registry = {
    **dict.fromkeys(DICT_FORMATS, DictPreprocessor()),
    **dict.fromkeys(DATAFRAME_FORMATS, DataFramePreprocessor()),
    **dict.fromkeys(CSV_FORMATS, FileBasedPreprocessor(read_csv)),
    **dict.fromkeys(TSV_FORMATS, FileBasedPreprocessor(read_tsv)),
    **dict.fromkeys(JSON_FORMATS, FileBasedPreprocessor(read_json)),
    **dict.fromkeys(JSONL_FORMATS, FileBasedPreprocessor(read_jsonl)),
    **dict.fromkeys(EXCEL_FORMATS, FileBasedPreprocessor(read_excel)),
    **dict.fromkeys(PARQUET_FORMATS, ParquetPreprocessor()),
    **dict.fromkeys(PICKLE_FORMATS, FileBasedPreprocessor(read_pickle)),
    **dict.fromkeys(FWF_FORMATS, FileBasedPreprocessor(read_fwf)),
    **dict.fromkeys(FEATHER_FORMATS, FileBasedPreprocessor(read_feather)),
    **dict.fromkeys(HTML_FORMATS, FileBasedPreprocessor(read_html)),
    **dict.fromkeys(ORC_FORMATS, FileBasedPreprocessor(read_orc)),
    **dict.fromkeys(SAS_FORMATS, FileBasedPreprocessor(read_sas)),
    **dict.fromkeys(SPSS_FORMATS, FileBasedPreprocessor(read_spss)),
    **dict.fromkeys(STATA_FORMATS, FileBasedPreprocessor(read_stata)),
    **dict.fromkeys(HDF5_FORMATS, HDF5Preprocessor()),
}


def build_dataset(
    config,
    dataset_df,
    features,
    global_preprocessing_parameters,
    mode,
    metadata=None,
    backend=LOCAL_BACKEND,
    random_seed=default_random_seed,
    skip_save_processed_input=False,
    callbacks=None,
    required_columns=None,
):
    """Builds a dataset from a dataframe and a list of features.

    Args:
        config: A dictionary containing the Ludwig model configuration
        dataset_df: Pandas or Dask dataframe
        features: List of features
        global_preprocessing_parameters: Global preprocessing parameters
        mode: One of ['training', 'prediction']
        metadata: Training set metadata if available
        backend: Backend
        random_seed: Random seed
        skip_save_processed_input: Whether to skip saving the processed input
        callbacks: List of callbacks
        required_columns: Rows without a value in one of these columns are dropped, if the dataframe has the column.
            The number of each column is how many values have to follow the one of the row.

    Returns:
        A tuple of (dataset, metadata)
    """

    df_engine = backend.df_engine

    if df_engine.partitioned:
        if any(f["type"] in REPARTITIONING_FEATURE_TYPES for f in features) and dataset_df.npartitions > 1:
            # A globally unique index only matters if you know that there will be a repartition downstream for some
            # particular feature, i.e. for Image and Audio features on a Ray backend.
            # - There is a join operation in `df_like`, and the only way to do the operation is if the partitions across
            #   all feature columns are aligned.
            # - In order to align the partitions, we require a way of matching samples to one another across all
            #   partitions. Therefore, we must reset_index to create a globally unique index.
            # - If the number of partitions is 1, it is *highly likely* the index is globally unique. Auto-assigned
            #   Dask indices in this case are unique, and we pd.concat train, val, and test sets with ignore_index=True
            # If there will NOT be a repartition downstream, then we can skip this step.
            # - In this case, the partitions should remain aligned throughout.
            # - Further, while the indices might not be globally unique, they should be unique within each partition.
            # - These two properties make it possible to do the join op within each partition without a global index.
            logger.warning(
                f"Dataset has {dataset_df.npartitions} partitions and feature types that cause repartitioning. "
                f"Resetting index to ensure globally unique indices."
            )
            dataset_df = df_engine.reset_index(dataset_df)

    dataset_df = df_engine.parallelize(dataset_df)

    # Ensure that column names with non-word characters won't cause problems for downstream operations.
    # NOTE: Must be kept consistent with config sanitization in schema/model_types/base.py.
    dataset_df = sanitize_column_names(dataset_df)

    # Anomaly detection does not need any labels.
    for feature in features:
        if feature[TYPE] == ANOMALY and feature[COLUMN] not in dataset_df.columns:
            level = logging.WARNING if mode == "training" else logging.INFO
            logger.log(level, f"The dataset has no column '{feature[COLUMN]}', so all examples are unlabeled.")
            dataset_df = dataset_df.assign(**{feature[COLUMN]: UNLABELED})

    # For predictions, the parameters are only set if the splits of training have to be reproduced.
    sample_ratio = global_preprocessing_parameters.get("sample_ratio", 1.0)
    sample_size = global_preprocessing_parameters.get("sample_size")
    if sample_ratio < 1.0 or sample_size:
        dataset_df = _get_sampled_dataset_df(dataset_df, df_engine, sample_ratio, sample_size, random_seed)

    # If persisting DataFrames in memory is enabled, we want to do this after
    # each batch of parallel ops in order to avoid redundant computation
    dataset_df = df_engine.persist(dataset_df)

    if mode == "training":
        default_preprocessing_parameters = default_training_preprocessing_parameters
    elif mode == "prediction":
        default_preprocessing_parameters = default_prediction_preprocessing_parameters
    else:
        raise ValueError(f"Invalid mode {mode}")
    global_preprocessing_parameters = merge_dict(default_preprocessing_parameters, global_preprocessing_parameters)

    split_col = None
    if global_preprocessing_parameters["split"]["type"] == "fixed":
        if global_preprocessing_parameters["split"]["column"] in dataset_df.columns:
            split_col = dataset_df[global_preprocessing_parameters["split"]["column"]]
        else:
            logger.warning(
                f"Specified split column {global_preprocessing_parameters['split']['column']} for fixed "
                f"split strategy was not found in dataset."
            )

    if mode == "prediction":
        # A trained model can be evaluated without the preferences, only not for its preference metrics.
        missing_names = {
            feature[NAME]
            for feature in get_preference_features(config)
            if feature[COLUMN] not in dataset_df.columns or feature[NAME] not in (metadata or {})
        }
        features = [feature for feature in features if feature[NAME] not in missing_names]

    # update input features with prompt configs during preprocessing (as opposed to during the model forward pass)
    # so that we can compute metadata and build the dataset correctly.
    logger.debug("handle text features with prompt parameters")
    synthesized_dataset_cols = handle_features_with_prompt_config(
        config, dataset_df, features, split_col=split_col, backend=backend
    )

    if mode == "training":
        check_preference_columns(config, dataset_df.columns)

    # Get all the unique preprocessing features to compute
    feature_configs = []
    feature_hashes = set()
    for feature in features:
        if feature[PROC_COLUMN] not in feature_hashes:
            feature_configs.append(feature)
            feature_hashes.add(feature[PROC_COLUMN])

    dataset_cols = {}
    for feature_config in feature_configs:
        col_name = feature_config[COLUMN]
        dataset_cols[col_name] = (
            synthesized_dataset_cols[col_name] if col_name in synthesized_dataset_cols else dataset_df[col_name]
        )

    parse_preference_labels(config, dataset_cols, backend.df_engine)

    logger.debug("build preprocessing parameters")
    feature_name_to_preprocessing_parameters = build_preprocessing_parameters(
        dataset_cols, feature_configs, global_preprocessing_parameters, backend, metadata=metadata
    )

    # Happens after preprocessing parameters are built, so we can use precomputed fill values.
    logger.debug("handle missing values")

    # In some cases, there can be a (temporary) mismatch between the dtype of the column and the type expected by the
    # preprocessing config (e.g., a categorical feature represented as an int-like column). In particular, Dask
    # may raise an error even when there are no missing values in the column itself.
    #
    # Since we immediately cast all columns in accordance with their expected feature types after filling missing
    # values, we work around the above issue by temporarily treating all columns as object dtype.
    for col_key in dataset_cols:
        dataset_cols[col_key] = dataset_cols[col_key].astype(object)

    for feature_config in feature_configs:
        preprocessing_parameters = feature_name_to_preprocessing_parameters[feature_config[NAME]]
        handle_missing_values(dataset_cols, feature_config, preprocessing_parameters, backend)

    # Happens after missing values are handled to avoid NaN casting issues.
    logger.debug("cast columns")
    cast_columns(dataset_cols, feature_configs, backend)

    for callback in callbacks or []:
        callback.on_build_metadata_start(dataset_df, mode)

    logger.debug("build metadata")
    metadata: TrainingSetMetadataDict = build_metadata(
        config, metadata, feature_name_to_preprocessing_parameters, dataset_cols, feature_configs, backend
    )

    check_global_max_sequence_length_fits_prompt_template(metadata, global_preprocessing_parameters)

    for callback in callbacks or []:
        callback.on_build_metadata_end(dataset_df, mode)

    for callback in callbacks or []:
        callback.on_build_data_start(dataset_df, mode)

    logger.debug("build data")
    from ludwig.data.preprocessing_progress import get_total_partitions, PreprocessingProgressTracker

    use_ray = backend.df_engine.partitioned
    n_active_features = sum(1 for f in feature_configs if PREPROCESSING in metadata.get(f[NAME], {}))
    total_partitions = get_total_partitions(dataset_cols, use_ray) * max(n_active_features, 1)
    progress_tracker = PreprocessingProgressTracker(total_partitions, callbacks or [], use_ray=use_ray)
    progress_tracker.start()
    try:
        proc_cols = build_data(
            dataset_cols, feature_configs, metadata, backend, skip_save_processed_input, progress_tracker
        )

        for callback in callbacks or []:
            callback.on_build_data_end(dataset_df, mode)

        # Get any additional columns needed for splitting downstream, otherwise they will not be
        # included in the preprocessed output.
        split_params = global_preprocessing_parameters.get(SPLIT, {})
        if "type" not in split_params and SPLIT in dataset_df:
            warnings.warn(
                'Detected "split" column in the data, but using default split type '
                '"random". Did you mean to set split type to "fixed"?'
            )

        splitter = get_splitter(**split_params)
        columns_without_missing_values = list(proc_cols)
        if not splitter.accepts_missing_values:
            columns_without_missing_values += [col for col in splitter.required_columns if col in dataset_df]
        for column in splitter.required_columns:
            if column not in dataset_df:
                warnings.warn(
                    f"column: '{column}' is required by the dataset splitter with params: {split_params}, but '{column}' "
                    f"is not present in the `dataset_df` with columns: {dataset_df.columns}. This is acceptable during "
                    "serving setting where dataset splitting is irrelevant. You may see this warning if, for example, the "
                    "model was trained with a configuration that used a stratified split on the target column, but for "
                    "live predictions, a value for the target column is not to be provided."
                )
                continue
            proc_cols[column] = dataset_df[column]

        # TODO pyarrow: this is needed for caching to work with pyarrow. if removed, the following error is raised:
        # "pyarrow.lib.ArrowInvalid: Can only convert 1-dimensional array values". The data is reshaped when loaded
        # by the batcher in the RayDataset class (see _prepare_batch).
        if not skip_save_processed_input and backend.cache.data_format == "parquet":
            for feature in features:
                name = feature[NAME]
                proc_column = feature[PROC_COLUMN]
                reshape = metadata[name].get("reshape")
                if reshape is not None:
                    proc_cols[proc_column] = backend.df_engine.map_objects(
                        proc_cols[proc_column], lambda x: x.reshape(-1)
                    )

        # The split depends on the order of the rows, and joining columns with different rows can change it. To get the
        # splits of training, the rows have to be dropped here, as training does, and not earlier.
        presence_cols = {
            f"{column}_presence": dataset_df[column].dropna().shift(-horizon)
            for column, horizon in (required_columns or {}).items()
            if column in dataset_df.columns
        }

        # Reserve chronological boundaries before removing rows so a shortened dataset cannot move them.
        horizons = _get_columns_of_dropped_rows(features, metadata) if required_columns is None else required_columns
        horizons = {column: horizon for column, horizon in horizons.items() if horizon > 0 and column in dataset_df}
        needs_split = mode == "training" or required_columns is not None
        if horizons and needs_split and isinstance(splitter, DatetimeSplitter) and splitter.column in dataset_df:
            parts = splitter.split(dataset_df[[splitter.column]].dropna(), backend)
            ordered = backend.df_engine.concat(
                [part.assign(**{FORECAST_SPLIT_COL: i}) for i, part in enumerate(parts) if part is not None]
            )
            # Embeddings follow the source row order, even when timestamps are out of order.
            split_col = ordered[FORECAST_SPLIT_COL]
            if not backend.df_engine.partitioned:
                split_col = split_col.reindex(dataset_df.index)
            proc_cols[FORECAST_SPLIT_COL] = split_col
        is_split = split_col is not None and needs_split
        if is_split:
            for column, horizon in horizons.items():
                observations = dataset_cols[column] if column in dataset_cols else dataset_df[column]
                presence_cols[f"{column}_split_presence"] = _get_rows_with_targets_in_split(
                    split_col, observations, horizon
                )
        columns_without_missing_values += list(presence_cols)

        # Implements an outer join of proc_cols
        dataset = backend.df_engine.df_like(dataset_df, {**proc_cols, **presence_cols})

        # At this point, there should be no missing values left in the dataframe, unless
        # the DROP_ROW preprocessing option was selected, in which case we need to drop those
        # rows.
        len_dataset_before_drop_rows = len(dataset)
        dataset = dataset.dropna(subset=columns_without_missing_values).drop(columns=list(presence_cols))
        len_dataset_after_drop_rows = len(dataset)

        if len_dataset_before_drop_rows != len_dataset_after_drop_rows:
            logger.warning(
                f"Dropped a total of {len_dataset_before_drop_rows - len_dataset_after_drop_rows} rows out of "
                f"{len_dataset_before_drop_rows} due to missing values"
            )

        if horizons:
            _warn_about_splits_without_targets(
                dataset, split_col if is_split else None, max(horizons.values()), backend
            )

        # NaNs introduced by outer join change dtype of dataset cols (upcast to float64), so we need to cast them back.
        col_name_to_dtype = {}
        for col_name, col in proc_cols.items():
            # if col is a list of list-like objects, we assume the internal dtype of each col[i] remains unchanged.
            if isinstance(col, list) and isinstance(col[0], (list, np.ndarray, torch.Tensor)):
                continue
            dtype = col.dtype
            # Skip non-numpy extension dtypes (e.g. TensorDtype from Ray, ArrowDtype from PyArrow)
            # as they cannot be used with DataFrame.astype() reliably.
            if not isinstance(dtype, np.dtype):
                continue
            col_name_to_dtype[col_name] = dtype
        dataset = dataset.astype(col_name_to_dtype)

        # Persist the completed dataset with no NaNs.
        # For Dask/Ray: actual partition computation happens here (and during the
        # len() call above).  Keeping the tracker alive through this call ensures
        # all actor.increment.remote() calls baked into the lazy graph are visible
        # before stop() drains the actor queue and fires the final 1.0.
        dataset = backend.df_engine.persist(dataset)
    finally:
        progress_tracker.stop()

    # Remove partitions that are empty after removing NaNs
    dataset = backend.df_engine.remove_empty_partitions(dataset)

    # Embed features with fixed encoders
    dataset = embed_fixed_features(dataset, feature_configs, metadata, backend)

    return dataset, metadata


def _get_rows_with_targets_in_split(split_col: Series, observations: Series, horizon: int) -> Series:
    """Returns a column that is only set in rows whose next `horizon` observations are all in the split of the row.

    Example:
        >>> _get_rows_with_targets_in_split(pd.Series([0, 0, 0, 1, 1]), pd.Series([1, 2, 3, 4, 5]), 1).notna().tolist()
        [True, True, False, True, False]
    """
    split_col = split_col.where(observations.notnull()).dropna().astype(int)
    # Consecutive observations of the same split have the same number.
    blocks = (split_col != split_col.shift()).cumsum()
    return blocks.where(blocks.shift(-horizon) == blocks)


def _warn_about_splits_without_targets(
    dataset: DataFrame, split_col: Series | None, horizon: int, backend: Backend
) -> None:
    """Warns if a split, or a dataset that is not split, has no rows left."""
    if split_col is None:
        empty = ["dataset"] if len(dataset) == 0 else []
    else:
        splits = set(backend.df_engine.compute(split_col.dropna().astype(int).unique()))
        left = set(backend.df_engine.compute(dataset[split_col.name].astype(int).unique()))
        names = {0: "training set", 1: "validation set", 2: "test set"}
        empty = [names.get(split, f"split {split}") for split in sorted(splits - left)]
    for name in empty:
        logger.warning(
            f"The {name} is empty. With a horizon of {horizon}, a row is only used if its next {horizon} values are in "
            f"the same dataset or split, so more than {horizon} rows are needed."
        )


def embed_fixed_features(
    dataset: DataFrame, feature_configs: list[FeatureConfigDict], metadata: TrainingSetMetadataDict, backend: Backend
) -> DataFrame:
    """Transforms every input feature with cacheable encoder embeddings into its encoded form and updates
    metadata."""
    # Encode features in bulk at the end
    features_to_encode = get_features_with_cacheable_fixed_embeddings(feature_configs, metadata)
    if not features_to_encode:
        return dataset

    logger.info(f"Cache encoder embeddings for features: {[f[NAME] for f in features_to_encode]}")
    for feature in features_to_encode:
        # Temporarily set to False to ensure proper encoding
        metadata[feature[NAME]][PREPROCESSING]["cache_encoder_embeddings"] = False

    batch_size = backend.tune_batch_size(create_embed_batch_size_evaluator(features_to_encode, metadata), len(dataset))
    transform_fn = create_embed_transform_fn(features_to_encode, metadata)
    results = backend.batch_transform(dataset, batch_size, transform_fn, name="Caching encoder embeddings")

    for feature in features_to_encode:
        # Set metadata so we know to skip encoding the feature
        metadata[feature[NAME]][PREPROCESSING]["cache_encoder_embeddings"] = True

    return results


def _get_sampled_dataset_df(dataset_df, df_engine, sample_ratio, sample_size, random_seed):
    df_len = len(dataset_df)
    if sample_ratio < 1.0:
        if not df_engine.partitioned and df_len * sample_ratio < 1:
            raise ValueError(
                f"sample_ratio {sample_ratio} is too small for dataset of length {df_len}. "
                f"Please increase sample_ratio or use a larger dataset."
            )

        logger.debug(f"sample {sample_ratio} of data")
        dataset_df = dataset_df.sample(frac=sample_ratio, random_state=random_seed)

    if sample_size:
        if sample_size < df_len:
            # Cannot use 'n' parameter when using dask DataFrames -- only 'frac' is supported
            sample_ratio = sample_size / df_len
            dataset_df = dataset_df.sample(frac=sample_ratio, random_state=random_seed)
        else:
            logger.warning("sample_size is larger than dataset size, ignoring sample_size")

    return dataset_df


def get_features_with_cacheable_fixed_embeddings(
    feature_configs: list[FeatureConfigDict], metadata: TrainingSetMetadataDict
) -> list[FeatureConfigDict]:
    """Returns list of features with `cache_encoder_embeddings=True` set in the preprocessing config."""
    features_to_encode = []
    for feature_config in feature_configs:
        # deal with encoders that have fixed preprocessing
        if ENCODER in feature_config:
            encoder_params = feature_config[ENCODER]
            if TYPE in encoder_params:
                preprocessing = metadata[feature_config[NAME]][PREPROCESSING]
                if preprocessing.get("cache_encoder_embeddings"):
                    # TODO(travis): passing in MODEL_ECD is a hack here that can be removed once we move to using
                    # the config object everywhere in preprocessing. Then we won't need to do the lookup on the
                    # encoder schema at all.
                    encoder_class = get_encoder_cls(MODEL_ECD, feature_config[TYPE], encoder_params[TYPE])
                    encoder = encoder_class.from_dict(encoder_params)
                    if not encoder.can_cache_embeddings():
                        raise ValueError(
                            f"Set `cache_encoder_embeddings=True` for feature {feature_config[NAME]} with "
                            f"encoder {encoder_params[TYPE]}, but encoder embeddings are not static."
                        )

                    # Convert to Ray Datasets, map batches to encode, then convert back to Dask
                    features_to_encode.append(feature_config)

    return features_to_encode


def cast_columns(dataset_cols, features, backend) -> None:
    """Casts columns based on their feature type."""
    for feature in features:
        # todo figure out if additional parameters are needed
        #  for the cast_column function
        try:
            dataset_cols[feature[COLUMN]] = get_from_registry(feature[TYPE], get_base_type_registry()).cast_column(
                dataset_cols[feature[COLUMN]], backend
            )
        except KeyError as e:
            raise KeyError(
                f"Feature name {e} specified in the config was not found in dataset with columns: "
                + f"{list(dataset_cols.keys())}"
            )


def merge_preprocessing(
    feature_config: FeatureConfigDict, global_preprocessing_parameters: PreprocessingConfigDict
) -> FeatureConfigDict:
    if PREPROCESSING not in feature_config:
        return global_preprocessing_parameters[feature_config[TYPE]]

    return merge_dict(global_preprocessing_parameters[feature_config[TYPE]], feature_config[PREPROCESSING])


def build_preprocessing_parameters(
    dataset_cols: dict[str, Series],
    feature_configs: list[FeatureConfigDict],
    global_preprocessing_parameters: PreprocessingConfigDict,
    backend: Backend,
    metadata: TrainingSetMetadataDict | None = None,
) -> PreprocessingConfigDict:
    if metadata is None:
        metadata = {}

    feature_name_to_preprocessing_parameters = {}
    for feature_config in feature_configs:
        feature_name = feature_config[NAME]

        # if metadata already exists, we can use it to get preprocessing parameters
        if feature_name in metadata:
            feature_name_to_preprocessing_parameters[feature_name] = metadata[feature_name][PREPROCESSING]
            continue

        preprocessing_parameters = feature_config[PREPROCESSING]
        missing_value_strategy = preprocessing_parameters["missing_value_strategy"]
        fill_value = precompute_fill_value(
            dataset_cols, feature_config, missing_value_strategy, preprocessing_parameters, backend
        )
        if fill_value is not None:
            preprocessing_parameters.update({"computed_fill_value": fill_value})

        # Handle outlier replacement
        outlier_strategy = preprocessing_parameters.get("outlier_strategy")
        if outlier_strategy is not None:
            if outlier_strategy != missing_value_strategy:
                outlier_fill_value = precompute_fill_value(
                    dataset_cols, feature_config, outlier_strategy, preprocessing_parameters, backend
                )
            else:
                # Use fill value from missing_value_strategy to avoid redundant computation
                outlier_fill_value = fill_value

            if outlier_fill_value is not None:
                preprocessing_parameters.update({"computed_outlier_fill_value": outlier_fill_value})

        feature_name_to_preprocessing_parameters[feature_name] = preprocessing_parameters

    return feature_name_to_preprocessing_parameters


def is_input_feature(feature_config: FeatureConfigDict) -> bool:
    """Utility function to check for the presence of encoder in the feature config to determine if the feature is
    an input feature or output feature."""
    return ENCODER in feature_config


def build_metadata(
    config: ModelConfigDict,
    metadata: TrainingSetMetadataDict,
    feature_name_to_preprocessing_parameters: dict[str, PreprocessingConfigDict],
    dataset_cols: dict[str, Series],
    feature_configs: list[FeatureConfigDict],
    backend: Backend,
) -> TrainingSetMetadataDict:
    for feature_config in feature_configs:
        feature_name = feature_config[NAME]
        if feature_name in metadata:
            continue

        preprocessing_parameters = feature_name_to_preprocessing_parameters[feature_name]

        column = dataset_cols[feature_config[COLUMN]]
        metadata[feature_name] = get_from_registry(feature_config[TYPE], get_base_type_registry()).get_feature_meta(
            config, column, preprocessing_parameters, backend, is_input_feature(feature_config)
        )

        metadata[feature_name][PREPROCESSING] = preprocessing_parameters

    return metadata


def build_data(
    input_cols: DataFrame,
    feature_configs: list[dict],
    training_set_metadata: dict,
    backend: Backend,
    skip_save_processed_input: bool,
    progress_tracker=None,
) -> dict[str, DataFrame]:
    """Preprocesses the input dataframe columns, handles missing values, and potentially adds metadata to
    training_set_metadata.

    Args:
        input_cols: Input dataframe to be processed.
        feature_configs: List of feature configs.
        training_set_metadata: Training set metadata. Additional fields may be added.
        backend: Backend for data processing.
        skip_save_processed_input: (bool) Whether to skip saving the processed input.

    Returns:
        Dictionary of (feature name) -> (processed data).
    """
    # Dask/Ray only: bake a progress increment into every map_partitions call so
    # that remote workers fire actor.increment.remote() when their partition
    # actually executes (during persist(), not during lazy graph construction).
    # We do NOT apply this to pandas/modin: most feature types use map_objects
    # or fillna/bfill rather than map_partitions, so only a small fraction of
    # features would be counted.  pandas increments happen at the feature level
    # below (one per feature, synchronous).
    _orig_map_partitions = backend.df_engine.map_partitions
    if progress_tracker is not None and backend.df_engine.partitioned:
        backend.df_engine.map_partitions = lambda series, map_fn, meta=None: _orig_map_partitions(
            series, map_fn, meta=meta, progress_tracker=progress_tracker
        )

    proc_cols = {}
    try:
        for feature_config in feature_configs:
            # TODO(travis): instead of using raw dictionary, this should be loaded into a proper PreprocessingConfig
            #  object, so we don't need to hackily check for the presence of added keys.
            preprocessing_parameters = training_set_metadata[feature_config[NAME]][PREPROCESSING]

            # Need to run this again here as cast_columns may have introduced new missing values
            handle_missing_values(input_cols, feature_config, preprocessing_parameters, backend)

            # For features that support it, we perform outlier removal here using metadata computed on the full dataset
            handle_outliers(
                input_cols,
                feature_config,
                preprocessing_parameters,
                training_set_metadata[feature_config[NAME]],
                backend,
            )

            get_from_registry(feature_config[TYPE], get_base_type_registry()).add_feature_data(
                feature_config,
                input_cols,
                proc_cols,
                training_set_metadata,
                preprocessing_parameters,
                backend,
                skip_save_processed_input,
            )

            # Pandas/modin: fire progress synchronously after each feature
            # completes.  One increment per feature gives exactly n_active_features
            # ticks with a perfectly accurate denominator.
            if progress_tracker is not None and not backend.df_engine.partitioned:
                progress_tracker.increment()
    finally:
        backend.df_engine.map_partitions = _orig_map_partitions

    return proc_cols


def balance_data(
    dataset_df: DataFrame,
    output_features: list[dict],
    preprocessing_parameters: dict,
    backend: Backend,
    random_seed: int,
):
    """The purpose of this function is to balance the training dataset using either over-sampling or under-
    sampling.

    Args:
        dataset_df: Input dataframe to be over-sampled or under-sampled.
        output_features: List of feature configs.
        preprocessing_parameters: Dictionary of the global preprocessing parameters.
        backend: Backend for data processing.
        random_seed: Integer to seed the random sampling to ensure determinism.

    Returns: An over-sampled or under-sampled training dataset.
    """
    target = output_features[0][PROC_COLUMN]

    if backend.df_engine.partitioned:
        majority_class = backend.df_engine.compute(dataset_df[target].value_counts()).idxmax()
    else:
        majority_class = dataset_df[target].value_counts().idxmax()
    majority_df = dataset_df[dataset_df[target] == majority_class]
    # Not `value_counts().idxmin()`, which is the majority class again when both classes have the same size.
    minority_df = dataset_df[dataset_df[target] != majority_class]
    if len(minority_df) == 0:
        return dataset_df

    if preprocessing_parameters["oversample_minority"]:
        sample_fraction = (len(majority_df) * preprocessing_parameters["oversample_minority"]) / len(minority_df)
        if sample_fraction > 1:
            extra_df = minority_df.sample(frac=sample_fraction - 1, replace=True, random_state=random_seed)
            minority_df = backend.df_engine.concat([minority_df, extra_df])
    elif preprocessing_parameters["undersample_majority"]:
        sample_fraction = int(len(minority_df) / preprocessing_parameters["undersample_majority"]) / len(majority_df)
        sample_fraction = min(sample_fraction, 1.0)
        majority_df = majority_df.sample(frac=sample_fraction, replace=False, random_state=random_seed)

    balanced_df = backend.df_engine.concat([minority_df, majority_df])

    return balanced_df


def precompute_fill_value(
    dataset_cols, feature, missing_value_strategy: str, preprocessing_parameters: PreprocessingConfigDict, backend
):
    """Precomputes the fill value for a feature.

    NOTE: this is called before NaNs are removed from the dataset. Modifications here must handle NaNs gracefully.
    NOTE: this is called before columns are cast. Modifications here must handle dtype conversion gracefully.
    """
    if missing_value_strategy == FILL_WITH_CONST:
        return preprocessing_parameters["fill_value"]
    elif missing_value_strategy == FILL_WITH_MODE:
        # Requires separate handling if Dask since Dask has lazy evaluation
        # Otherwise, dask returns a Dask index structure instead of a value to use as a fill value
        return (
            dataset_cols[feature[COLUMN]].value_counts().index.compute()[0]
            if is_dask_series_or_df(dataset_cols[feature[COLUMN]], backend)
            else dataset_cols[feature[COLUMN]].value_counts().index[0]
        )
    elif missing_value_strategy == FILL_WITH_MEAN:
        if feature[TYPE] != NUMBER:
            raise ValueError(
                f"Filling missing values with mean is supported only for number types, not for type {feature[TYPE]}.",
            )
        return backend.df_engine.compute(dataset_cols[feature[COLUMN]].astype(float).mean())
    elif missing_value_strategy in {FILL_WITH_FALSE, FILL_WITH_TRUE}:
        distinct_values = backend.df_engine.compute(
            dataset_cols[feature[COLUMN]].drop_duplicates().dropna()
        ).values.tolist()
        if len(distinct_values) > 2:
            raise ValueError(
                f"Missing value strategy `{missing_value_strategy}` "
                f"for column {feature[COLUMN]} expects 2 distinct values, "
                f"found: {len(distinct_values)} (ex: {distinct_values[:10]})"
            )

        fill_to_bool_value = {FILL_WITH_FALSE: False, FILL_WITH_TRUE: True}
        bool_needed = fill_to_bool_value[missing_value_strategy]

        # Determine the False label.
        # Distinct values are sorted in reverse to mirror the selection of the default fallback_true_label (in
        # binary_feature.get_feature_meta) for binary columns with unconventional boolean values, "human"/"bot".
        for v in sorted(distinct_values, reverse=True):
            fallback_true_label = (
                preprocessing_parameters["fallback_true_label"]
                # By default, preprocessing_parameters.fallback_true_label is None.
                if preprocessing_parameters["fallback_true_label"]
                else "true"
            )
            if strings_utils.str2bool(v, fallback_true_label) is bool_needed:
                return v
        raise ValueError(
            f"Unable to determine {bool_needed} value for column {feature[COLUMN]} "
            f"with distinct values: {distinct_values}."
        )
    # Otherwise, we cannot precompute the fill value for this dataset
    return None


@DeveloperAPI
def handle_missing_values(dataset_cols, feature, preprocessing_parameters: PreprocessingConfigDict, backend):
    missing_value_strategy = preprocessing_parameters["missing_value_strategy"]
    computed_fill_value = preprocessing_parameters.get("computed_fill_value")
    _handle_missing_values(dataset_cols, feature, missing_value_strategy, computed_fill_value, backend)


@DeveloperAPI
def handle_outliers(dataset_cols, feature, preprocessing_parameters: PreprocessingConfigDict, metadata, backend):
    outlier_strategy = preprocessing_parameters.get("outlier_strategy")
    if outlier_strategy is None:
        return

    outlier_threshold = preprocessing_parameters["outlier_threshold"]
    computed_fill_value = preprocessing_parameters.get("computed_outlier_fill_value")

    # Identify all outliers and set them to NA so they can be removed
    series = dataset_cols[feature[COLUMN]]
    dataset_cols[feature[COLUMN]] = series.mask(
        series.sub(metadata["mean"]).div(metadata["std"]).abs().gt(outlier_threshold)
    )

    _handle_missing_values(dataset_cols, feature, outlier_strategy, computed_fill_value, backend)


def _handle_missing_values(
    dataset_cols, feature, missing_value_strategy: str, computed_fill_value: float | None, backend
):
    if (
        missing_value_strategy in {FILL_WITH_CONST, FILL_WITH_MODE, FILL_WITH_MEAN, FILL_WITH_FALSE, FILL_WITH_TRUE}
        and computed_fill_value is not None
    ):
        column = dataset_cols[feature[COLUMN]]
        if pd.api.types.is_float_dtype(column.dtype):
            # pandas refuses a fill value of another float type, like the float64 mean of a float32 column.
            computed_fill_value = column.dtype.type(computed_fill_value)
        dataset_cols[feature[COLUMN]] = column.fillna(computed_fill_value)
    elif missing_value_strategy in {BFILL, FFILL}:
        if missing_value_strategy == BFILL:
            dataset_cols[feature[COLUMN]] = dataset_cols[feature[COLUMN]].bfill()
        else:
            dataset_cols[feature[COLUMN]] = dataset_cols[feature[COLUMN]].ffill()

        # If the first few rows or last few rows of a dataset is a NaN, it will still be a NaN after ffill or bfill are
        # applied. This causes downstream errors with Dask (https://github.com/ludwig-ai/ludwig/issues/2452)
        # To get around this issue, apply the primary missing value strategy (say bfill) first, and then follow it
        # up with the other missing value strategy (ffill) to ensure all NaNs are filled
        if backend.df_engine.compute(dataset_cols[feature[COLUMN]].isna().sum()) > 0:
            if missing_value_strategy == FFILL:
                dataset_cols[feature[COLUMN]] = dataset_cols[feature[COLUMN]].bfill()
            else:
                dataset_cols[feature[COLUMN]] = dataset_cols[feature[COLUMN]].ffill()
    elif missing_value_strategy == DROP_ROW:
        # Here we only drop from this series, but after preprocessing we'll do a second
        # round of dropping NA values from the entire output dataframe, which will
        # result in the removal of the rows.
        len_before_dropped_rows = len(dataset_cols[feature[COLUMN]])
        dataset_cols[feature[COLUMN]] = dataset_cols[feature[COLUMN]].dropna()
        len_after_dropped_rows = len(dataset_cols[feature[COLUMN]])

        if len_before_dropped_rows != len_after_dropped_rows:
            logger.warning(
                f"DROP_ROW missing value strategy applied. Dropped {len_before_dropped_rows - len_after_dropped_rows} "
                f"samples out of {len_before_dropped_rows} from column {feature[COLUMN]}. The rows containing these "
                f"samples will ultimately be dropped from the dataset."
            )
    else:
        raise ValueError(f"Invalid missing value strategy {missing_value_strategy}")


def handle_features_with_prompt_config(
    config: ModelConfigDict,
    dataset_df: DataFrame,
    features: list[FeatureConfigDict],
    backend: Backend,
    split_col: Series | None = None,
) -> dict[str, Series]:
    """Updates (in-place) dataset columns with prompt configurations containing a non-None task parameter.

    Dataset columns that are updated here are enriched to have prompts as specified by the prompt configuration.

    Args:
        config: Model configuration.
        dataset_df (DataFrame): Input dataset.
        features (List[FeatureConfigDict]): List of feature configurations.
        backend (Backend): Backend whose dataframe engine processes the columns.
        split_col (Optional[Series], optional): Split column. Defaults to None.

    Returns:
        Dict[str, Series]: Modified dataset columns.
    """
    dataset_cols = {}
    input_features, output_features = get_input_and_output_features(features)
    for input_feature_config in input_features:
        prompt_config = _get_prompt_config(config, input_feature_config)
        if prompt_config is None:
            continue

        input_col_name = input_feature_config[COLUMN]
        if prompt_config["retrieval"]["type"] is not None:
            # Ensure that the output features are in the dataset columns saved as part of the index
            # so that they can be retrieved later at lookup time.
            output_feature_col_names = [output_feature_config[COLUMN] for output_feature_config in output_features]
            input_and_output_col_names = set([input_col_name] + output_feature_col_names)
            # Keyed by column like the queries and the template, which read the columns of the dataset.
            input_and_output_cols = {
                feature[COLUMN]: dataset_df[feature[COLUMN]]
                for feature in features
                if feature[COLUMN] in input_and_output_col_names
            }
            retrieval_model, index_name = index_column(
                prompt_config["retrieval"],
                col_name=input_col_name,
                dataset_cols=input_and_output_cols,
                backend=backend,
                split_col=split_col,
            )
            k = prompt_config["retrieval"]["k"]

            # NOTE: after indexing the input column, we update the index_name in the prompt config IN PLACE.
            # This ensures that the preprocessing parameters for this feature have an up-to-date index_name
            # when the training set metadata is saved.
            prompt_config["retrieval"]["index_name"] = index_name
        else:
            retrieval_model = None
            k = -1

        dataset_cols[input_col_name] = format_input_with_prompt(
            input_col_name,
            dataset_df,
            backend,
            prompt_config["task"],
            retrieval_model=retrieval_model,
            k=k,
            template=prompt_config["template"],
            split_col=split_col,
        )

    return dataset_cols


def _get_prompt_config(config: ModelConfigDict, input_feature_config: dict) -> dict:
    if input_feature_config[TYPE] != TEXT:
        # Prompt config is only applied to text features
        return None

    preprocessing = input_feature_config["preprocessing"]
    if _has_prompt_section(preprocessing):
        return preprocessing["prompt"]

    if _has_prompt_section(config):
        return config["prompt"]

    return None


def _has_prompt_section(config: dict) -> bool:
    return "prompt" in config and (config["prompt"]["template"] is not None or config["prompt"]["task"] is not None)


def load_hdf5(hdf5_file_path, preprocessing_params, backend, split_data=True, shuffle_training=False):
    # TODO dask: this needs to work with DataFrames
    logger.info(f"Loading data from: {hdf5_file_path}")

    def shuffle(df):
        return df.sample(frac=1).reset_index(drop=True)

    dataset = data_utils.load_hdf5(hdf5_file_path)
    if not split_data:
        if shuffle_training:
            dataset = shuffle(dataset)
        return dataset

    training_set, validation_set, test_set = split_dataset(dataset, preprocessing_params, backend)

    if shuffle_training:
        training_set = shuffle(training_set)

    return training_set, test_set, validation_set


def _has_same_feature_metadata(
    features: list[FeatureConfigDict], metadata: TrainingSetMetadataDict, cached_metadata: TrainingSetMetadataDict
) -> bool:
    """Whether a cached dataset was preprocessed with the given metadata, as far as that covers the features."""

    def normalize(feature_metadata: dict) -> str:
        # The cached metadata has been through JSON, which changes the types of keys and numbers.
        return json.dumps(json.loads(json.dumps(feature_metadata, cls=data_utils.NumpyEncoder)), sort_keys=True)

    return all(
        normalize(metadata[feature[NAME]]) == normalize(cached_metadata.get(feature[NAME]))
        for feature in features
        if feature[NAME] in metadata
    )


def load_metadata(metadata_file_path: str) -> TrainingSetMetadataDict:
    logger.info(f"Loading metadata from: {metadata_file_path}")
    training_set_metadata = data_utils.load_json(metadata_file_path)
    # TODO(travis): decouple config from training_set_metadata so we don't need to
    #  upgrade it over time.
    training_set_metadata = upgrade_metadata(training_set_metadata)
    return training_set_metadata


def drop_extra_cols(features, dfs):
    retain_cols = list({feature[PROC_COLUMN]: True for feature in features}.keys())
    return tuple(df[retain_cols] if df is not None else df for df in dfs)


def preprocess_for_training(
    config: ModelConfig | ModelConfigDict,
    dataset=None,
    training_set=None,
    validation_set=None,
    test_set=None,
    training_set_metadata=None,
    data_format=None,
    skip_save_processed_input=False,
    preprocessing_params=default_training_preprocessing_parameters,
    backend=LOCAL_BACKEND,
    random_seed=default_random_seed,
    callbacks=None,
) -> tuple[Dataset, Dataset, Dataset, TrainingSetMetadataDict]:
    """Returns training, val and test datasets with training set metadata."""
    config_dict = _get_config_dict(config)

    if dataset is None and training_set is None:
        raise ValueError(
            "No training data provided. Pass either 'dataset' (combined dataset with split column) "
            "or 'training_set' (pre-split training data) to train()."
        )

    # preload ludwig and HF datasets
    dataset, training_set, validation_set, test_set = load_dataset_uris(
        dataset, training_set, validation_set, test_set, backend
    )

    # determine data format if not provided or auto
    if not data_format or data_format == "auto":
        data_format = figure_data_format(dataset, training_set, validation_set, test_set)

    # Wrap dataset into a form we can use to manage within the cache
    dataset = wrap(dataset)
    training_set = wrap(training_set)
    validation_set = wrap(validation_set)
    test_set = wrap(test_set)

    backend.cache.create_directory()
    try:
        lock_path = backend.cache.get_cache_directory(training_set if dataset is None else dataset)
    except (TypeError, ValueError):
        lock_path = None
    with file_lock(lock_path, lock_file=".lock_preprocessing"):
        # if training_set_metadata is a string, assume it's a path to load the json
        training_set_metadata = training_set_metadata or {}
        if training_set_metadata and isinstance(training_set_metadata, str):
            training_set_metadata = load_metadata(training_set_metadata)

        # setup — feature lists extracted from the config dict
        # Preference trainers (DPO, KTO, ORPO) also need a column that is not a feature of the model.
        preference_features = get_preference_features(config_dict)
        features = config_dict["input_features"] + config_dict["output_features"] + preference_features

        # in case data_format is one of the cacheable formats,
        # check if there's a cached hdf5 file with the same name,
        # and in case move on with the hdf5 branch.
        cached = False
        cache = backend.cache.get_dataset_cache(
            config_dict, dataset, training_set, test_set, validation_set, random_seed
        )

        # Unwrap dataset into the form used for preprocessing
        dataset = dataset.unwrap() if dataset is not None else None
        training_set = training_set.unwrap() if training_set is not None else None
        validation_set = validation_set.unwrap() if validation_set is not None else None
        test_set = test_set.unwrap() if test_set is not None else None

        if data_format in CACHEABLE_FORMATS:
            with backend.storage.cache.use_credentials():
                # cache.get() returns valid indicating if the checksum for the current config
                # is equal to that from the cached training set metadata, as well as the paths to the
                # cached training set metadata, training set, validation_set, test set
                cache_results = cache.get()
                if cache_results is not None:
                    valid, *cache_values = cache_results
                    # The checksum does not cover the metadata of a trained model, which its weights depend on.
                    has_other_metadata = not _has_same_feature_metadata(
                        features, training_set_metadata, cache_values[0]
                    )
                    if valid and not has_other_metadata:
                        logger.info(_get_cache_hit_message(cache))
                        training_set_metadata, training_set, test_set, validation_set = cache_values
                        config_dict["data_cache_fp"] = training_set
                        data_format = backend.cache.data_format
                        cached = True
                        dataset = None
                    else:
                        reason = "it was preprocessed with other metadata" if valid else "checksums don't match"
                        logger.info(
                            "Found cached dataset and meta.json with the same filename "
                            f"of the dataset, but {reason}, "
                            "if saving of processed input is not skipped "
                            "they will be overridden"
                        )
                        cache.delete()
                else:
                    logger.info(
                        f"No cached dataset found at {cache.get_cached_obj_path('training')}. "
                        "Preprocessing the dataset."
                    )

        training_set_metadata[CHECKSUM] = cache.checksum
        # Lets `preprocess_for_prediction` select the same splits again.
        training_set_metadata[TRAINING_RANDOM_SEED] = random_seed
        data_format_processor = get_from_registry(data_format, data_format_preprocessor_registry)

        if cached or data_format == "hdf5":
            with backend.storage.cache.use_credentials():
                # Always interpret hdf5 files as preprocessed, even if missing from the cache
                processed = data_format_processor.prepare_processed_data(
                    features,
                    dataset=dataset,
                    training_set=training_set,
                    validation_set=validation_set,
                    test_set=test_set,
                    training_set_metadata=training_set_metadata,
                    skip_save_processed_input=skip_save_processed_input,
                    preprocessing_params=preprocessing_params,
                    backend=backend,
                    random_seed=random_seed,
                )
                training_set, test_set, validation_set, training_set_metadata = processed
        else:
            # The metadata of a trained model has the paths of its own cached dataset, which can be another one, or gone.
            cache_paths = {DATA_TRAIN_HDF5_FP, DATA_TRAIN_PARQUET_FP, DATA_VALIDATION_PARQUET_FP, DATA_TEST_PARQUET_FP}
            training_set_metadata = {k: v for k, v in training_set_metadata.items() if k not in cache_paths}
            processed = data_format_processor.preprocess_for_training(
                config_dict,
                features,
                dataset=dataset,
                training_set=training_set,
                validation_set=validation_set,
                test_set=test_set,
                training_set_metadata=training_set_metadata,
                skip_save_processed_input=skip_save_processed_input,
                preprocessing_params=preprocessing_params,
                backend=backend,
                random_seed=random_seed,
                callbacks=callbacks,
            )
            training_set, test_set, validation_set, training_set_metadata = processed
            processed = (training_set, test_set, validation_set, training_set_metadata)

            # cache the dataset
            if cache.is_usable and backend.cache.can_cache(skip_save_processed_input):
                with backend.storage.cache.use_credentials():
                    logger.debug("cache processed data")
                    processed = cache.put(*processed)
                    # set cached=True to ensure credentials are used correctly below
                    cached = True
            training_set, test_set, validation_set, training_set_metadata = processed

        with backend.storage.cache.use_credentials() if cached else contextlib.nullcontext():
            logger.debug("create training dataset")
            dataset_config_dict = {
                **config_dict,
                "output_features": config_dict["output_features"] + preference_features,
            }
            training_dataset = backend.dataset_manager.create(training_set, dataset_config_dict, training_set_metadata)
            training_set_size = len(training_dataset)
            if training_set_size == 0:
                raise ValueError("Training data is empty following preprocessing.")
            elif training_set_size < MIN_DATASET_SPLIT_ROWS:
                raise ValueError(
                    f"Training dataset has only {training_set_size} rows following preprocessing, need"
                    f" at least {MIN_DATASET_SPLIT_ROWS} to compute metrics."
                )

            validation_dataset = None
            if validation_set is not None:
                logger.debug("create validation dataset")
                validation_dataset = backend.dataset_manager.create(
                    validation_set, dataset_config_dict, training_set_metadata
                )
                validation_set_size = len(validation_dataset)
                if validation_set_size == 0:
                    logger.warning(
                        "Validation set empty. If this is unintentional, please check the preprocessing configuration."
                    )
                    validation_dataset = None
                elif validation_set_size < MIN_DATASET_SPLIT_ROWS:
                    logger.warning(
                        f"Validation set too small to compute metrics. Need at least {MIN_DATASET_SPLIT_ROWS} rows, got"
                        f" {validation_set_size} after preprocessing."
                    )

            test_dataset = None
            if test_set is not None:
                logger.debug("create test dataset")
                test_dataset = backend.dataset_manager.create(test_set, dataset_config_dict, training_set_metadata)
                test_set_size = len(test_dataset)
                if test_set_size == 0:
                    logger.warning(
                        "Test set empty. If this is unintentional, please check the preprocessing configuration."
                    )
                    test_dataset = None
                elif test_set_size < MIN_DATASET_SPLIT_ROWS:
                    logger.warning(
                        f"Test set too small to compute metrics. Need at least {MIN_DATASET_SPLIT_ROWS} rows, got"
                        f" {test_set_size} after preprocessing."
                    )

        return (training_dataset, validation_dataset, test_dataset, training_set_metadata)


def _preprocess_file_for_training(
    config,
    features,
    dataset=None,
    training_set=None,
    validation_set=None,
    test_set=None,
    training_set_metadata=None,
    read_fn=read_csv,
    skip_save_processed_input=False,
    preprocessing_params=default_training_preprocessing_parameters,
    backend=LOCAL_BACKEND,
    random_seed=default_random_seed,
    callbacks=None,
):
    """Method to pre-process csv data.

    Args:
        features: list of all features (input + output).
        dataset: path to the data.
        training_set: training data.
        validation_set: validation data.
        test_set: test data.
        training_set_metadata: train set metadata.
        skip_save_processed_input: if False, the pre-processed data is saved as .hdf5 files in the same location
            as the csv files with the same names.
        preprocessing_params: preprocessing parameters.
        random_seed: random seed.

    Returns:
        training, test, validation datasets, training metadata.
    """
    if dataset:
        # Use data and ignore _train, _validation and _test.
        # Also ignore data and train set metadata needs preprocessing
        logger.info("Using full raw dataset, no hdf5 and json file with the same name have been found")
        logger.info("Building dataset (it may take a while)")

        dataset_df = read_fn(dataset, backend.df_engine.df_lib)
        training_set_metadata[SRC] = dataset

        data, training_set_metadata = build_dataset(
            config,
            dataset_df,
            features,
            preprocessing_params,
            mode="training",
            metadata=training_set_metadata,
            backend=backend,
            random_seed=random_seed,
            skip_save_processed_input=skip_save_processed_input,
            callbacks=callbacks,
        )

    elif training_set:
        # use data_train (including _validation and _test if they are present)
        # and ignore data and train set metadata
        # needs preprocessing
        logger.info("Using training raw csv, no hdf5 and json file with the same name have been found")
        logger.info("Building dataset (it may take a while)")

        concatenated_df = concatenate_files(training_set, validation_set, test_set, read_fn, backend)
        training_set_metadata[SRC] = training_set

        # Data is pre-split.
        preprocessing_params = set_fixed_split(preprocessing_params)

        data, training_set_metadata = build_dataset(
            config,
            concatenated_df,
            features,
            preprocessing_params,
            mode="training",
            metadata=training_set_metadata,
            backend=backend,
            random_seed=random_seed,
            callbacks=callbacks,
        )

    else:
        raise ValueError("either data or data_train have to be not None")

    logger.debug("split train-val-test")
    training_data, validation_data, test_data = drop_extra_cols(
        features, split_dataset(data, preprocessing_params, backend, random_seed)
    )

    if dataset and backend.is_coordinator() and not skip_save_processed_input:
        logger.debug("writing split file")
        splits_df = concatenate_splits(training_data, validation_data, test_data, backend)
        split_fp = backend.cache.get_split_path(dataset)
        try:
            with backend.storage.cache.use_credentials():
                backend.df_engine.to_parquet(splits_df, split_fp, index=True)
        except Exception as e:
            logger.warning(
                f"Encountered error: '{e}' while writing data to parquet during saving preprocessed data. "
                "Skipping saving processed data."
            )

    logger.info("Building dataset: DONE")
    if preprocessing_params["oversample_minority"] or preprocessing_params["undersample_majority"]:
        training_data = balance_data(
            training_data, config["output_features"], preprocessing_params, backend, random_seed
        )

    return training_data, test_data, validation_data, training_set_metadata


def _preprocess_df_for_training(
    config,
    features,
    dataset=None,
    training_set=None,
    validation_set=None,
    test_set=None,
    training_set_metadata=None,
    preprocessing_params=default_training_preprocessing_parameters,
    backend=LOCAL_BACKEND,
    random_seed=default_random_seed,
    callbacks=None,
):
    """Method to pre-process dataframes.

    This doesn't have the option to save the processed data as hdf5 as we don't expect users to do this as the data can
    be processed in memory
    """
    if dataset is not None:
        # needs preprocessing
        logger.info("Using full dataframe")
    elif training_set is not None:
        # needs preprocessing
        logger.info("Using training dataframe")
        dataset = concatenate_df(training_set, validation_set, test_set, backend)

        # Data is pre-split.
        preprocessing_params = set_fixed_split(preprocessing_params)

    logger.info("Building dataset (it may take a while)")

    data, training_set_metadata = build_dataset(
        config,
        dataset,
        features,
        preprocessing_params,
        mode="training",
        metadata=training_set_metadata,
        random_seed=random_seed,
        backend=backend,
        callbacks=callbacks,
    )

    logger.debug("split train-val-test")
    training_set, validation_set, test_set = drop_extra_cols(
        features, split_dataset(data, preprocessing_params, backend, random_seed)
    )

    logger.info("Building dataset: DONE")
    if preprocessing_params["oversample_minority"] or preprocessing_params["undersample_majority"]:
        training_set = balance_data(training_set, config["output_features"], preprocessing_params, backend, random_seed)

    return training_set, test_set, validation_set, training_set_metadata


def preprocess_for_prediction(
    config: ModelConfig | ModelConfigDict,
    dataset,
    training_set_metadata=None,
    data_format=None,
    split=FULL,
    include_outputs=True,
    backend=LOCAL_BACKEND,
    callbacks=None,
):
    """Preprocesses the dataset to parse it into a format that is usable by the Ludwig core.

    Args:
        config: Ludwig ModelConfig (or legacy dict) corresponding to Ludwig Model
        dataset: Dataset to be processed
        training_set_metadata: Train set metadata for the input features
        data_format: Format of the data
        split: The split of dataset to return
        include_outputs: Whether to include outputs
        backend: Type of backend to use for preprocessing
        callbacks: Any callbacks passed in

    Returns:
        Processed dataset along with updated training set metadata
    """
    config_dict = _get_config_dict(config)

    if dataset is None:
        raise ValueError(
            "No dataset provided. Pass 'dataset' as a path, DataFrame, or HuggingFace Dataset to preprocess()."
        )

    if isinstance(dataset, Dataset):
        return dataset, training_set_metadata

    # preload ludwig and HF datasets
    dataset, _, _, _ = load_dataset_uris(dataset, None, None, None, backend)

    # determine data format if not provided or auto
    if not data_format or data_format == "auto":
        data_format = figure_data_format(dataset)

    # manage the in_memory parameter
    if data_format not in HDF5_FORMATS:
        num_overrides = override_in_memory_flag(config_dict["input_features"], True)
        if num_overrides > 0:
            logger.warning(f"Using in_memory = False is not supported with {data_format} data format.")

    preprocessing_params = {}
    config_defaults = config_dict.get(DEFAULTS, {})
    for feature_type in config_defaults:
        preprocessing_params[feature_type] = config_defaults[feature_type].get(PREPROCESSING, {})
    split_params = config_dict.get(PREPROCESSING, {}).get(SPLIT, {})
    # The full dataset is not split, so rows without a value in the column of the splitter must not be dropped. The column
    # of a fixed split is still used, by prompts that retrieve samples.
    needs_split_column = split != FULL or split_params.get("type") == "fixed"
    preprocessing_params[SPLIT] = split_params if needs_split_column else {"type": "random"}
    if split != FULL:
        # Training sampled the dataset before splitting it. Without the same sample, the splits would have other rows, and
        # the test split would contain training rows.
        for parameter in ("sample_ratio", "sample_size"):
            if parameter in config_dict.get(PREPROCESSING, {}):
                preprocessing_params[parameter] = config_dict[PREPROCESSING][parameter]

    preprocessing_params = merge_dict(default_prediction_preprocessing_parameters, preprocessing_params)

    # if training_set_metadata is a string, assume it's a path to load the json
    if training_set_metadata and isinstance(training_set_metadata, str):
        training_set_metadata = load_metadata(training_set_metadata)

    # setup — feature lists extracted from the already-computed config_dict
    output_features = []
    if include_outputs:
        output_features += config_dict["output_features"]
    preference_features = get_preference_features(config_dict)
    features = config_dict["input_features"] + output_features + (preference_features if include_outputs else [])

    # Check the cache for an already preprocessed dataset. This only
    # applies to scenarios where the user wishes to predict on a split
    # of the full dataset, where we preprocess the whole dataset together
    # during training. If the user wishes to predict on the full dataset,
    # it is assumed they are predicting on unseen data. This is done
    # because the cached data is stored in its split form, and would be
    # expensive to recombine, requiring further caching.
    cached = False

    dataset = wrap(dataset)
    # The splits of the dataset have to be those of training: with another seed, the test split has training rows in it.
    # Models trained before the seed was saved fall back to the default one.
    random_seed = (training_set_metadata or {}).get(TRAINING_RANDOM_SEED, default_random_seed)
    cache = backend.cache.get_dataset_cache(config_dict, dataset, random_seed=random_seed)
    dataset = dataset.unwrap()

    training_set = test_set = validation_set = None
    if data_format in CACHEABLE_FORMATS and split != FULL:
        with backend.storage.cache.use_credentials():
            cache_results = cache.get()
            if cache_results is not None:
                valid, *cache_values = cache_results
                if valid:
                    logger.info(_get_cache_hit_message(cache))
                    training_set_metadata, training_set, test_set, validation_set = cache_values
                    config_dict["data_cache_fp"] = training_set
                    data_format = backend.cache.data_format
                    cached = True

    data_format_processor = get_from_registry(data_format, data_format_preprocessor_registry)
    if cached:
        with backend.storage.cache.use_credentials():
            processed = data_format_processor.prepare_processed_data(
                features,
                dataset=dataset,
                training_set=training_set,
                validation_set=validation_set,
                test_set=test_set,
                training_set_metadata=training_set_metadata,
                preprocessing_params=preprocessing_params,
                backend=backend,
            )
            training_set, test_set, validation_set, training_set_metadata = processed
    else:
        processed = data_format_processor.preprocess_for_prediction(
            config_dict,
            dataset,
            features,
            preprocessing_params,
            training_set_metadata,
            backend,
            callbacks,
            # Training dropped the rows without a target before splitting. To get the same splits they have to be
            # dropped here too, even if the targets are not loaded.
            required_columns=None
            if split == FULL
            else _get_columns_of_dropped_rows(
                config_dict["output_features"] + preference_features, training_set_metadata or {}
            ),
            random_seed=random_seed,
        )
        dataset, training_set_metadata, new_cache_fp = processed
        training_set_metadata = training_set_metadata.copy()

        if new_cache_fp:
            training_set_metadata[DATA_TRAIN_PARQUET_FP] = new_cache_fp

        # Without the preferences, the dataset can still be evaluated for the other metrics.
        missing_columns = {f[PROC_COLUMN] for f in preference_features if f[PROC_COLUMN] not in dataset}
        features = [feature for feature in features if feature[PROC_COLUMN] not in missing_columns]
        preference_features = [f for f in preference_features if f[PROC_COLUMN] not in missing_columns]

        if split != FULL:
            logger.debug("split train-val-test")
            training_set, validation_set, test_set = drop_extra_cols(
                features, split_dataset(dataset, preprocessing_params, backend, random_seed)
            )

    if split == TRAINING:
        dataset = training_set
    elif split == VALIDATION:
        dataset = validation_set
    elif split == TEST:
        dataset = test_set

    if dataset is None:
        raise ValueError(f"The {split} split of the dataset is empty after preprocessing.")

    # Build a config dict with only the output features included in this prediction
    prediction_config_dict = {
        **config_dict,
        "output_features": output_features + (preference_features if include_outputs else []),
    }

    # The decoded media only speed up the following epochs of a training. Here they would stay on the disk for nothing.
    training_set_metadata = {
        name: {**metadata, "mode": "lazy"}
        if isinstance(metadata, dict) and metadata.get("mode") == "lazy_cached"
        else metadata
        for name, metadata in training_set_metadata.items()
    }
    with backend.storage.cache.use_credentials() if cached else contextlib.nullcontext():
        dataset = backend.dataset_manager.create(
            dataset,
            prediction_config_dict,
            training_set_metadata,
        )

    return dataset, training_set_metadata


def _get_columns_of_dropped_rows(
    features: list[FeatureConfigDict], metadata: TrainingSetMetadataDict
) -> dict[str, int]:
    """Returns the columns of the features whose rows are dropped if they have no value.

    The number of each column is how many values have to follow in the next rows, for the targets of forecasts.
    """
    columns = {}
    for feature in features:
        preprocessing = feature.get(PREPROCESSING, {})
        if preprocessing.get("missing_value_strategy") == DROP_ROW:
            drops_incomplete_horizons = metadata.get(feature[NAME], {}).get("drops_incomplete_horizons", False)
            horizon = preprocessing["horizon"] if drops_incomplete_horizons else 0
            columns[feature[COLUMN]] = max(horizon, columns.get(feature[COLUMN], 0))
    return columns


def _get_cache_hit_message(cache: DatasetCache) -> str:
    return (
        "Found cached dataset and meta.json with the same filename of the dataset.\n"
        "Using cached values instead of preprocessing the dataset again.\n"
        f"- Cached training set metadata path: {cache.get_cached_obj_path(META)}\n"
        f"- Cached training set path: {cache.get_cached_obj_path(TRAINING)}\n"
        f"- Cached validation set path: {cache.get_cached_obj_path(VALIDATION)}\n"
        f"- Cached test set path: {cache.get_cached_obj_path(TEST)}"
    )

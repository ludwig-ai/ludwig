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
import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch

from ludwig.constants import COLUMN, DROP_ROW, HIDDEN, LOGITS, NAME, PREDICTIONS, PROC_COLUMN, TIMESERIES
from ludwig.features.base_feature import (
    BasePreprocessingModule,
    FeaturePreprocessingMixin,
    OutputFeature,
    PredictModule,
)
from ludwig.features.sequence_feature import SequenceInputFeature
from ludwig.features.vector_feature import _VectorPostprocessing, _VectorPredict
from ludwig.schema.features.timeseries_feature import TimeseriesInputFeatureConfig, TimeseriesOutputFeatureConfig
from ludwig.types import FeatureMetadataDict, ModelConfigDict, PreprocessingConfigDict, TrainingSetMetadataDict
from ludwig.utils.tokenizers import get_tokenizer_from_registry, TORCHSCRIPT_COMPATIBLE_TOKENIZERS
from ludwig.utils.types import PreprocessingInput, Series

if TYPE_CHECKING:
    from ludwig.backend.base import Backend

logger = logging.getLogger(__name__)


def incremental_time_delay_embedding(
    new_value: float | np.ndarray,
    previous_embedding: np.ndarray,
    window_size: int,
    padding_value: float,
) -> np.ndarray:
    """Append a scalar or a one-dimensional prediction chunk and retain the latest window.

    This avoids re-running create_time_delay_embedding over the full window for each prediction.

    Args:
        new_value: The new observation, or the chunk of new observations, to append.
        previous_embedding: The embedding from the previous step.
        window_size: Length of the output embedding, or 0 to keep the length of `previous_embedding` (prewindowed
            rows).
        padding_value: Fill value on the left when the history is shorter than the window.

    Returns:
        The latest window as float32.

    Example:
        >>> incremental_time_delay_embedding(np.array([4.0, 5.0]), np.array([1.0, 2.0, 3.0]), 3, 0.0)
        array([3., 4., 5.], dtype=float32)
    """
    width = window_size or len(previous_embedding)
    window = np.concatenate((previous_embedding, np.atleast_1d(new_value)), dtype=np.float32)
    if len(window) < width:
        return np.pad(window, (width - len(window), 0), constant_values=padding_value)
    return window[len(window) - width :]


def _to_strings(column: Series, backend: "Backend") -> Series:
    """Write lists of values, which JSON requests and Parquet files can have, like the strings of CSV files."""
    return backend.df_engine.map_objects(
        column, lambda x: " ".join(map(str, x)) if isinstance(x, (list, tuple, np.ndarray)) else str(x)
    )


def create_time_delay_embedding(
    series: Series,
    window_size: int,
    horizon: int,
    padding_value: int,
    backend: "Backend",
    marks_padding: bool = False,
) -> Series:
    """Time delay embedding from:

    https://towardsdatascience.com/machine-learning-for-forecasting-transformations-and-feature-extraction-bbbea9de0ac2

    Args:
        series: Column-major timeseries data.
        window_size: Size of the lookback sliding window for timeseries inputs.
        horizon: Size of the forward-looking horizon for timeseries outputs.
        padding_value: Value to pad out the window when there is not enough data around the observation.
        marks_padding: Whether to pad with NaN instead. Missing observations always have the padding value.

    Returns:
        A column of timeseries window arrays in row-major format for training.

    Example:
        >>> from ludwig.backend import LOCAL_BACKEND
        >>> series = pd.Series(["1", "nan", "3"])
        >>> create_time_delay_embedding(series, 2, 0, 0, LOCAL_BACKEND, marks_padding=True).tolist()
        [array([nan,  1.], dtype=float32), array([1., 0.], dtype=float32), array([0., 3.], dtype=float32)]
    """
    # Missing observations are strings, "nan" or the default fill value "", unlike the gaps that the shifts leave.
    series = series.replace("", "nan")

    # Create the list of shifts we want to perform over the series.
    # For backwards looking shifts, we want to include the current element, while for forward looking shifts we do not.
    # Example:
    #   window_size=3, horizon=0 --> shift_offsets=[2, 1, 0]
    #   window_size=0, horizon=2 --> shift_offsets=[-1, -2]
    shift_offsets = list(range(window_size - 1, -(horizon + 1), -1))
    shifts = [series.shift(i) for i in shift_offsets]
    df = backend.df_engine.df_lib.concat(shifts, axis=1)
    df.columns = [f"__tmp_column_{j}" for j in shift_offsets]

    def to_window(row) -> np.ndarray:
        is_padding = np.array([pd.isna(value) for value in row])
        values = [np.nan if is_gap else value for value, is_gap in zip(row, is_padding)]
        window = np.nan_to_num(np.array(values).astype(np.float32), nan=padding_value)
        if marks_padding:
            window[is_padding] = np.nan
        return window

    return backend.df_engine.apply_objects(df, to_window)


class _TimeseriesPreprocessing(BasePreprocessingModule):
    """Torchscript-enabled version of preprocessing done by TimeseriesFeatureMixin.add_feature_data."""

    def __init__(self, metadata: TrainingSetMetadataDict):
        super().__init__()
        if metadata["preprocessing"]["tokenizer"] not in TORCHSCRIPT_COMPATIBLE_TOKENIZERS:
            raise ValueError(
                f"{metadata['preprocessing']['tokenizer']} is not supported by torchscript. Please use "
                f"one of {TORCHSCRIPT_COMPATIBLE_TOKENIZERS}."
            )
        self.tokenizer = get_tokenizer_from_registry(metadata["preprocessing"]["tokenizer"])()
        self.padding = metadata["preprocessing"]["padding"]
        self.padding_value = float(metadata["preprocessing"]["padding_value"])
        self.max_timeseries_length = int(metadata["max_timeseries_length"])
        self.computed_fill_value = metadata["preprocessing"]["computed_fill_value"]
        self.marks_padding = bool(metadata.get("marks_padding", False))

    def _process_str_sequence(self, sequence: list[str], limit: int) -> torch.Tensor:
        float_sequence = [float(s) for s in sequence[:limit]]
        return torch.tensor(float_sequence)

    def _nan_to_fill_value(self, v: torch.Tensor) -> torch.Tensor:
        # A row of only NaN is a missing value, like the string "nan". The padding fills the missing values within a row.
        if v.isnan().all():
            tokenized_fill_value = self.tokenizer(self.computed_fill_value)
            # refines type of sequences from Any to List[str]
            assert torch.jit.isinstance(tokenized_fill_value, list[str])
            return self._process_str_sequence(tokenized_fill_value, self.max_timeseries_length)
        return v

    def _pad(self, rows: list[torch.Tensor], device: torch.device) -> torch.Tensor:
        """Returns the [len(rows), max_timeseries_length] matrix of the first values of each row, padded."""
        timeseries_matrix = torch.full(
            [len(rows), self.max_timeseries_length],
            float("nan") if self.marks_padding else self.padding_value,
            dtype=torch.float32,
            device=device,
        )
        for sample_idx, row in enumerate(rows):
            # Missing values within a row are filled with the padding value, as in build_matrix.
            row = torch.nan_to_num(row[: self.max_timeseries_length], nan=self.padding_value)
            limit = row.shape[0]
            if self.padding == "right":
                timeseries_matrix[sample_idx][:limit] = row
            else:  # if self.padding == 'left
                timeseries_matrix[sample_idx][self.max_timeseries_length - limit :] = row
        return timeseries_matrix

    def forward_list_of_tensors(self, v: list[torch.Tensor]) -> torch.Tensor:
        device = v[0].device if len(v) > 0 else torch.device("cpu")
        return self._pad([self._nan_to_fill_value(v_i).to(device) for v_i in v], device)

    def forward_list_of_strs(self, v: list[str]) -> torch.Tensor:
        v = [self.computed_fill_value if s == "nan" else s for s in v]

        sequences = self.tokenizer(v)
        # refines type of sequences from Any to List[List[str]]
        assert torch.jit.isinstance(sequences, list[list[str]]), "sequences is not a list of lists."

        rows = [self._process_str_sequence(str_sequence, self.max_timeseries_length) for str_sequence in sequences]
        return self._pad(rows, torch.device("cpu"))

    def forward(self, v: PreprocessingInput) -> torch.Tensor:
        """Takes a list of float values and creates a padded torch.Tensor."""
        if torch.jit.isinstance(v, list[torch.Tensor]):
            return self.forward_list_of_tensors(v)
        if torch.jit.isinstance(v, list[str]):
            return self.forward_list_of_strs(v)
        raise ValueError(f"Unsupported input: {v}")


class TimeseriesFeatureMixin(FeaturePreprocessingMixin):
    @staticmethod
    def type():
        return TIMESERIES

    @staticmethod
    def cast_column(column, backend):
        return column

    @staticmethod
    def get_feature_meta(
        config: ModelConfigDict,
        column,
        preprocessing_parameters: PreprocessingConfigDict,
        backend,
        is_input_feature: bool,
    ) -> FeatureMetadataDict:
        # Any number can be an observation, also the padding value, so the padding of inputs is NaN for the model to know
        # it. The metadata of models that were trained before does not have this, and they still have the same inputs.
        padding_metadata = {"marks_padding": True} if is_input_feature else {}

        horizon = preprocessing_parameters.get("horizon", 0)
        window_size = preprocessing_parameters.get("window_size", 0) or horizon
        if window_size > 0:
            # Column-major data
            if horizon > 0 and preprocessing_parameters.get("missing_value_strategy") == DROP_ROW:
                # Models that were trained before do not have this, and their dataset is still split in the same way.
                return {"max_timeseries_length": window_size, "drops_incomplete_horizons": True, **padding_metadata}
            return {"max_timeseries_length": window_size, **padding_metadata}

        column = _to_strings(column, backend)
        tokenizer = get_tokenizer_from_registry(preprocessing_parameters["tokenizer"])()
        max_length = 0
        for timeseries in column:
            processed_line = tokenizer(timeseries)
            max_length = max(max_length, len(processed_line))
        max_length = min(preprocessing_parameters["timeseries_length_limit"], max_length)

        return {"max_timeseries_length": max_length, **padding_metadata}

    @staticmethod
    def build_matrix(timeseries, tokenizer_name, length_limit, padding_value, padding, backend, marks_padding=False):
        tokenizer = get_tokenizer_from_registry(tokenizer_name)()

        ts_vectors = backend.df_engine.map_objects(
            timeseries, lambda ts: np.nan_to_num(np.array(tokenizer(ts)).astype(np.float32), nan=padding_value)
        )

        max_length = backend.df_engine.compute(
            backend.df_engine.map_objects(ts_vectors, len, meta=(ts_vectors.name, int)).max()
        )
        if max_length < length_limit:
            logger.debug(f"max length of {tokenizer_name}: {max_length} < limit: {length_limit}")
        max_length = length_limit

        def pad(vector):
            padded = np.full((max_length,), np.nan if marks_padding else padding_value, dtype=np.float32)
            limit = min(vector.shape[0], max_length)
            if padding == "right":
                padded[:limit] = vector[:limit]
            else:  # if padding == 'left
                padded[max_length - limit :] = vector[:limit]
            return padded

        return backend.df_engine.map_objects(ts_vectors, pad)

    @staticmethod
    def feature_data(column, metadata, preprocessing_parameters: PreprocessingConfigDict, backend):
        padding_value = preprocessing_parameters["padding_value"]
        marks_padding = metadata.get("marks_padding", False)

        window_size = preprocessing_parameters.get("window_size", 0)
        horizon = preprocessing_parameters.get("horizon", 0)
        if window_size > 0 or horizon > 0:
            # Column-major data. Convert the column into the row-major embedding
            embedding = create_time_delay_embedding(
                column, window_size, horizon, padding_value, backend, marks_padding=marks_padding
            )
            if metadata.get("drops_incomplete_horizons", False):
                # The last rows do not have all future observations, and rows without a value are dropped later. Missing
                # observations are strings here, not NaN.
                embedding = embedding.where(~column.shift(-horizon).isna())
            return embedding

        timeseries_data = TimeseriesFeatureMixin.build_matrix(
            column,
            preprocessing_parameters["tokenizer"],
            metadata["max_timeseries_length"],
            padding_value,
            preprocessing_parameters["padding"],
            backend,
            marks_padding=marks_padding,
        )
        return timeseries_data

    @staticmethod
    def add_feature_data(
        feature_config,
        input_df,
        proc_df,
        metadata,
        preprocessing_parameters: PreprocessingConfigDict,
        backend,
        skip_save_processed_input,
    ):
        proc_df[feature_config[PROC_COLUMN]] = TimeseriesFeatureMixin.feature_data(
            _to_strings(input_df[feature_config[COLUMN]], backend),
            metadata[feature_config[NAME]],
            preprocessing_parameters,
            backend,
        )
        return proc_df


class TimeseriesInputFeature(TimeseriesFeatureMixin, SequenceInputFeature):
    def __init__(self, input_feature_config: TimeseriesInputFeatureConfig, encoder_obj=None, **kwargs):
        # add required sequence encoder parameters for time series
        input_feature_config.encoder.embedding_size = 1
        input_feature_config.encoder.should_embed = False

        # SequenceInputFeauture's constructor initializes the encoder.
        super().__init__(input_feature_config, encoder_obj=encoder_obj, **kwargs)
        self.padding_value = input_feature_config.preprocessing.padding_value

    def forward(self, inputs, mask=None):
        """Encodes the time series.

        Args:
            inputs: [batch, sequence], NaN for the padding. The encoders get the padding value there.
            mask: [batch, sequence], False for the padding. The elements that are not NaN by default.
        """
        if not isinstance(inputs, torch.Tensor):
            raise TypeError(f"Timeseries feature forward expects a torch.Tensor, got {type(inputs).__name__}.")
        _valid_dtypes = (torch.float16, torch.float32, torch.float64)
        if inputs.dtype not in _valid_dtypes:
            raise ValueError(f"Timeseries feature inputs dtype must be a float type, got {inputs.dtype}.")
        if len(inputs.shape) != 2:
            raise ValueError(f"Timeseries feature inputs must be 2D, got shape {tuple(inputs.shape)}.")

        inputs_exp = inputs.type(torch.float32)
        is_padding = inputs_exp.isnan()
        if mask is None:
            mask = ~is_padding
        inputs_exp = inputs_exp.masked_fill(is_padding, self.padding_value)
        encoder_output = self.encoder_obj(inputs_exp, mask=mask)

        return encoder_output

    @property
    def input_shape(self) -> torch.Size:
        return self.encoder_obj.input_shape

    @property
    def input_dtype(self):
        return torch.float32

    @staticmethod
    def update_config_with_metadata(feature_config, feature_metadata, *args, **kwargs):
        feature_config.encoder.set_declared_parameters(input_size=feature_metadata["max_timeseries_length"])
        feature_config.encoder.max_sequence_length = feature_metadata["max_timeseries_length"]

    @staticmethod
    def get_schema_cls():
        return TimeseriesInputFeatureConfig

    @staticmethod
    def create_preproc_module(metadata: TrainingSetMetadataDict) -> BasePreprocessingModule:
        return _TimeseriesPreprocessing(metadata)


class TimeseriesOutputFeature(TimeseriesFeatureMixin, OutputFeature):
    def __init__(
        self,
        output_feature_config: TimeseriesOutputFeatureConfig | dict,
        output_features: dict[str, OutputFeature],
        **kwargs,
    ):
        self.horizon = output_feature_config.horizon
        super().__init__(output_feature_config, output_features, **kwargs)
        output_feature_config.decoder.output_size = self.horizon

        self.decoder_obj = self.initialize_decoder(output_feature_config.decoder)
        self._setup_loss()
        self._setup_metrics()

    def logits(self, inputs, **kwargs):  # hidden
        hidden = inputs[HIDDEN]
        return self.decoder_obj(hidden)

    def loss_kwargs(self):
        return self.loss.to_dict()

    def metric_kwargs(self):
        return {"num_outputs": self.output_shape[0]}

    def create_predict_module(self) -> PredictModule:
        return _VectorPredict()

    def get_prediction_set(self):
        return {PREDICTIONS, LOGITS}

    @classmethod
    def get_output_dtype(cls):
        return torch.float32

    @property
    def output_shape(self) -> torch.Size:
        return torch.Size([self.horizon])

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([self.input_size])

    @staticmethod
    def update_config_with_metadata(feature_config, feature_metadata, *args, **kwargs):
        feature_config.horizon = feature_metadata["max_timeseries_length"]

    @staticmethod
    def calculate_overall_stats(predictions, targets, train_set_metadata):
        # no overall stats, just return empty dictionary
        return {}

    def postprocess_predictions(
        self,
        result,
        metadata,
    ):
        predictions_col = f"{self.feature_name}_{PREDICTIONS}"
        if predictions_col in result:
            result[predictions_col] = result[predictions_col].map(lambda pred: pred.tolist())
        return result

    @staticmethod
    def create_postproc_module(metadata: TrainingSetMetadataDict) -> torch.nn.Module:
        return _VectorPostprocessing()

    @staticmethod
    def get_schema_cls():
        return TimeseriesOutputFeatureConfig

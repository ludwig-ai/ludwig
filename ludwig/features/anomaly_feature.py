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
"""Anomaly detection output feature using Deep One-Class Classification methods.

This module provides the AnomalyOutputFeature, which implements three hypersphere-based
anomaly detection objectives:

- Deep SVDD (default): Trains a neural network to map all normal inputs inside a compact
  hypersphere. The squared distance ||z - c||^2 from the encoder output z to the center c
  is the anomaly score. Geometric and interpretable; works well for homogeneous normal data.
  Reference: Ruff et al., "Deep One-Class Classification", ICML 2018.

- Deep SAD: Semi-supervised extension of SVDD. Normal examples are pulled toward c while
  confirmed anomaly examples (target=1) are pushed away. Useful when a small number of
  labeled anomalies are available at training time.
  Reference: Ruff et al., "Deep Semi-Supervised Anomaly Detection", ICLR 2020.

- DROCC: Prevents collapse (all representations mapping to c) by requiring that adversarially perturbed examples are
  farther from c. The paper perturbs the inputs. Ludwig perturbs the combiner output, because inputs can be of any type,
  so this protects the layers of the decoder, but not the encoders and the combiner.
  Reference: Goyal et al., "DROCC: Deep Robust One-Class Classification", ICML 2020.

Multimodal anomaly detection works natively through Ludwig's ECD architecture: add any
combination of input features (text, image, audio, tabular) and the combiner will fuse
them before the anomaly decoder.

Center initialization:
    Before the training, the trainer sets the hypersphere center c to the mean of the decoder inputs of the training set.
"""

import logging
from collections.abc import Callable

import numpy as np
import torch

from ludwig.constants import (
    ANOMALY,
    ANOMALY_SCORE,
    AUTO,
    COLUMN,
    HIDDEN,
    PREDICTIONS,
    PROC_COLUMN,
)
from ludwig.features.base_feature import FeaturePreprocessingMixin, OutputFeature, PredictModule
from ludwig.schema.features.anomaly_feature import AnomalyOutputFeatureConfig
from ludwig.schema.features.loss.loss import DROCCLossConfig
from ludwig.schema.features.preprocessing.anomaly import UNLABELED
from ludwig.types import (
    FeatureConfigDict,
    FeatureMetadataDict,
    FeaturePostProcessingOutputDict,
    ModelConfigDict,
    PreprocessingConfigDict,
    TrainingSetMetadataDict,
)
from ludwig.utils import output_feature_utils
from ludwig.utils.types import DataFrame

logger = logging.getLogger(__name__)

# Smallest distance of the hypersphere center from 0 in each dimension.
MIN_CENTER = 0.1
PERTURBATION_LOSS = "perturbation_loss"


class _AnomalyPredict(PredictModule):
    """Converts raw anomaly scores to predictions (is_anomaly bool) using a threshold.

    Args:
        get_threshold: Returns the score from which on an example is an anomaly. It is only known after the training.
    """

    def __init__(self, get_threshold: Callable[[], torch.Tensor]):
        super().__init__()
        self.get_threshold = get_threshold

    def forward(self, inputs: dict[str, torch.Tensor], feature_name: str) -> dict[str, torch.Tensor]:
        anomaly_score = output_feature_utils.get_output_feature_tensor(inputs, feature_name, ANOMALY_SCORE)
        return {
            ANOMALY_SCORE: anomaly_score,
            self.predictions_key: anomaly_score >= self.get_threshold().to(anomaly_score.device),
        }


class AnomalyFeatureMixin(FeaturePreprocessingMixin):
    """Mixin providing preprocessing utilities for anomaly output features.

    Anomaly detection is typically unsupervised — the target column contains 0 (normal) or 1 (anomaly) labels for
    evaluation, or -1 for unlabeled examples (used by Deep SAD). If no target column is present in the dataset, the
    feature runs in fully unsupervised mode.
    """

    @staticmethod
    def type() -> str:
        return ANOMALY

    @staticmethod
    def cast_column(column: DataFrame, backend) -> DataFrame:
        """Casts the labels to float32: 0 (normal), 1 (anomaly), or -1 (unlabeled, as are missing values)."""
        return column.fillna(UNLABELED).astype(np.float32)

    @staticmethod
    def get_feature_meta(
        config: ModelConfigDict,
        column: DataFrame,
        preprocessing_parameters: PreprocessingConfigDict,
        backend,
        is_input_feature: bool,
    ) -> FeatureMetadataDict:
        return {}

    @staticmethod
    def add_feature_data(
        feature_config: FeatureConfigDict,
        input_df: DataFrame,
        proc_df: dict[str, DataFrame],
        metadata: TrainingSetMetadataDict,
        preprocessing_parameters: PreprocessingConfigDict,
        backend,
        skip_save_processed_input: bool,
    ) -> None:
        proc_df[feature_config[PROC_COLUMN]] = input_df[feature_config[COLUMN]].astype(np.float32)
        return proc_df


class AnomalyOutputFeature(AnomalyFeatureMixin, OutputFeature):
    """Output feature for anomaly detection using Deep One-Class Classification.

    This feature maps input representations to an anomaly score via a hypersphere decoder.
    The anomaly score is the squared distance from the encoder output to a learned center c:

        anomaly_score = ||encoder_output - c||^2

    Training objectives (controlled by the ``loss.type`` config field):
        - ``deep_svdd``: Hard or soft boundary SVDD. Minimizes mean(||z - c||^2) for all points.
          For soft boundary, a radius R is estimated as the (1 - nu)-th quantile of distances.
        - ``deep_sad``: Semi-supervised. Normal/unlabeled points pulled toward c; labeled anomalies
          (target=1) pushed away from c via inverted distance.
        - ``drocc``: Also requires that perturbed examples are far from c, to prevent collapse.

    Center initialization:
        The trainer calls ``initialize_center(center)`` before the training.

    Predictions:
        - ``anomaly_score``: Float scalar per sample (primary output for ranking and metrics).
        - ``predictions``: Bool per sample — True if anomaly_score >= threshold.

    Threshold:
        Configure via the ``threshold`` field in the output feature config:
        - ``"auto"``: Use the ``threshold_percentile``-th percentile of the anomaly scores of the validation set, which is
          chosen after the training.
        - A float value: use as a fixed decision boundary.

    Multimodal:
        Works with any ECD input features. The combiner fuses inputs before the anomaly decoder.
    """

    overall_stats_inputs = (ANOMALY_SCORE, PREDICTIONS)

    def __init__(
        self,
        output_feature_config: AnomalyOutputFeatureConfig | dict,
        output_features: dict[str, OutputFeature],
        **kwargs,
    ):
        self._threshold = output_feature_config.threshold
        self._threshold_percentile = output_feature_config.threshold_percentile
        super().__init__(output_feature_config, output_features, **kwargs)
        self.decoder_obj = self.initialize_decoder(output_feature_config.decoder)
        self._setup_loss()
        self._setup_metrics()

    @staticmethod
    def type() -> str:
        return ANOMALY

    def initialize_center(self, center: torch.Tensor) -> None:
        """Sets the hypersphere center c.

        Args:
            center: Tensor of shape ``[latent_dim]``, the mean of the decoder inputs of the training set.

        Example:
            >>> output_feature.initialize_center(hidden.mean(dim=0))
        """
        # As in the paper. In a dimension where the center is 0, mapping all examples to it would be trivial.
        sign = torch.where(center < 0, -1.0, 1.0)
        self.decoder_obj.initialize_center(torch.where(center.abs() < MIN_CENTER, sign * MIN_CENTER, center))

    @property
    def is_center_initialized(self) -> bool:
        """Whether the hypersphere center has been initialized."""
        return bool(self.decoder_obj.is_center_initialized)

    @property
    def needs_threshold(self) -> bool:
        """Whether the threshold has to be chosen after the training."""
        return self._threshold == AUTO

    def get_threshold(self) -> torch.Tensor:
        """Returns the score from which on an example is an anomaly. No score reaches it until one was chosen."""
        if self.needs_threshold:
            threshold = self.decoder_obj.threshold
            return torch.where(
                self.decoder_obj.is_threshold_chosen, threshold, torch.full_like(threshold, float("inf"))
            )
        return torch.tensor(float(self._threshold))

    def forward(
        self,
        combiner_outputs: dict[str, torch.Tensor],
        other_output_feature_outputs: dict[str, torch.Tensor],
        mask: torch.Tensor | None = None,
        target: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Computes the anomaly scores and, when training with DROCC, those of perturbed examples."""
        outputs = super().forward(combiner_outputs, other_output_feature_outputs, mask=mask, target=target)
        if self.training and target is not None and isinstance(self.loss, DROCCLossConfig):

            def get_score(combiner_output: torch.Tensor) -> torch.Tensor:
                hidden = self.prepare_decoder_inputs(combiner_output, other_output_feature_outputs, mask=mask)
                return self.decoder_obj(hidden)

            outputs[PERTURBATION_LOSS] = self._get_perturbation_loss(combiner_outputs["combiner_output"], get_score)
        return outputs

    def _get_perturbation_loss(
        self, combiner_output: torch.Tensor, get_score: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        """Returns how much closer to the center than their perturbation the perturbed examples are.

        It is 0 if the score of each perturbed example is at least the squared size of its perturbation, and 1 if all
        of them are at the center, as they are after a collapse.
        """
        inputs = combiner_output.detach()
        dimensions = tuple(range(1, inputs.dim()))

        def get_norm(tensor: torch.Tensor) -> torch.Tensor:
            return torch.linalg.vector_norm(tensor, dim=dimensions, keepdim=True).clamp(min=1e-6)

        size = self.loss.perturbation_strength * get_norm(inputs)
        perturbation = torch.randn_like(inputs)
        perturbation = perturbation / get_norm(perturbation) * size
        with torch.enable_grad():
            for _ in range(self.loss.num_perturbation_steps):
                perturbation.requires_grad_(True)
                (gradient,) = torch.autograd.grad(get_score(inputs + perturbation).sum(), perturbation)
                # Look for the direction in which examples look the most normal.
                perturbation = perturbation.detach() - size * gradient / get_norm(gradient)
                perturbation = perturbation / get_norm(perturbation) * size
        score = get_score(inputs + perturbation.detach())
        return torch.clamp(1 - score / size.flatten(1).squeeze(1).square().clamp(min=1e-6), min=0).mean()

    def logits(self, inputs: dict[str, torch.Tensor], **kwargs) -> dict[str, torch.Tensor]:
        """Compute anomaly scores from hidden representations.

        Args:
            inputs: Dict with at least key ``HIDDEN`` — the decoder input.

        Returns:
            Dict with ``anomaly_score`` key containing per-sample distances ``||z - c||^2``.
        """
        hidden = inputs[HIDDEN]
        anomaly_score = self.decoder_obj(hidden)
        return {ANOMALY_SCORE: anomaly_score}

    def create_predict_module(self) -> PredictModule:
        return _AnomalyPredict(self.get_threshold)

    def get_prediction_set(self) -> set[str]:
        return {ANOMALY_SCORE, PREDICTIONS}

    @classmethod
    def get_output_dtype(cls) -> torch.dtype:
        return torch.float32

    @property
    def output_shape(self) -> torch.Size:
        return torch.Size([1])

    @property
    def input_shape(self) -> torch.Size:
        return torch.Size([1])

    def train_loss(self, targets: torch.Tensor, predictions: dict[str, torch.Tensor], feature_name: str):
        """Compute the anomaly detection training loss.

        Args:
            targets: Ground-truth labels (0=normal, 1=anomaly, -1=unlabeled). Shape [batch].
            predictions: Dict of tensors including ``anomaly_score``.
            feature_name: Feature name used to look up the correct tensor.

        Returns:
            Scalar loss tensor.
        """
        score_key = output_feature_utils.get_feature_concat_name(feature_name, ANOMALY_SCORE)
        loss = self.train_loss_function(predictions[score_key], targets)
        perturbation_loss = predictions.get(
            output_feature_utils.get_feature_concat_name(feature_name, PERTURBATION_LOSS)
        )
        return loss if perturbation_loss is None else loss + perturbation_loss

    def update_metrics(self, targets: torch.Tensor, predictions: dict[str, torch.Tensor]) -> None:
        """Update evaluation metrics with current batch.

        Args:
            targets: Ground-truth labels (0=normal, 1=anomaly, -1=unlabeled). Shape [batch].
            predictions: Dict of tensors including ``anomaly_score``.
        """
        scores = predictions[ANOMALY_SCORE].detach()
        for metric_fn in self._metric_functions.values():
            metric_fn.to(scores.device).update(scores, targets)

    def choose_threshold(self, anomaly_scores: np.ndarray, labels: np.ndarray) -> None:
        """Sets the threshold to the configured percentile of the scores of examples that are not labeled as anomalies.

        Args:
            anomaly_scores: Scores of the validation set, of shape ``[num_examples]``.
            labels: Their labels (0=normal, 1=anomaly, -1=unlabeled).

        Example:
            >>> output_feature.choose_threshold(np.array([0.1, 0.2, 5.0]), np.array([0, 0, 1]))
        """
        normal_scores = anomaly_scores[labels != 1]
        if not len(normal_scores):
            consequence = (
                "The previous threshold is kept."
                if self.decoder_obj.is_threshold_chosen
                else "No example will be predicted to be an anomaly."
            )
            logger.warning(
                f"No threshold was chosen for the anomaly feature '{self.feature_name}', because all examples to choose "
                f"it from are labeled as anomalies. {consequence}"
            )
            return
        threshold = float(np.percentile(normal_scores, self._threshold_percentile))
        logger.info(
            f"Anomaly feature '{self.feature_name}': examples with a score of at least {threshold:.6f} are anomalies "
            f"({self._threshold_percentile}th percentile)."
        )
        self.decoder_obj.threshold.fill_(threshold)
        self.decoder_obj.is_threshold_chosen.fill_(True)

    @staticmethod
    def update_config_with_metadata(feature_config, feature_metadata, *args, **kwargs):
        pass

    @staticmethod
    def calculate_overall_stats(predictions, targets, train_set_metadata):
        """Calculate overall anomaly detection statistics.

        Computes AUROC and F1-max over all thresholds when ground-truth labels are available.
        If only unlabeled data is available (all targets == -1), returns an empty dict.

        Args:
            predictions: Dict with keys ``anomaly_score`` and ``predictions``.
            targets: 1D array of ground-truth labels (0, 1, or -1).
            train_set_metadata: Unused metadata.

        Returns:
            Dict of overall statistics.
        """
        overall_stats = {}
        scores = np.array(predictions.get(ANOMALY_SCORE, []))
        preds = np.array(predictions.get(PREDICTIONS, []))
        targets = np.array(targets)

        # Only compute label-dependent stats if labeled data is available.
        labeled_mask = targets >= 0
        if labeled_mask.sum() < 2:
            logger.info("Anomaly feature: no labeled validation data available; skipping AUROC/F1 stats.")
            return overall_stats

        labeled_scores = scores[labeled_mask]
        labeled_targets = targets[labeled_mask]
        labeled_preds = preds[labeled_mask]

        if len(np.unique(labeled_targets)) < 2:
            logger.info("Anomaly feature: only one class in labeled data; skipping AUROC/F1 stats.")
            return overall_stats

        try:
            from sklearn.metrics import roc_auc_score

            overall_stats["roc_auc"] = float(roc_auc_score(labeled_targets, labeled_scores))
        except Exception as e:
            logger.warning(f"Could not compute AUROC: {e}")

        try:
            from sklearn.metrics import f1_score, precision_score, recall_score

            overall_stats["f1"] = float(f1_score(labeled_targets, labeled_preds, zero_division=0))
            overall_stats["precision"] = float(precision_score(labeled_targets, labeled_preds, zero_division=0))
            overall_stats["recall"] = float(recall_score(labeled_targets, labeled_preds, zero_division=0))
        except Exception as e:
            logger.warning(f"Could not compute F1/precision/recall: {e}")

        # F1-max: best F1 over all thresholds.
        try:
            from sklearn.metrics import precision_recall_curve

            precision, recall, thresholds = precision_recall_curve(labeled_targets, labeled_scores)
            # The last point of the curve has no threshold.
            f1_scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
            best = int(np.argmax(f1_scores))
            overall_stats["f1_max"] = float(f1_scores[best])
            overall_stats["f1_max_threshold"] = float(thresholds[best])
        except Exception as e:
            logger.warning(f"Could not compute F1-max: {e}")

        return overall_stats

    def postprocess_predictions(
        self,
        result,
        metadata,
    ) -> FeaturePostProcessingOutputDict:
        """Post-process model output columns for saving.

        Renames ``anomaly_score`` and ``predictions`` columns with the feature name prefix.

        Args:
            result: DataFrame with model output columns.
            metadata: Feature metadata (unused for anomaly).

        Returns:
            Modified result DataFrame.
        """
        # Anomaly score is already float — no further post-processing needed.
        return result

    @staticmethod
    def get_schema_cls():
        return AnomalyOutputFeatureConfig

    @classmethod
    def get_postproc_output_dtype(cls, metadata: TrainingSetMetadataDict) -> str:
        return "float32"

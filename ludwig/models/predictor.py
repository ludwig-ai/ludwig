import logging
import os
import sys
import tempfile
from abc import ABC, abstractmethod
from collections import defaultdict, OrderedDict
from pprint import pformat

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from ludwig.constants import COMBINED, LAST_HIDDEN, LOGITS, MODEL_ECD, MODEL_LLM, TEXT
from ludwig.data.dataset.base import Dataset
from ludwig.data.utils import convert_to_dict
from ludwig.distributed.base import DistributedStrategy, LocalStrategy
from ludwig.globals import is_progressbar_disabled, PREDICTIONS_PARQUET_FILE_NAME, TEST_STATISTICS_FILE_NAME
from ludwig.models.base import BaseModel
from ludwig.progress_bar import LudwigProgressBar
from ludwig.utils.data_utils import save_csv, save_json
from ludwig.utils.dataframe_utils import from_numpy_dataset
from ludwig.utils.print_utils import repr_ordered_dict
from ludwig.utils.registry import Registry
from ludwig.utils.strings_utils import make_safe_filename
from ludwig.utils.torch_utils import get_torch_device

EXCLUDE_PRED_SET = {LOGITS, LAST_HIDDEN}
SKIP_EVAL_METRICS = {"confusion_matrix", "roc_curve"}

logger = logging.getLogger(__name__)


class BasePredictor(ABC):
    @abstractmethod
    def batch_predict(self, dataset, dataset_name=None):
        raise NotImplementedError()

    @abstractmethod
    def predict_single(self, batch):
        raise NotImplementedError()

    @abstractmethod
    def batch_evaluation(self, dataset, collect_predictions=False, collect_logits=False, dataset_name=None):
        raise NotImplementedError()

    @abstractmethod
    def batch_collect_activations(self, layer_names, dataset, bucketing_field=None):
        raise NotImplementedError()

    # Remote implementations may override this
    def shutdown(self):
        pass

    # Functions needed to treat Trainer as a context manager
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()


_predictor_registry = Registry[BasePredictor]()


def register_predictor(model_types: list[str]):
    def wrap(cls):
        for model_type in model_types:
            _predictor_registry[model_type] = cls
        return cls

    return wrap


def get_predictor_cls(model_type: str) -> type[BasePredictor]:
    return _predictor_registry[model_type]


@register_predictor([MODEL_ECD])
class Predictor(BasePredictor):
    """Predictor is a class that uses a model to predict and evaluate."""

    def __init__(
        self,
        dist_model: nn.Module,
        batch_size: int = 128,
        distributed: DistributedStrategy = None,
        report_tqdm_to_ray: bool = False,
        model: BaseModel | None = None,
        remote: bool = False,
        **kwargs,
    ):
        """
        Args:
            dist_model: model to use for prediction, post-wrap for distributed training.
            batch_size: batch size to use for prediction.
            distributed: distributed strategy to use for prediction.
            report_tqdm_to_ray: whether to report tqdm progress to Ray.
            model: Ludwig BaseModel before being wrapped for distributed training. Used to call Ludwig helper
                functions.
        """
        model = model or dist_model
        if not isinstance(model, BaseModel):
            raise TypeError(
                f"model must be a BaseModel instance, got {type(model).__name__}.\n"
                f"Fix: pass a Ludwig BaseModel (ECD or LLM) as the model argument."
            )

        self._batch_size = batch_size
        self._distributed = distributed if distributed is not None else LocalStrategy()
        self.report_tqdm_to_ray = report_tqdm_to_ray

        device = get_torch_device()
        self.device = device
        self.dist_model = dist_model
        self.model = model
        self.model.metrics_to_device(device)

        if remote:
            # Only return results from rank 0 to reduce network overhead
            self.batch_predict = self._distributed.return_first(self.batch_predict)
            self.batch_evaluation = self._distributed.return_first(self.batch_evaluation)

    def batch_predict(self, dataset: Dataset, dataset_name: str | None = None, collect_logits: bool = False):
        self.dist_model = self._distributed.to_device(self.dist_model)
        prev_model_training_mode = self.dist_model.training  # store previous model training mode
        self.dist_model.eval()  # set model to eval mode

        with torch.no_grad():
            with dataset.initialize_batcher(self._batch_size, should_shuffle=False) as batcher:
                progress_bar_config = {
                    "desc": "Prediction" if dataset_name is None else f"Prediction {dataset_name: <5.5}",
                    "total": batcher.steps_per_epoch,
                    "file": sys.stdout,
                    "disable": is_progressbar_disabled(),
                }
                progress_bar = LudwigProgressBar(self.report_tqdm_to_ray, progress_bar_config, self.is_coordinator())
                predictions = defaultdict(list)
                while not batcher.last_batch():
                    batch = batcher.next_batch()
                    preds = self._predict(batch)
                    self._accumulate_preds(
                        preds, predictions, exclude_pred_set={LAST_HIDDEN} if collect_logits else EXCLUDE_PRED_SET
                    )
                    progress_bar.update(1)

                progress_bar.close()

        # consolidate predictions from each batch to a single tensor
        self._concat_preds(predictions)

        self.dist_model.train(prev_model_training_mode)

        return from_numpy_dataset(predictions)

    def predict_single(self, batch, collect_logits: bool = False):
        prev_model_training_mode = self.dist_model.training  # store previous model training mode
        self.dist_model.eval()  # set model to eval mode

        with torch.no_grad():
            predictions = defaultdict(list)
            preds = self._predict(batch)
            self._accumulate_preds(
                preds, predictions, exclude_pred_set={LAST_HIDDEN} if collect_logits else EXCLUDE_PRED_SET
            )
            self._concat_preds(predictions)

        # reset model to its original training mode
        self.dist_model.train(prev_model_training_mode)
        return from_numpy_dataset(predictions)

    def _predict(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Predict a batch of data.

        Params:
            batch: batch of data

        Returns:
            predictions: dictionary of predictions
        """
        inputs = {
            i_feat.feature_name: torch.from_numpy(np.array(batch[i_feat.proc_column], copy=True)).to(self.device)
            for i_feat in self.model.input_features.values()
        }

        outputs = self._predict_on_inputs(inputs)
        return self.model.outputs_to_predictions(outputs)

    def _accumulate_preds(self, preds, predictions, exclude_pred_set=EXCLUDE_PRED_SET):
        # accumulate predictions from batch for each output feature
        for of_name, of_preds in preds.items():
            for pred_name, pred_values in of_preds.items():
                if pred_name not in exclude_pred_set:
                    key = f"{of_name}_{pred_name}"
                    predictions[key].append(pred_values.detach().cpu())

    def _concat_preds(self, predictions):
        for key, pred_value_list in predictions.items():
            # Without detaching, a runtime error is raised since pred_value_list
            # is a tensor that requires grad.
            predictions[key] = torch.cat(pred_value_list, dim=0).numpy()

    def batch_evaluation(self, dataset, collect_predictions=False, collect_logits=False, dataset_name=None):
        """Batch evaluate model on dataset.

        Params:
            dataset (Union[str, dict, pandas.DataFrame]): source containing the entire dataset to be evaluated.
            collect_predictions: Return model predictions.
            collect_logits: Return model logits and final layer activations.

        Returns:
            Tuple of dictionaries of (metrics, predictions). The keys of metrics are determined by the metrics in the
            model config. The keys of the predictions dictionary depend on which values are requested by the caller:
            collect_predictions, collect_logits.
        """
        self.dist_model = self._distributed.to_device(self.dist_model)
        prev_model_training_mode = self.dist_model.training  # store previous model training mode
        self.dist_model.eval()  # set model to eval mode

        with torch.no_grad():
            with dataset.initialize_batcher(
                self._batch_size, should_shuffle=False, distributed=self._distributed
            ) as batcher:
                progress_bar_config = {
                    "desc": "Evaluation" if dataset_name is None else f"Evaluation {dataset_name: <5.5}",
                    "total": batcher.steps_per_epoch,
                    "file": sys.stdout,
                    "disable": is_progressbar_disabled(),
                    "position": 0,  # Necessary to disable extra new line artifacts in training logs.
                }
                progress_bar = LudwigProgressBar(self.report_tqdm_to_ray, progress_bar_config, self.is_coordinator())

                predictions = defaultdict(list)
                eval_steps = (
                    self.model.config_obj.trainer.eval_steps
                    if hasattr(self.model, "config_obj") and hasattr(self.model.config_obj.trainer, "eval_steps")
                    else None
                )
                eval_steps_counter = 0
                while not batcher.last_batch():
                    if eval_steps and eval_steps_counter >= eval_steps:
                        logger.info(f"Reached evaluation step {eval_steps}. Ending evaluation.")
                        break
                    batch = batcher.next_batch()
                    logger.debug(
                        f"evaluation for {dataset_name}: obtained next batch "
                        f"memory used: {psutil.Process(os.getpid()).memory_info()[0] / 1e6:0.2f}MB"
                    )
                    inputs = {
                        i_feat.feature_name: torch.from_numpy(np.array(batch[i_feat.proc_column], copy=True)).to(
                            self.device
                        )
                        for i_feat in self.model.input_features.values()
                    }
                    targets = {
                        o_feat.feature_name: torch.from_numpy(np.array(batch[o_feat.proc_column], copy=True)).to(
                            self.device
                        )
                        for o_feat in self.model.output_features.values()
                    }

                    outputs = self._predict_on_inputs(inputs)
                    preds = self.model.outputs_to_predictions(outputs)
                    self._update_metrics(inputs, targets, preds)

                    # accumulate predictions from batch for each output feature
                    if collect_predictions:
                        self._accumulate_preds(
                            preds, predictions, exclude_pred_set={LAST_HIDDEN} if collect_logits else EXCLUDE_PRED_SET
                        )

                    progress_bar.update(1)
                    eval_steps_counter += 1
                    if self.is_coordinator():
                        logger.debug(
                            f"evaluation for {dataset_name}: completed batch {progress_bar.total_steps} "
                            f"memory used: {psutil.Process(os.getpid()).memory_info()[0] / 1e6:0.2f}MB"
                        )
                progress_bar.close()

            # consolidate predictions from each batch to a single tensor
            if collect_predictions:
                self._concat_preds(predictions)

            metrics = self.model.get_metrics()
            self.model.reset_metrics()

            self.dist_model.train(prev_model_training_mode)  # Restores previous model training mode.

            return metrics, from_numpy_dataset(predictions)

    def batch_collect_activations(self, layer_names, dataset, bucketing_field=None):
        """Collect activations from the model for the given dataset.

        Uses disk offloading to avoid OOM on large datasets: each batch's activations
        are written to a temporary .npy file and the final result is assembled by
        loading them one at a time. Peak RAM is one batch at a time rather than the
        full dataset.
        """
        if bucketing_field:
            raise ValueError("BucketedBatcher is not supported yet")

        self.dist_model = self._distributed.to_device(self.dist_model)
        prev_model_training_mode = self.dist_model.training  # store previous model training mode
        self.dist_model.eval()  # set model to eval mode

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Maps layer name -> list of per-batch .npy file paths
            batch_files: dict[str, list[str]] = {}

            with torch.no_grad():
                with dataset.initialize_batcher(
                    self._batch_size, should_shuffle=False, distributed=self._distributed
                ) as batcher:
                    progress_bar_config = {
                        "desc": "Collecting Tensors",
                        "total": batcher.steps_per_epoch,
                        "file": sys.stdout,
                        "disable": is_progressbar_disabled(),
                    }
                    progress_bar = LudwigProgressBar(
                        self.report_tqdm_to_ray, progress_bar_config, self.is_coordinator()
                    )

                    batch_idx = 0
                    while not batcher.last_batch():
                        batch = batcher.next_batch()

                        inputs = {
                            i_feat.feature_name: torch.from_numpy(np.array(batch[i_feat.proc_column], copy=True)).to(
                                self.device
                            )
                            for i_feat in self.model.input_features.values()
                        }
                        outputs = self._predict_on_inputs(inputs)
                        for name, tensor in outputs.items():
                            if name not in batch_files:
                                batch_files[name] = []
                            if isinstance(tensor, torch.Tensor):
                                path = os.path.join(tmp_dir, f"{make_safe_filename(name)}_{batch_idx}.npy")
                                np.save(path, tensor.detach().cpu().numpy())
                                batch_files[name].append(path)
                            else:
                                # Non-tensor (e.g., used_tokens list): accumulate normally.
                                # These are small metadata values, not large activation tensors.
                                if name not in batch_files:
                                    batch_files[name] = []
                                batch_files[name].append(tensor)
                        batch_idx += 1
                        progress_bar.update(1)

                    progress_bar.close()

            self.dist_model.train(prev_model_training_mode)

            # Assemble results: load batch files one at a time to cap peak RAM usage.
            collected_tensors = []
            for name, items in batch_files.items():
                if items and isinstance(items[0], str):
                    # Disk-offloaded tensors: load and concatenate.
                    arrays = [np.load(f) for f in items]
                    combined = np.concatenate(arrays, axis=0)
                    collected_tensors.append((name, torch.from_numpy(combined)))
                else:
                    # Non-tensor metadata: flatten list of batch items.
                    flat = [x for batch in items for x in (batch if isinstance(batch, list) else [batch])]
                    collected_tensors.append((name, flat))

            return collected_tensors

    def _predict_on_inputs(self, inputs: dict) -> dict:
        return self.dist_model(inputs)

    def _update_metrics(self, inputs: dict, targets: dict, predictions: dict) -> None:
        self.model.update_metrics(targets, predictions)

    def is_coordinator(self):
        return self._distributed.rank() == 0


@register_predictor([MODEL_LLM])
class LlmPredictor(Predictor):
    def _predict_on_inputs(self, inputs: dict) -> dict:
        return self.model.generate(inputs)  # the wrapper for several workers only has `forward`

    def _update_metrics(self, inputs: dict, targets: dict, predictions: dict) -> None:
        next_token_predictions = None
        if self.model.output_feature_type == TEXT:
            # Loss and perplexity are about the expected responses, not about the generated ones.
            next_token_predictions = self.model.outputs_to_predictions(self.dist_model((inputs, targets)))
        self.model.update_generation_metrics(targets, predictions, next_token_predictions)


class LlmFineTunePredictor(Predictor):
    def batch_evaluation(self, dataset, collect_predictions=False, collect_logits=False, dataset_name=None):
        """Batch evaluate model on dataset.

        Params:
            dataset (Union[str, dict, pandas.DataFrame]): source containing the entire dataset to be evaluated.
            collect_predictions: Return model predictions.
            collect_logits: Return model logits and final layer activations.

        Returns:
            Tuple of dictionaries of (metrics, predictions, input/target/output dictionary). The keys of metrics are
            determined by the metrics in the model config. The keys of the predictions dictionary depend on which values
            are requested by the caller: collect_predictions, collect_logits. The keys of the input/target/output
            dictionary are "inputs", "targets", and "outputs". The values of each of these keys are dictionaries of
            feature names to lists of tensors. The tensors are the inputs, targets, and outputs for each batch.
        """
        prev_model_training_mode = self.dist_model.training  # store previous model training mode
        self.dist_model.eval()  # set model to eval mode
        example_inputs = defaultdict(list)
        example_targets = defaultdict(list)
        example_outputs = defaultdict(list)
        with torch.no_grad():
            with dataset.initialize_batcher(
                self._batch_size, should_shuffle=False, distributed=self._distributed
            ) as batcher:
                progress_bar_config = {
                    "desc": "Evaluation" if dataset_name is None else f"Evaluation {dataset_name: <5.5}",
                    "total": batcher.steps_per_epoch,
                    "file": sys.stdout,
                    "disable": is_progressbar_disabled(),
                    "position": 0,  # Necessary to disable extra new line artifacts in training logs.
                }
                progress_bar = LudwigProgressBar(self.report_tqdm_to_ray, progress_bar_config, self.is_coordinator())

                predictions = defaultdict(list)
                eval_steps = (
                    self.model.config_obj.trainer.eval_steps
                    if hasattr(self.model, "config_obj") and hasattr(self.model.config_obj.trainer, "eval_steps")
                    else None
                )
                eval_steps_counter = 0
                while not batcher.last_batch():
                    if eval_steps and eval_steps_counter >= eval_steps:
                        logger.info(f"Reached evaluation step {eval_steps}. Ending evaluation.")
                        break
                    batch = batcher.next_batch()
                    logger.debug(
                        f"evaluation for {dataset_name}: obtained next batch "
                        f"memory used: {psutil.Process(os.getpid()).memory_info()[0] / 1e6:0.2f}MB"
                    )
                    inputs = {
                        i_feat.feature_name: torch.from_numpy(np.array(batch[i_feat.proc_column], copy=True)).to(
                            self.device
                        )
                        for i_feat in self.model.input_features.values()
                    }
                    targets = {
                        o_feat.feature_name: torch.from_numpy(np.array(batch[o_feat.proc_column], copy=True)).to(
                            self.device
                        )
                        for o_feat in self.model.output_features.values()
                    }

                    outputs = self._predict_on_inputs((inputs, targets))
                    preds = self.model.outputs_to_predictions(outputs)

                    for key in inputs:
                        example_inputs[key].extend(inputs[key])
                    for key in targets:
                        example_targets[key].extend(targets[key])
                    for key in preds:
                        example_outputs[key].extend(preds[key]["predictions"])

                    self.model.update_metrics(targets, preds)

                    # accumulate predictions from batch for each output feature
                    if collect_predictions:
                        self._accumulate_preds(
                            preds, predictions, exclude_pred_set={LAST_HIDDEN} if collect_logits else EXCLUDE_PRED_SET
                        )

                    progress_bar.update(1)
                    eval_steps_counter += 1
                    if self.is_coordinator():
                        logger.debug(
                            f"evaluation for {dataset_name}: completed batch {progress_bar.total_steps} "
                            f"memory used: {psutil.Process(os.getpid()).memory_info()[0] / 1e6:0.2f}MB"
                        )

                progress_bar.close()

            # consolidate predictions from each batch to a single tensor
            if collect_predictions:
                for key, pred_value_list in predictions.items():
                    predictions[key] = torch.cat(pred_value_list, dim=0).detach().cpu().numpy()

            metrics = self.model.get_metrics()
            self.model.reset_metrics()

            input_target_output_dict = {
                "inputs": example_inputs,
                "targets": example_targets,
                "outputs": example_outputs,
            }

            self.dist_model.train(prev_model_training_mode)  # Restores previous model training mode.
            return metrics, from_numpy_dataset(predictions), input_target_output_dict


def calculate_overall_stats(output_features, predictions, dataset, training_set_metadata) -> dict[str, dict]:
    """Computes the statistics of all examples that the output features compute from predictions, like a confusion
    matrix.

    Args:
        output_features: Output features by name.
        predictions: Predictions of all examples, with a column `<feature name>_<output>` for each output.
        dataset: Processed examples, in the order of the predictions.
        training_set_metadata: Metadata of the training set.

    Returns:
        The statistics of each output feature by its name.

    Example::

        stats = calculate_overall_stats(model.output_features, predictions, dataset, training_set_metadata)
        stats["label"].keys()  # dict_keys(['confusion_matrix', 'overall_stats', 'per_class_stats'])
    """
    overall_stats = {}
    for of_name, output_feature in output_features.items():
        # Selecting the columns by name, and not by prefix, keeps those of a feature `y_2` away from a feature `y`.
        columns = {f"{of_name}_{output}": output for output in output_feature.overall_stats_inputs}
        if not columns:
            overall_stats[of_name] = {}
            continue
        feature_df = predictions[list(columns)].rename(columns=columns)
        target = dataset[output_feature.proc_column]
        if not isinstance(feature_df, pd.DataFrame):
            # These are a few numbers per example, so all of them fit in memory as they do with pandas.
            feature_df, target = feature_df.compute(), target.compute()
        overall_stats[of_name] = output_feature.calculate_overall_stats(
            feature_df, target, training_set_metadata[output_feature.feature_name]
        )
    return overall_stats


def save_prediction_outputs(
    postprocessed_output,
    output_features,
    output_directory,
    backend,
):
    backend.df_engine.write_predictions(
        postprocessed_output, os.path.join(output_directory, PREDICTIONS_PARQUET_FILE_NAME)
    )
    if not backend.df_engine.partitioned:
        # csv can only be written out for unpartitioned df format (i.e., pandas)
        postprocessed_dict = convert_to_dict(postprocessed_output, output_features)
        csv_filename = os.path.join(output_directory, "{}_{}.csv")
        for output_field, outputs in postprocessed_dict.items():
            for output_name, values in outputs.items():
                save_csv(csv_filename.format(output_field, make_safe_filename(output_name)), values)


def save_evaluation_stats(test_stats, output_directory):
    test_stats_fn = os.path.join(output_directory, TEST_STATISTICS_FILE_NAME)
    save_json(test_stats_fn, test_stats)


def print_evaluation_stats(test_stats):
    for output_field, result in test_stats.items():
        if output_field != COMBINED or (output_field == COMBINED and len(test_stats) > 2):
            logger.info(f"\n===== {output_field} =====")
            for metric in sorted(list(result)):
                if metric not in SKIP_EVAL_METRICS:
                    value = result[metric]
                    if isinstance(value, OrderedDict):
                        value_repr = repr_ordered_dict(value)
                    else:
                        value_repr = pformat(result[metric], indent=2)
                    logger.info(f"{metric}: {value_repr}")


def get_output_columns(output_features, include_logits: bool = False):
    output_columns = []
    for of_name, feature in output_features.items():
        for pred in feature.get_prediction_set():
            if pred not in EXCLUDE_PRED_SET or (pred == LOGITS and include_logits):
                output_columns.append(f"{of_name}_{pred}")
    return output_columns

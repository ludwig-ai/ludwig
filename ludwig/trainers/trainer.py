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
"""This module contains the class and auxiliary methods of a model."""

import contextlib
import csv
import logging
import math
import os
import os.path
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable

import packaging
import pandas as pd
import psutil
import torch
from torch.utils.tensorboard import SummaryWriter

from ludwig.constants import (
    ANOMALY,
    AUTO,
    ENCODER_OUTPUT,
    LAST_HIDDEN,
    LOSS,
    MAX_CPU_BATCH_SIZE,
    MODEL_ECD,
    MODEL_LLM,
    TEST,
    TRAINING,
    USED_TOKENS,
    VALIDATION,
)
from ludwig.data.dataset.base import Dataset
from ludwig.distributed.base import DistributedStrategy, LocalStrategy
from ludwig.globals import (
    is_progressbar_disabled,
    MODEL_FILE_NAME,
    MODEL_HYPERPARAMETERS_FILE_NAME,
    TRAINING_CHECKPOINTS_DIR_PATH,
    TRAINING_PROGRESS_TRACKER_FILE_NAME,
)
from ludwig.models.ecd import ECD
from ludwig.models.llm import LLM
from ludwig.models.predictor import Predictor
from ludwig.modules.contrastive_alignment import ContrastiveAlignmentLoss
from ludwig.modules.lr_scheduler import LRScheduler
from ludwig.modules.metric_modules import get_improved_fn, get_initial_validation_value
from ludwig.modules.metric_registry import is_minimized
from ludwig.modules.optimization_modules import create_clipper
from ludwig.progress_bar import LudwigProgressBar
from ludwig.schema.model_types.base import ModelConfig
from ludwig.schema.trainer import ECDTrainerConfig
from ludwig.trainers.base import BaseTrainer
from ludwig.trainers.mixins import CheckpointMixin, EarlyStoppingMixin, MetricsMixin, ProfilingMixin
from ludwig.trainers.registry import register_trainer
from ludwig.types import ModelConfigDict
from ludwig.utils import time_utils
from ludwig.utils.batch_size_tuner import BatchSizeEvaluator
from ludwig.utils.checkpoint_utils import Checkpoint, CheckpointManager
from ludwig.utils.config_utils import get_quantization
from ludwig.utils.data_utils import load_json
from ludwig.utils.defaults import default_random_seed
from ludwig.utils.fs_utils import path_exists
from ludwig.utils.llm_utils import update_embedding_layer
from ludwig.utils.metric_utils import get_metric_names, TrainerMetric
from ludwig.utils.metrics_printed_table import print_metrics_table
from ludwig.utils.misc_utils import set_random_seed
from ludwig.utils.model_soup import greedy_soup, uniform_soup
from ludwig.utils.model_utils import contains_nan_or_inf_tensors
from ludwig.utils.output_feature_utils import get_output_feature_tensor
from ludwig.utils.torch_utils import copy_to_tensor, get_torch_device
from ludwig.utils.trainer_utils import (
    append_metrics,
    freeze_layers_regex,
    get_final_steps_per_checkpoint,
    get_latest_metrics_dict,
    get_new_progress_tracker,
    get_total_expected_checkpoints,
    get_total_steps,
    ProgressTracker,
    round_down_to_divisor_of_effective_batch_size,
)

logger = logging.getLogger(__name__)


_TORCH210 = packaging.version.parse(torch.__version__) >= packaging.version.parse("2.1.0")


@contextlib.contextmanager
def _restore_signal_handlers():
    """Restores the signal handlers on exit, also when training is interrupted by an exception or a pruned trial.

    Otherwise Ctrl-C would keep calling the trainer that is gone, and keep its model in memory.
    """
    if threading.current_thread() != threading.main_thread():
        yield
        return
    names = ("SIGINT", "SIGUSR1", "SIGUSR2")
    handlers = {
        getattr(signal, name): signal.getsignal(getattr(signal, name)) for name in names if hasattr(signal, name)
    }
    try:
        yield
    finally:
        for signal_number, handler in handlers.items():
            # None is a handler that was not set from Python, which Python cannot restore.
            if handler is not None:
                signal.signal(signal_number, handler)


@register_trainer(MODEL_ECD, default=True)
class Trainer(CheckpointMixin, EarlyStoppingMixin, MetricsMixin, ProfilingMixin, BaseTrainer):
    """Trainer is a class that trains a model."""

    @staticmethod
    def get_schema_cls():
        return ECDTrainerConfig

    def __init__(
        self,
        config: ECDTrainerConfig,
        model: ECD,
        resume: float = False,
        skip_save_model: bool = False,
        skip_save_progress: bool = False,
        skip_save_log: bool = False,
        callbacks: list | None = None,
        report_tqdm_to_ray=False,
        random_seed: float = default_random_seed,
        distributed: DistributedStrategy | None = None,
        device: str | None = None,
        **kwargs,
    ):
        """Trains a model with a set of options and hyperparameters listed below. Customizable.

        Args:
            model: Underlying Ludwig model (`ludwig.models.ecd.ECD`).
            resume: Resume training a model that was being trained. (default: False).
            skip_save_model: Disables saving model weights and hyperparameters each time the model improves. By
                default Ludwig saves model weights after each round of evaluation the validation metric improves, but
                if the model is really big that can be time consuming. If you do not want to keep the weights and just
                find out what performance a model can get with a set of hyperparameters, use this parameter to skip it,
                but the model will not be loadable later on. (default: False).
            skip_save_progress: Disables saving progress each round of evaluation. By default Ludwig saves weights
                and stats after each round of evaluation for enabling resuming of training, but if the model is really
                big that can be time consuming and will uses twice as much space, use this parameter to skip it, but
                training cannot be resumed later on. (default: False).
            skip_save_log: Disables saving TensorBoard logs. By default Ludwig saves logs for the TensorBoard, but if
                it is not needed turning it off can slightly increase the overall speed. (default: False).
            callbacks: List of `ludwig.callbacks.Callback` objects that provide hooks into the Ludwig pipeline.
                (default: None).
            report_tqdm_to_ray: Enables using the ray based tqdm Callback for progress bar reporting.
            random_seed: Default initialization for the random seeds (default: 42).
            distributed: Distributed strategy (default: None).
            device: Device to load the model on from a saved checkpoint (default: None).
            config: `ludwig.schema.trainer.BaseTrainerConfig` instance that specifies training hyperparameters
                (default: `ludwig.schema.trainer.ECDTrainerConfig()`).
        """
        self.distributed = distributed if distributed is not None else LocalStrategy()

        self.epochs = config.epochs
        self.train_steps = config.train_steps
        self.enable_profiling = config.enable_profiling
        self.steps_per_epoch = 0  # Computed during training, after batcher has been initialized.
        self.total_steps = 0  # Computed during training, after batcher has been initialized.
        self.total_expected_checkpoints = 0  # Computed during training, after batcher has been initialized.

        self.regularization_lambda = config.regularization_lambda
        self.regularization_type = config.regularization_type
        self.batch_size = config.batch_size
        self.effective_batch_size = config.effective_batch_size
        self.max_batch_size = config.max_batch_size
        self.eval_batch_size = config.batch_size if config.eval_batch_size is None else config.eval_batch_size
        self.should_shuffle = config.should_shuffle
        self._validation_field = config.validation_field
        self._validation_metric = config.validation_metric
        self._completed_epochs = None
        self.early_stop = config.early_stop
        self.layers_to_freeze_regex = config.layers_to_freeze_regex
        self.steps_per_checkpoint = config.steps_per_checkpoint
        self.checkpoints_per_epoch = config.checkpoints_per_epoch
        self.evaluate_training_set = config.evaluate_training_set
        self.skip_all_evaluation = config.skip_all_evaluation
        self.increase_batch_size_on_plateau = config.increase_batch_size_on_plateau
        self.increase_batch_size_on_plateau_patience = config.increase_batch_size_on_plateau_patience
        self.increase_batch_size_on_plateau_rate = config.increase_batch_size_on_plateau_rate
        self.increase_batch_size_eval_metric = config.increase_batch_size_eval_metric
        self.increase_batch_size_eval_split = config.increase_batch_size_eval_split
        self.gradient_accumulation_steps = (
            config.gradient_accumulation_steps
            if self.distributed.allow_gradient_accumulation() and config.gradient_accumulation_steps != AUTO
            else 1
        )
        self._accumulated_batches = 0
        self.resume = resume
        self.skip_save_model = skip_save_model
        self.skip_save_progress = skip_save_progress
        self.skip_save_log = skip_save_log
        self.random_seed = random_seed
        self.received_sigint = False
        self._training_paused = False
        self.report_tqdm_to_ray = report_tqdm_to_ray
        self.callbacks = callbacks or []
        self.device = device
        if self.device is None:
            self.device = get_torch_device()

        self.model = model
        self._prepare_model()
        self.model = self.distributed.to_device(self.model)
        self.model.metrics_to_device(self.device)

        self.compiled_model = self.model
        if config.compile:
            self.compiled_model = torch.compile(self.model)
            logger.info("Training with torchdynamo compiled model")

        # ================ Optimizer tuning ================
        self.gradient_clipping_config = create_clipper(config.gradient_clipping)

        self.config = config

        self.base_learning_rate = None
        self.dist_model = None
        self.optimizer = None
        self.scheduler = None

        self.prepare()

        # Setup for automatic mixed precision (AMP)
        self.use_amp = config.use_mixed_precision and self.distributed.allow_mixed_precision()
        if self.use_amp:
            if torch.cuda.is_available():
                logger.info("Enabling automatic mixed precision (AMP)")
            else:
                logger.info("`trainer.use_mixed_precision=True`, but no GPU device found. Setting to `False`")
                self.use_amp = False
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        # when training starts the sigint handler will be replaced with
        # set_steps_to_1_or_quit so this is needed to remember
        # the original sigint to restore at the end of training
        # and before set_steps_to_1_or_quit returns
        self.original_sigint_handler = None

    def _prepare_model(self) -> None:
        """Sets up what the model needs for training, such as its adapter."""
        self.model.prepare_for_training()

    def prepare(self):
        base_learning_rate = self.config.learning_rate
        if self.distributed:
            lr_scale_fn = learning_rate_scale_fns[self.config.learning_rate_scaling]
            base_learning_rate *= lr_scale_fn(self.distributed.size())
        self.base_learning_rate = base_learning_rate

        # Given that regex is supplied, freeze layers
        if self.config.layers_to_freeze_regex:
            freeze_layers_regex(self.config, self.model)

        # We may need to replace the embedding layer when using 8-bit optimizers from bitsandbytes.
        update_embedding_layer(self.compiled_model, self.config)

        # Register any post forward hooks for the model
        self.compiled_model._activate_forward_hooks()

        # Enable gradient checkpointing if configured
        if self.config.enable_gradient_checkpointing:
            # TODO(Arnav): Add support for gradient checkpointing in the compiled model
            # when the model is an ECD model using torch.utils.checkpoint (torch.utils.checkpoint.sequential())
            if not isinstance(self.compiled_model, LLM):
                logger.warning("Gradient checkpointing is currently only supported for model_type: llm. Skipping...")
            elif not hasattr(self.compiled_model, "model") and not hasattr(
                self.compiled_model.model, "gradient_checkpointing_enable"
            ):
                logger.warning("Gradient checkpointing is not supported by this model. Skipping...")
            elif hasattr(self.compiled_model.model, "gradient_checkpointing_enable"):
                # https://pytorch.org/docs/stable/checkpoint.html
                checkpoint_kwargs = {"use_reentrant": True} if _TORCH210 else None
                if hasattr(self.compiled_model.model, "activation_checkpointing_enable"):
                    # Newer transformers renamed the method and deprecated the old name.
                    self.compiled_model.model.activation_checkpointing_enable(
                        activation_checkpointing_kwargs=checkpoint_kwargs
                    )
                else:
                    self.compiled_model.model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs=checkpoint_kwargs
                    )
                # `use_cache=True` is incompatible with gradient checkpointing.
                self.compiled_model.model.config.use_cache = False
                self.compiled_model.model.enable_input_require_grads()
                logger.info("Gradient checkpointing enabled for training.")
            else:
                raise RuntimeError("Error when trying to enable gradient checkpointing.")

        self.dist_model, self.optimizer = self.distributed.prepare(
            self.compiled_model,
            self.config,
            self.base_learning_rate,
        )

        # NOTE: This is a partially configured LRScheduler. It will be updated when the training starts.
        self.scheduler = LRScheduler(self.config.learning_rate_scheduler, self.optimizer, 0, 0)

    def _set_optimizer_mode(self, is_training: bool) -> None:
        """Switches the weights of a schedule-free optimizer between the ones to train and the ones to evaluate.

        These optimizers average the weights instead of following a learning rate schedule. The averaged weights have to
        be in place to evaluate or save the model, and the others to compute gradients. Other optimizers have no modes.

        Args:
            is_training: Whether the next batches are for training.

        Example:
            >>> self._set_optimizer_mode(is_training=False)
            >>> checkpoint_manager.save_best(progress_tracker.steps)
        """
        switch_mode = getattr(self.optimizer, "train" if is_training else "eval", None)
        if switch_mode is not None:
            switch_mode()

    def train_step(
        self,
        inputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        should_step: bool = True,
        profiler: torch.profiler.profile | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        """Performs a single training step.

        Params:
            inputs: A dictionary of input data, from feature name to tensor.
            targets: A dictionary of target data, from feature name to tensor.
            should_step: Whether to perform a step of the optimizer after computing gradients.

        Returns:
            A tuple of:
                1. loss tensor
                2. dictionary of loss for every output feature.
                3. tokens usage tensor
        """
        if isinstance(self.optimizer, torch.optim.LBFGS):
            return self._train_step_lbfgs(inputs, targets)

        model_outputs, loss, all_losses = self._forward_pass(inputs, targets, should_step)
        used_tokens = model_outputs[USED_TOKENS]

        self._backward_pass(loss)

        if not should_step:
            return loss, all_losses, used_tokens

        self._optimizer_step(self.dist_model.parameters())

        self._update_training_metrics(model_outputs, targets)

        self.distributed.zero_grad(self.optimizer)

        if hasattr(self.model, "loss_balancer") and self.model.loss_balancer is not None:
            self.model.loss_balancer.post_step(all_losses)

        if profiler:
            profiler.step()

        return loss, all_losses, used_tokens

    def _train_step_lbfgs(
        self,
        inputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        """Training step for L-BFGS optimizer (no AMP, no gradient accumulation)."""

        def closure():
            self.distributed.zero_grad(self.optimizer)
            model_outputs = self.dist_model((inputs, targets))
            loss, _ = self.model.train_loss(
                targets, model_outputs, self.regularization_type, self.regularization_lambda
            )
            loss.backward()
            return loss

        self.distributed.step(self.optimizer, closure)

        model_outputs = self.dist_model((inputs, targets))
        loss, all_losses = self.model.train_loss(
            targets, model_outputs, self.regularization_type, self.regularization_lambda
        )
        self._update_training_metrics(model_outputs, targets)
        return loss, all_losses, model_outputs[USED_TOKENS]

    def _forward_pass(
        self,
        inputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        should_step: bool,
    ) -> tuple[dict, torch.Tensor, dict[str, torch.Tensor]]:
        """Run the forward pass and compute loss under AMP if enabled."""
        with torch.amp.autocast("cuda") if self.use_amp else contextlib.nullcontext():
            with self.distributed.prepare_model_update(self.dist_model, should_step=should_step):
                model_outputs = self.dist_model((inputs, targets))
                loss, all_losses = self.model.train_loss(
                    targets, model_outputs, self.regularization_type, self.regularization_lambda
                )
                loss = loss / self.gradient_accumulation_steps
        return model_outputs, loss, all_losses

    def _backward_pass(self, loss: torch.Tensor) -> None:
        """Run the backward pass, scaling through AMP if enabled."""
        if self.use_amp:
            self.scaler.scale(loss).backward()
        else:
            self.distributed.backward(loss, self.dist_model)

    def _optimizer_step(self, variables) -> None:
        """Wait for grad sync, clip gradients, and step the optimizer."""
        # Wait for gradient aggregation to complete before clipping the gradients.
        # When using AMP, we need to do this before unscaling.
        self.distributed.wait_optimizer_synced(self.optimizer)

        # Each loss was divided by the configured window size. If the window ended early, average over the
        # batches that actually contributed, before AMP checks for overflow and before gradient clipping.
        if 0 < self._accumulated_batches < self.gradient_accumulation_steps:
            scale = self.gradient_accumulation_steps / self._accumulated_batches
            variables = list(variables)  # clipping needs the same parameters
            for variable in variables:
                if variable.grad is not None:
                    variable.grad.mul_(scale)

        if self.use_amp:
            # In-place unscaling of all gradients before weights update
            # Do this before gradient clipping per docs:
            # https://pytorch.org/docs/master/notes/amp_examples.html#gradient-clipping
            self.scaler.unscale_(self.optimizer)

        if self.distributed.allow_clip_gradients():
            self.clip_grads(variables)

        with self.distributed.prepare_optimizer_update(self.optimizer):
            if self.use_amp:
                self.scaler.step(self.optimizer)
            else:
                self.distributed.step(self.optimizer)

        if self.use_amp:
            self.scaler.update()

    def _update_training_metrics(self, model_outputs: dict, targets: dict[str, torch.Tensor]) -> None:
        """Update training-set evaluation metrics from the current batch outputs.

        Only called when evaluate_training_set is False (noisy but fast approximation).
        """
        if not self.evaluate_training_set:
            predictions = self.model.outputs_to_predictions(model_outputs)
            self.model.update_metrics(targets, predictions)

    def _pop_training_metrics(self) -> dict[str, dict[str, float]]:
        """Returns the metrics accumulated since the last call, by output feature, and resets them."""
        metrics = self.model.get_metrics()
        self.model.reset_metrics()
        return metrics

    def clip_grads(self, variables):
        """Applies all configured kinds of gradient clipping, one after the other.

        Args:
            variables: The parameters whose gradients to clip, in place.

        Example:
            >>> self.clip_grads(self.dist_model.parameters())
        """
        variables = list(variables)  # each kind of clipping goes through all of them, and parameters() works only once
        if self.gradient_clipping_config.clipglobalnorm:
            torch.nn.utils.clip_grad_norm_(variables, self.gradient_clipping_config.clipglobalnorm)
        if self.gradient_clipping_config.clipnorm:
            torch.nn.utils.clip_grad_norm_(variables, self.gradient_clipping_config.clipnorm)
        if self.gradient_clipping_config.clipvalue:
            torch.nn.utils.clip_grad_value_(variables, self.gradient_clipping_config.clipvalue)

    @classmethod
    def write_eval_summary(
        cls,
        summary_writer,
        metrics,
        step,
    ):
        if not summary_writer:
            return

        for feature_name, output_feature in metrics.items():
            for metric_name, metrics in output_feature.items():
                if metrics:
                    metric_tag = f"{feature_name}/epoch_{metric_name}"
                    metric_val = metrics[-1][-1]
                    summary_writer.add_scalar(metric_tag, metric_val, global_step=step)
        summary_writer.flush()

    @classmethod
    def write_step_summary(
        cls, train_summary_writer, combined_loss, all_losses, step, used_tokens, total_tokens_used, learning_rate=None
    ):
        if not train_summary_writer:
            return

        # token information.
        train_summary_writer.add_scalar("tokens/tokens", used_tokens, global_step=step)
        train_summary_writer.add_scalar("tokens/total_tokens_used", total_tokens_used, global_step=step)

        # combined loss
        train_summary_writer.add_scalar("combined/step_training_loss", combined_loss, global_step=step)

        # all other losses
        for feature_name, loss in all_losses.items():
            loss_tag = f"{feature_name}/step_training_loss"
            train_summary_writer.add_scalar(loss_tag, loss.detach().float(), global_step=step)

        if learning_rate:
            train_summary_writer.add_scalar("combined/step_learning_rate", learning_rate, global_step=step)

        # Log CUDA memory stats.
        if torch.cuda.is_available() and torch.cuda.device_count() > 0 and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            for i in range(torch.cuda.device_count()):
                device = torch.device(f"cuda:{i}")
                memory_stats = torch.cuda.memory_stats(device=device)
                gb_memory_stats = {k: v / (1000**3) for k, v in memory_stats.items()}
                # Allocated bytes.
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/allocated_gb.all.current",
                    gb_memory_stats["allocated_bytes.all.current"],
                    global_step=step,
                )
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/allocated_gb.all.peak",
                    gb_memory_stats["allocated_bytes.all.peak"],
                    global_step=step,
                )
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/allocated_gb.all.allocated",
                    gb_memory_stats["allocated_bytes.all.allocated"],
                    global_step=step,
                )
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/allocated_gb.all.freed",
                    gb_memory_stats["allocated_bytes.all.freed"],
                    global_step=step,
                )

                # Reserved bytes.
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/reserved_gb.all.current",
                    gb_memory_stats["reserved_bytes.all.current"],
                    global_step=step,
                )
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/reserved_gb.all.peak", gb_memory_stats["reserved_bytes.all.peak"], global_step=step
                )
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/reserved_gb.all.allocated",
                    gb_memory_stats["reserved_bytes.all.allocated"],
                    global_step=step,
                )
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/reserved_gb.all.freed",
                    gb_memory_stats["reserved_bytes.all.freed"],
                    global_step=step,
                )

                # Active bytes.
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/active_gb.all.current",
                    gb_memory_stats["active_bytes.all.current"],
                    global_step=step,
                )
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/active_gb.all.peak", gb_memory_stats["active_bytes.all.peak"], global_step=step
                )
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/active_gb.all.allocated",
                    gb_memory_stats["active_bytes.all.allocated"],
                    global_step=step,
                )
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/active_gb.all.freed", gb_memory_stats["active_bytes.all.freed"], global_step=step
                )

                # Global free memory.
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/global_free_memory_gb",
                    torch.cuda.mem_get_info(device=device)[0] / (1000**3),
                    global_step=step,
                )

                # Total memory occupied.
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/total_memory_occupied_gb",
                    torch.cuda.mem_get_info(device=device)[1] / (1000**3),
                    global_step=step,
                )

                # Total memory used.
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/total_memory_used_gb",
                    (torch.cuda.mem_get_info(device=device)[1] - torch.cuda.mem_get_info(device=device)[0]) / (1000**3),
                    global_step=step,
                )

                # Utilization.
                # https://pytorch.org/docs/stable/generated/torch.cuda.utilization.html#torch.cuda.utilization
                train_summary_writer.add_scalar(
                    f"cuda/device{i}/utilization",
                    torch.cuda.utilization(device=device),
                    global_step=step,
                )
        train_summary_writer.flush()

    def is_cpu_training(self):
        return torch.device(self.device) == torch.device("cpu")

    def tune_batch_size(
        self,
        config: ModelConfig | ModelConfigDict,
        training_set: Dataset,
        random_seed: int = default_random_seed,
        max_trials: int = 20,
        halving_limit: int = 3,
        snapshot_weights: bool = True,
        on_best_batch_size_updated: Callable[[int, float, int], None] | None = None,
        tune_for_training: bool = True,
        global_max_sequence_length: int | None = None,
    ) -> int:
        logger.info("Tuning batch size...")
        skip_save_model = self.skip_save_model
        skip_save_progress = self.skip_save_progress
        skip_save_log = self.skip_save_log
        # Set temporary values
        self.skip_save_model = True
        self.skip_save_progress = True
        self.skip_save_log = True

        # When training on CPU, larger batch sizes offer limited benefits due to lack of effective
        # parallelization within a batch. As such, to increase chances of stable training, we cap the maximum
        # batch size at MAX_CPU_BATCH_SIZE
        max_batch_size = (
            self.max_batch_size if torch.cuda.is_available() else min(self.max_batch_size, MAX_CPU_BATCH_SIZE)
        )

        if self.effective_batch_size != AUTO:
            # If an effective batch size is set, we must ensure that batch size tuning doesn't exceed it
            max_batch_size = min(self.effective_batch_size, max_batch_size)

        if not tune_for_training:
            # No need to save and restore model and optimizer states, as they aren't modified during predict
            snapshot_weights = False

        self.dist_model.train()  # Sets model training mode.
        self._set_optimizer_mode(is_training=True)
        evaluator = (
            self._create_batch_size_evaluator() if tune_for_training else self._create_predict_batch_size_evaluator()
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            if snapshot_weights:
                # Save a snapshot of the model and optimizer state to restore later, as they will be modified
                # when we call the train step as part of the auto-tuning. This is undesirable, particularly for
                # pretrained models.
                checkpoint = self.distributed.create_checkpoint_handle(
                    dist_model=self.dist_model, model=self.model, optimizer=self.optimizer, scheduler=self.scheduler
                )
                checkpoint.save(os.path.join(tmpdir, "latest.ckpt"), global_step=0)
            try:
                best_batch_size = evaluator.select_best_batch_size(
                    len(training_set), max_batch_size, max_trials, self.is_coordinator(), global_max_sequence_length
                )
                best_batch_size = self.distributed.broadcast_object(best_batch_size)

                if tune_for_training:
                    best_batch_size = round_down_to_divisor_of_effective_batch_size(
                        best_batch_size, self.effective_batch_size, self.distributed.size()
                    )
                    # Update batch size / gradient accumulation before preparing the trainer.
                    self.config.batch_size = best_batch_size
                    self.config.update_batch_size_grad_accum(self.distributed.size())
                    self.batch_size = self.config.batch_size
                    self.gradient_accumulation_steps = self.config.gradient_accumulation_steps

                return best_batch_size
            finally:
                # Restore original parameters to defaults
                self.skip_save_model = skip_save_model
                self.skip_save_progress = skip_save_progress
                self.skip_save_log = skip_save_log

                if snapshot_weights:
                    # Restore the model weights prior to batch size tuning to undo any updates made to the weights
                    if self.distributed.prepare_before_load():
                        # Some distributed strategies may need to re-init before loading the model
                        self.prepare()
                    self.resume_weights_and_optimizer(str(tmpdir), checkpoint)

    def _create_batch_size_evaluator(self) -> BatchSizeEvaluator:
        trainer = self

        class _TrainerBatchSizeEvaluator(BatchSizeEvaluator):
            def reset(self):
                trainer.model.reset_metrics()
                trainer.optimizer.zero_grad()

            def step(self, batch_size: int, global_max_sequence_length: int | None = None):
                trainer.distributed.set_batch_size(trainer.dist_model, batch_size)
                inputs = {
                    input_feature_name: input_feature.create_sample_input(batch_size=batch_size).to(trainer.device)
                    for input_feature_name, input_feature in trainer.model.input_features.items()
                }
                targets = {
                    output_feature_name: output_feature.create_sample_output(batch_size=batch_size).to(trainer.device)
                    for output_feature_name, output_feature in trainer.model.output_features.items()
                }
                trainer.train_step(inputs, targets)

        return _TrainerBatchSizeEvaluator()

    def _create_predict_batch_size_evaluator(self) -> BatchSizeEvaluator:
        trainer = self

        class _PredictBatchSizeEvaluator(BatchSizeEvaluator):
            def reset(self):
                trainer.model.reset_metrics()
                trainer.optimizer.zero_grad()

            def step(self, batch_size: int, global_max_sequence_length: int | None = None):
                trainer.distributed.set_batch_size(trainer.dist_model, batch_size)
                inputs = {
                    input_feature_name: input_feature.create_sample_input(batch_size=batch_size).to(trainer.device)
                    for input_feature_name, input_feature in trainer.model.input_features.items()
                }
                targets = {
                    output_feature_name: output_feature.create_sample_output(batch_size=batch_size).to(trainer.device)
                    for output_feature_name, output_feature in trainer.model.output_features.items()
                }
                with torch.no_grad():
                    trainer.dist_model((inputs, targets))

        return _PredictBatchSizeEvaluator()

    def run_evaluation(
        self,
        training_set,
        validation_set,
        test_set,
        progress_tracker: ProgressTracker,
        train_summary_writer,
        validation_summary_writer,
        test_summary_writer,
        model_hyperparameters_path,
        output_features,
        metrics_names,
        save_path,
        loss: torch.Tensor,
        all_losses: dict[str, torch.Tensor],
        early_stopping_steps: int,
        checkpoint_manager: CheckpointManager,
    ) -> bool:
        """Runs evaluation over training, validation, and test sets.

        Also:
        - Prints results, saves results to the progress tracker.
        - Saves the model if the validation score is the best so far
        - If there is no validation set, the model is always saved.

        Returns whether the trainer should early stop, based on validation metrics history.
        """
        start_time = time.time()
        self.callback(lambda c: c.on_eval_start(self, progress_tracker, save_path))

        if self.is_coordinator():
            logger.info(f"\nRunning evaluation for step: {progress_tracker.steps}, epoch: {progress_tracker.epoch}")

        # ================ Eval ================
        # eval metrics on train
        self.eval_batch_size = max(self.eval_batch_size, progress_tracker.batch_size)

        if self.evaluate_training_set:
            # Run a separate pass over the training data to compute metrics
            self.evaluation(
                training_set, "train", progress_tracker.train_metrics, self.eval_batch_size, progress_tracker
            )
        else:
            # Use metrics accumulated during training
            metrics = self._pop_training_metrics()
            append_metrics(self.model, "train", metrics, progress_tracker.train_metrics, progress_tracker)

        self.write_eval_summary(
            summary_writer=train_summary_writer,
            metrics=progress_tracker.train_metrics,
            step=progress_tracker.steps,
        )

        if validation_set is not None:
            self.callback(lambda c: c.on_validation_start(self, progress_tracker, save_path))

            # eval metrics on validation set
            self.evaluation(
                validation_set,
                VALIDATION,
                progress_tracker.validation_metrics,
                self.eval_batch_size,
                progress_tracker,
            )

            # Only LLM trainers collect examples; don't leave header-only files behind for the other models.
            llm_eval_examples = pd.DataFrame(progress_tracker.llm_eval_examples or {})
            if not llm_eval_examples.empty:
                examples_directory = os.path.join(os.path.dirname(checkpoint_manager.directory), "llm_eval_examples")
                os.makedirs(examples_directory, exist_ok=True)
                examples_path = os.path.join(examples_directory, f"{progress_tracker.checkpoint_number}.csv")
                with open(examples_path, "w", encoding="utf-8") as outfile:
                    writer = csv.DictWriter(outfile, fieldnames=["inputs", "targets", "outputs"])
                    writer.writeheader()
                    writer.writerows(llm_eval_examples.to_dict(orient="records"))

            self.write_eval_summary(
                summary_writer=validation_summary_writer,
                metrics=progress_tracker.validation_metrics,
                step=progress_tracker.steps,
            )

            self.callback(lambda c: c.on_validation_end(self, progress_tracker, save_path))

        if test_set is not None:
            self.callback(lambda c: c.on_test_start(self, progress_tracker, save_path))

            # eval metrics on test set
            self.evaluation(test_set, TEST, progress_tracker.test_metrics, self.eval_batch_size, progress_tracker)

            self.write_eval_summary(
                summary_writer=test_summary_writer,
                metrics=progress_tracker.test_metrics,
                step=progress_tracker.steps,
            )

            self.callback(lambda c: c.on_test_end(self, progress_tracker, save_path))

        elapsed_time = (time.time() - start_time) * 1000.0

        if self.is_coordinator():
            logger.info(f"Evaluation took {time_utils.strdelta(elapsed_time)}\n")
            print_metrics_table(
                output_features,
                progress_tracker.train_metrics,
                progress_tracker.validation_metrics,
                progress_tracker.test_metrics,
            )

        # ================ Validation Logic ================
        should_break = False
        if validation_set is not None and validation_set.size > 0:
            should_break = self.check_progress_on_validation(
                progress_tracker,
                self.validation_field,
                self.validation_metric,
                save_path,
                model_hyperparameters_path,
                self.increase_batch_size_on_plateau,
                self.increase_batch_size_on_plateau_patience,
                self.increase_batch_size_on_plateau_rate,
                self.max_batch_size,
                self.increase_batch_size_eval_metric,
                self.increase_batch_size_eval_split,
                early_stopping_steps,
                self.skip_save_model,
                checkpoint_manager,
            )
        else:
            # There's no validation, so we save the model.
            if not self.skip_save_model:
                if self.is_coordinator():
                    logger.info("Saving model.\n")
                checkpoint_manager.save_best(progress_tracker.steps)
                self.callback(lambda c: c.on_save_best_checkpoint(self, progress_tracker, save_path))

        # Trigger eval end callback after any model weights save for complete checkpoint
        self.callback(lambda c: c.on_eval_end(self, progress_tracker, save_path))

        # Clear the CUDA cache to free up memory
        torch.cuda.empty_cache()

        return should_break

    def save_checkpoint(self, progress_tracker: ProgressTracker, save_path: str, checkpoint_manager: CheckpointManager):
        """Checkpoints the model, progress tracker, and invokes the checkpoint callback."""
        progress_tracker.increment_checkpoint()

        checkpoint_manager.save(progress_tracker.steps)
        if self.is_coordinator():
            progress_tracker.save(os.path.join(save_path, TRAINING_PROGRESS_TRACKER_FILE_NAME))

        # Callback that the checkpoint was reached, regardless of whether the model was evaluated.
        self.callback(lambda c: c.on_checkpoint(self, progress_tracker))

    def _create_summary_writers(self, tensorboard_log_dir, validation_set, test_set):
        """Create TensorBoard SummaryWriters for train/validation/test splits."""
        train_summary_writer = None
        validation_summary_writer = None
        test_summary_writer = None
        if self.is_coordinator() and not self.skip_save_log and tensorboard_log_dir:
            train_summary_writer = SummaryWriter(os.path.join(tensorboard_log_dir, TRAINING))
            if validation_set is not None and validation_set.size > 0:
                validation_summary_writer = SummaryWriter(os.path.join(tensorboard_log_dir, VALIDATION))
            if test_set is not None and test_set.size > 0:
                test_summary_writer = SummaryWriter(os.path.join(tensorboard_log_dir, TEST))
        return train_summary_writer, validation_summary_writer, test_summary_writer

    def _create_or_resume_progress_tracker(
        self, training_progress_tracker_path, training_checkpoints_path, checkpoint, output_features
    ):
        """Load an existing progress tracker if resuming, otherwise create a fresh one."""
        should_resume = self.resume and self.resume_files_exist(
            training_progress_tracker_path, training_checkpoints_path
        )
        should_resume = self.distributed.broadcast_object(should_resume, name="should_resume")

        if should_resume:
            try:
                progress_tracker = self.resume_training_progress_tracker(training_progress_tracker_path)
                self.resume_weights_and_optimizer(training_checkpoints_path, checkpoint)
                if self.is_coordinator():
                    logger.info("Resuming training from previous run.")
                return progress_tracker
            except (FileNotFoundError, OSError, RuntimeError):
                logger.warning("Could not load training checkpoint; starting fresh.", exc_info=True)
                if self.is_coordinator():
                    logger.info("Failed to resume training from previous run. Creating fresh model training run.")

        progress_tracker = get_new_progress_tracker(
            batch_size=self.batch_size,
            learning_rate=self.base_learning_rate,
            best_eval_metric_value=get_initial_validation_value(self.validation_metric),
            best_increase_batch_size_eval_metric=get_initial_validation_value(self.increase_batch_size_eval_metric),
            output_features=output_features,
        )
        if self.is_coordinator():
            logger.info("Creating fresh model training run.")
        return progress_tracker

    def create_checkpoint_handle(self):
        return self.distributed.create_checkpoint_handle(
            dist_model=self.dist_model, model=self.model, optimizer=self.optimizer, scheduler=self.scheduler
        )

    @_restore_signal_handlers()
    def train(
        self,
        training_set,
        validation_set=None,
        test_set=None,
        save_path=MODEL_FILE_NAME,
        return_state_dict: bool = False,
        **kwargs,
    ):
        """Trains a model with a set of hyperparameters listed below. Customizable.

        Args:
            training_set: The training set.
            validation_set: The validation dataset.
            test_set: The test dataset.
            save_path: The directory that will contain the saved model.
            return_state_dict: Whether to return the state dict of the model instead of the model itself.
        """
        # ====== General setup =======
        output_features = self.model.output_features

        # Only use signals when on the main thread to avoid issues with CherryPy
        # https://github.com/ludwig-ai/ludwig/issues/286
        if threading.current_thread() == threading.main_thread():
            # set the original sigint signal handler
            # as we want to restore it at the end of training
            self.original_sigint_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self.set_steps_to_1_or_quit)
            # SIGUSR1 → pause training after current batch; SIGUSR2 → resume.
            # On Windows, SIGUSR1/SIGUSR2 are not available — skip silently.
            if hasattr(signal, "SIGUSR1"):
                self._training_paused = False
                signal.signal(signal.SIGUSR1, self._handle_pause)
                signal.signal(signal.SIGUSR2, self._handle_resume)

        metrics_names = get_metric_names(output_features)

        # ====== Setup file names =======
        model_hyperparameters_path = None
        tensorboard_log_dir = None
        if self.is_coordinator():
            os.makedirs(save_path, exist_ok=True)
            model_hyperparameters_path = os.path.join(save_path, MODEL_HYPERPARAMETERS_FILE_NAME)
            tensorboard_log_dir = os.path.join(save_path, "logs")

        # Sync save_path across the workers
        save_path = self.distributed.broadcast_object(save_path or "")

        training_progress_tracker_path = None
        training_checkpoints_path = None
        if save_path:
            training_progress_tracker_path = os.path.join(save_path, TRAINING_PROGRESS_TRACKER_FILE_NAME)
            training_checkpoints_path = os.path.join(save_path, TRAINING_CHECKPOINTS_DIR_PATH)

        self.callback(
            lambda c: c.on_trainer_train_setup(self, save_path, self.is_coordinator()), coordinator_only=False
        )

        # ====== Setup session =======
        checkpoint = self.create_checkpoint_handle()
        model_soup_top_k = (
            getattr(self.config, "model_soup_top_k", 0) if getattr(self.config, "model_soup", None) else 0
        )
        checkpoint_manager = CheckpointManager(
            checkpoint, training_checkpoints_path, device=self.device, top_k=model_soup_top_k
        )

        # ====== Setup Tensorboard writers =======
        train_summary_writer, validation_summary_writer, test_summary_writer = self._create_summary_writers(
            tensorboard_log_dir, validation_set, test_set
        )

        # ================ Resume logic ================
        self.callback(lambda c: c.on_resume_training(self.is_coordinator()))
        progress_tracker = self._create_or_resume_progress_tracker(
            training_progress_tracker_path, training_checkpoints_path, checkpoint, output_features
        )

        # Distributed: broadcast initial variable states from rank 0 to all other processes.
        # This is necessary to ensure consistent initialization of all workers when
        # training is started with random weights or restored from a checkpoint.
        self.distributed.sync_model(self.dist_model)
        self.distributed.sync_optimizer(self.optimizer)
        self.scheduler.load_state_dict(self.distributed.broadcast_object(self.scheduler.state_dict()))

        if progress_tracker.steps == 0:
            self._align_encoders(training_set)
        self._initialize_anomaly_centers(training_set)

        # Set the batch size in case it was modified during auto-tuning
        self.distributed.set_batch_size(self.dist_model, self.batch_size)

        set_random_seed(self.random_seed)

        if self.enable_profiling:
            logger.warning("Full torch profiler is enabled. Training may be significantly slower.")
            profiler = torch.profiler.profile(
                schedule=torch.profiler.schedule(
                    wait=self.config.profiler.wait,
                    warmup=self.config.profiler.warmup,
                    active=self.config.profiler.active,
                    repeat=self.config.profiler.repeat,
                ),
                on_trace_ready=torch.profiler.tensorboard_trace_handler(os.path.join(tensorboard_log_dir, "profiling")),
                record_shapes=True,
                with_stack=True,
                profile_memory=True,
            )
        else:
            profiler = None

        try:
            with training_set.initialize_batcher(
                batch_size=self.batch_size,
                should_shuffle=self.should_shuffle,
                random_seed=self.random_seed,
                distributed=self.distributed,
                ignore_last=True,
                augmentation_pipeline=self.model.get_augmentation_pipelines(),
            ) as batcher:
                # ================ Training Loop ================
                self.steps_per_epoch = batcher.steps_per_epoch
                self.total_steps = get_total_steps(self.epochs, batcher.steps_per_epoch, self.train_steps)
                # Expose progress information on the progress tracker for callbacks and Studio.
                progress_tracker.steps_per_epoch = self.steps_per_epoch
                progress_tracker.total_steps = self.total_steps
                progress_tracker.training_start_time = time.monotonic()
                # NOTE(geoffrey): this ensures that the total number of epochs coincides with the number of
                # times `batcher.set_epoch` is called.
                old_epochs = self.epochs
                self.epochs = math.ceil(self.total_steps / self.steps_per_epoch)
                if old_epochs != self.epochs:
                    logger.warning(
                        f"The number of epochs has been adjusted from config-specified {old_epochs} "
                        f"to {self.epochs} to match the total number of steps."
                    )

                # Get the terminal steps per checkpoint.
                final_steps_per_checkpoint = get_final_steps_per_checkpoint(
                    batcher.steps_per_epoch,
                    self.steps_per_checkpoint,
                    self.checkpoints_per_epoch,
                    self.is_coordinator(),
                )
                final_steps_per_checkpoint = min(final_steps_per_checkpoint, self.total_steps)
                early_stopping_steps = final_steps_per_checkpoint * self.early_stop
                if not self.skip_save_progress:
                    self.total_expected_checkpoints = get_total_expected_checkpoints(
                        self.total_steps, final_steps_per_checkpoint, self.epochs
                    )

                # Fit the learning rate schedule to the steps of this run, and continue it if the run was resumed.
                self.scheduler.set_steps(
                    steps_per_checkpoint=final_steps_per_checkpoint,
                    total_steps=self.total_steps,
                    completed_steps=progress_tracker.steps,
                )

                if self.is_coordinator():
                    logger.info(
                        f"Training for {self.total_steps} step(s), approximately "
                        f"{int(self.total_steps / batcher.steps_per_epoch)} epoch(s)."
                    )
                    if self.early_stop < 0:
                        logger.info("Early stopping policy: None")
                    else:
                        logger.info(
                            f"Early stopping policy: {self.early_stop} round(s) of evaluation, or "
                            f"{early_stopping_steps} step(s), approximately "
                            f"{int(early_stopping_steps / batcher.steps_per_epoch)} epoch(s).\n"
                        )
                    logger.info(f"Starting with step {progress_tracker.steps}, epoch: {progress_tracker.epoch}")

                progress_bar_config = {
                    "desc": "Training",
                    "initial": progress_tracker.steps,
                    "total": self.total_steps,
                    "disable": is_progressbar_disabled(),
                    "file": sys.stdout,
                }
                progress_bar = LudwigProgressBar(self.report_tqdm_to_ray, progress_bar_config, self.is_coordinator())

                if profiler:
                    profiler.start()

                while progress_tracker.steps < self.total_steps:
                    # note that batch size may change over epochs
                    batcher.set_epoch(progress_tracker.epoch, progress_tracker.batch_size)

                    # epoch init
                    start_time = time.time()

                    # Reset the metrics at the start of the next epoch
                    self.dist_model.train()  # Sets model to training mode.
                    self.model.reset_metrics()

                    self.callback(lambda c: c.on_epoch_start(self, progress_tracker, save_path))

                    # Trains over a full epoch of data or up to the last training step, whichever is sooner.
                    should_break, has_nan_or_inf_tensors = self._train_loop(
                        batcher,
                        progress_tracker,
                        save_path,
                        train_summary_writer,
                        progress_bar,
                        training_set,
                        validation_set,
                        test_set,
                        start_time,
                        validation_summary_writer,
                        test_summary_writer,
                        model_hyperparameters_path,
                        output_features,
                        metrics_names,
                        checkpoint_manager,
                        final_steps_per_checkpoint,
                        early_stopping_steps,
                        profiler,
                    )
                    self._set_optimizer_mode(is_training=False)
                    if self.is_coordinator():
                        # ========== Save training progress ==========
                        logger.debug(
                            f"Epoch {progress_tracker.epoch} took: "
                            f"{time_utils.strdelta((time.time() - start_time) * 1000.0)}."
                        )

                    # Skip saving progress if we're not saving the model. We should do this so as to not overwrite the
                    # best model checkpoint from the previous round of evaluation so that the previous best model
                    # weights can be used for inference instead of the current weights which are in a bad state.
                    if has_nan_or_inf_tensors:
                        break

                    if not self.skip_save_progress:
                        self.save_checkpoint(progress_tracker, save_path, checkpoint_manager)

                    if not self.skip_save_model and self.skip_all_evaluation:
                        # All evaluation was skipped, so save the current step as the best so far.
                        checkpoint_manager.save_best(progress_tracker.steps)

                    # Early stop if needed.
                    if should_break:
                        break
        finally:
            # ================ Finished Training ================
            self.callback(
                lambda c: c.on_trainer_train_teardown(self, progress_tracker, save_path, self.is_coordinator()),
                coordinator_only=False,
            )

            # Deactivate any forward hooks for the model used at training time.
            self.compiled_model._deactivate_forward_hooks()

            # Stop the profiler.
            if profiler:
                profiler.stop()

            # Close the summary writers.
            if train_summary_writer is not None:
                train_summary_writer.close()
            if validation_summary_writer is not None:
                validation_summary_writer.close()
            if test_summary_writer is not None:
                test_summary_writer.close()

            if not self.skip_save_model and self.skip_all_evaluation and not has_nan_or_inf_tensors:
                # All evaluation was skipped, so save the current step as the best so far.
                checkpoint_manager.save_best(progress_tracker.steps)

            if not self.skip_save_progress:
                checkpoint_manager.close()

        self._completed_epochs = progress_tracker.epoch

        # Load the best weights from saved checkpoint, optionally applying model soup
        soup_state_dict = self._get_model_soup(checkpoint_manager, validation_set)
        state_dict = None
        if self.distributed.is_coordinator():
            if not self.skip_save_model:
                state_dict = soup_state_dict or checkpoint_manager.get_best_checkpoint_state_for_inference(
                    self.return_device
                )
                if not state_dict:
                    error_message = "Training ran into an error. No checkpoint was saved."
                    if has_nan_or_inf_tensors:
                        error_message += (
                            " This is because training was terminated early due to the presence of NaN or "
                            "Inf values in the model weights before a single valid checkpoint could be saved."
                        )
                    raise RuntimeError(error_message)
                if not return_state_dict:
                    if self.distributed.is_model_parallel():
                        # Assume the full weights cannot fit in memory on GPU
                        self.model = self.model.cpu()

                    # For a full explanation of this 8-bit workaround, see https://github.com/ludwig-ai/ludwig/pull/3606
                    # TODO (jeffkinnison): Determine why `SCB` and `CB` are deleted from parameter state
                    quantization = get_quantization(self.model.config_obj)
                    uses_quantization = bool(quantization) if not isinstance(quantization, list) else any(quantization)
                    if uses_quantization and 8 in quantization:
                        # If the model was previously placed on GPU, 8-bit parameter state will be updated with several
                        # matrices containing quantization information. These are recorded matrices are recorded in the
                        # training checkpoint state dicts, but do not necessarily exist in the parameter object, leading
                        # to a RuntimeError in `load_state_dict`. Explicitly call `model.cuda()` to make sure the
                        # matrices are part of model state. This workaround is necessary because the matrices are
                        # deleted during the model's forward pass.
                        if self.model.config_obj.model_type == MODEL_LLM and self.model.model.device.type == "cuda":
                            self.model.model.cuda()
                        elif self.model.config_obj.model_type == MODEL_ECD and self.model.device.type == "cuda":
                            self.model.cuda()
                        _, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
                        only_weights_format_keys = ["weights_format" in k for k in unexpected_keys]

                        # bitsandbytes adds a number of `weights_format` metadata fields to the state dict in
                        # `Linear8bitLt._save_to_state_dict`. These contain information about how the 8-bit tensors
                        # are tiled, but the fields themselves never exist in the module and get returned as unexpected
                        # keys when loading the state dict. The
                        if unexpected_keys and not only_weights_format_keys:
                            raise RuntimeError(
                                f"Unexpected keys found in state dict: {unexpected_keys}.\n"
                                "This may indicate a model architecture mismatch between checkpoint and current model."
                            )
                    else:
                        _, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
                        if unexpected_keys:
                            raise RuntimeError(
                                f"Unexpected keys found in state dict: {unexpected_keys}.\n"
                                "This may indicate a model architecture mismatch between checkpoint and current model."
                            )
            elif return_state_dict:
                state_dict = self.model.cpu().state_dict()

        # When running with Ray, we only need to return the state dict, as it's faster and cheaper to send the
        # state dict over the network than to load the model state here, serialize it back to a state dict, then
        # load it back on the head node.
        return_value = self.model if not return_state_dict else state_dict

        return (
            return_value,
            progress_tracker.train_metrics,
            progress_tracker.validation_metrics,
            progress_tracker.test_metrics,
        )

    def _train_loop(
        self,
        batcher,
        progress_tracker: ProgressTracker,
        save_path,
        train_summary_writer,
        progress_bar: LudwigProgressBar,
        training_set,
        validation_set,
        test_set,
        start_time,
        validation_summary_writer,
        test_summary_writer,
        model_hyperparameters_path,
        output_features,
        metrics_names,
        checkpoint_manager: CheckpointManager,
        final_steps_per_checkpoint: int,
        early_stopping_steps: int,
        profiler: torch.profiler.profile | None,
    ) -> tuple[bool, bool]:
        """Completes up to one epoch through the data.

        This function completes a single pass (epoch) through the training data and returns
        two boolean values:

        Returns:
            should_break (bool):
                Indicates whether the training loop should be terminated prematurely.

            has_nan_or_inf_tensors (bool):
                Indicates whether the model weights contain NaN or Inf values.
        """
        self.distributed.zero_grad(self.optimizer)
        self._accumulated_batches = 0
        should_break = False
        has_nan_or_inf_tensors = False
        while not batcher.last_batch() and progress_tracker.steps < self.total_steps and not should_break:
            progress_tracker.learning_rate = self.optimizer.param_groups[0]["lr"]
            self.callback(lambda c: c.on_batch_start(self, progress_tracker, save_path))

            # obtain batch
            batch = batcher.next_batch()

            # Flush pending gradients before a checkpoint, an epoch reset or the end of training.
            self._accumulated_batches += 1
            next_step = progress_tracker.steps + 1
            is_checkpoint_step = next_step % final_steps_per_checkpoint == 0
            is_epoch_end = batcher.last_batch()
            should_step = (
                self._accumulated_batches == self.gradient_accumulation_steps
                or is_checkpoint_step
                or is_epoch_end
                or next_step == self.total_steps
            )

            inputs, targets = self._batch_to_tensors(batch)

            self._set_optimizer_mode(is_training=True)
            loss, all_losses, used_tokens = self.train_step(inputs, targets, should_step=should_step, profiler=profiler)
            if should_step:
                self._accumulated_batches = 0

            # Update LR scheduler here instead of train loop to avoid updating during batch size tuning, etc.
            self.scheduler.step()

            progress_tracker.set_token_usage_for_this_step(used_tokens)

            if self.is_coordinator() and not self.skip_save_log:
                self.write_step_summary(
                    train_summary_writer=train_summary_writer,
                    combined_loss=loss.detach().float(),
                    all_losses=all_losses,
                    step=progress_tracker.steps,
                    used_tokens=used_tokens,
                    total_tokens_used=progress_tracker.total_tokens_used,
                    learning_rate=progress_tracker.learning_rate,
                )

            progress_tracker.steps += 1
            progress_bar.set_postfix({"loss": loss.detach().item()})
            progress_bar.update(1)
            if self.is_coordinator():
                logger.debug(
                    "training: completed batch %s memory used: %.2fMB",
                    progress_bar.total_steps,
                    psutil.Process(os.getpid()).memory_info()[0] / 1e6,
                )

            # Executing `on_batch_end` before `run_evaluation` enables accurate batch duration measurements.
            self.callback(lambda c: c.on_batch_end(self, progress_tracker, save_path, sync_step=should_step))

            # Increment epoch before evaluation so metrics are reported with the correct epoch number.
            if is_epoch_end:
                progress_tracker.epoch += 1

            if is_checkpoint_step:
                should_break, has_nan_or_inf_tensors = self._eval_and_checkpoint(
                    loss=loss,
                    all_losses=all_losses,
                    training_set=training_set,
                    validation_set=validation_set,
                    test_set=test_set,
                    progress_tracker=progress_tracker,
                    train_summary_writer=train_summary_writer,
                    validation_summary_writer=validation_summary_writer,
                    test_summary_writer=test_summary_writer,
                    model_hyperparameters_path=model_hyperparameters_path,
                    output_features=output_features,
                    metrics_names=metrics_names,
                    save_path=save_path,
                    early_stopping_steps=early_stopping_steps,
                    checkpoint_manager=checkpoint_manager,
                )
                if has_nan_or_inf_tensors:
                    return True, has_nan_or_inf_tensors

            if is_epoch_end:
                self.callback(lambda c: c.on_epoch_end(self, progress_tracker, save_path))

        return should_break, has_nan_or_inf_tensors

    def _batch_to_tensors(self, batch) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Convert a raw data batch to input and target tensors on the training device."""
        inputs = {
            i_feat.feature_name: copy_to_tensor(batch[i_feat.proc_column], self.device)
            for i_feat in self.model.input_features.values()
        }
        targets = {
            o_feat.feature_name: copy_to_tensor(batch[o_feat.proc_column], self.device)
            for o_feat in self.model.output_features.values()
        }
        return inputs, targets

    def _eval_and_checkpoint(
        self,
        loss: torch.Tensor,
        all_losses: dict[str, torch.Tensor],
        training_set,
        validation_set,
        test_set,
        progress_tracker: ProgressTracker,
        train_summary_writer,
        validation_summary_writer,
        test_summary_writer,
        model_hyperparameters_path: str,
        output_features,
        metrics_names,
        save_path: str,
        early_stopping_steps: int,
        checkpoint_manager: CheckpointManager,
    ) -> tuple[bool, bool]:
        """Run evaluation and save a checkpoint at a checkpoint boundary step.

        Returns:
            (should_break, has_nan_or_inf_tensors) — both trigger training termination when True.
        """
        self._set_optimizer_mode(is_training=False)
        has_nan_or_inf_tensors = self._has_nan_or_inf_weights(self.dist_model)
        if has_nan_or_inf_tensors:
            return False, has_nan_or_inf_tensors

        if not self.skip_all_evaluation:
            should_break = self.run_evaluation(
                training_set,
                validation_set,
                test_set,
                progress_tracker,
                train_summary_writer,
                validation_summary_writer,
                test_summary_writer,
                model_hyperparameters_path,
                output_features,
                metrics_names,
                save_path,
                loss,
                all_losses,
                early_stopping_steps,
                checkpoint_manager,
            )
        else:
            should_break = False

        if not self.skip_save_progress:
            self.save_checkpoint(progress_tracker, save_path, checkpoint_manager)

        return should_break, has_nan_or_inf_tensors

    def _has_nan_or_inf_weights(self, model: torch.nn.Module) -> bool:
        """Check for NaN or infinity (inf) values in the weights (parameters and buffers) of a PyTorch model in a
        local or distributed training environment. It is called to ensure the model's numerical stability during
        training. It works for both model parallel and data parallel training.

        This function recursively inspects the model's parameters and buffers to identify NaN or inf values. It
        communicates and aggregates the results across all distributed processes using the `all_reduce` operation. If
        any process finds NaN or inf values, it is considered a critical error, and the main coordinator process will
        return True to halt training in the main training loop.

        Parameters:
            model (torch.nn.Module): The PyTorch model to check for NaN or inf weights.

        Returns:
            bool: Returns True if any NaN or inf tensors are found in the model's weights. Otherwise, returns False.
        """
        local_has_nan_or_inf = contains_nan_or_inf_tensors(model)

        # Use all_reduce to aggregate local_has_nan across all processes and sum the result into global_has_nan, which
        # will be a tensor with a single element on all processes after the all_reduce operation.
        global_has_nan_or_inf = torch.tensor(int(local_has_nan_or_inf), device=self.device)
        self.distributed.allreduce(global_has_nan_or_inf)

        # The main coordinator process will raise a runtime error if any of the processes found NaN or inf weights.
        if self.distributed.local_rank() == 0:
            if global_has_nan_or_inf.item() > 0:
                logger.warning("NaN or inf tensors found in the model. Stopping training.")
                return True
            return False

    def _get_model_soup(self, checkpoint_manager: CheckpointManager, validation_set) -> dict | None:
        """Returns the averaged weights of the best checkpoints, or None if there are not at least two of them."""
        strategy = getattr(self.config, "model_soup", None)
        if not strategy or self.skip_save_model or len(checkpoint_manager.top_k_entries) < 2:
            return None
        state_dicts = checkpoint_manager.get_top_k_state_dicts(self.return_device) if self.is_coordinator() else None
        if strategy == "uniform":
            return uniform_soup(state_dicts) if state_dicts else None

        # All workers have to take part in the evaluations, but only the coordinator may have the files.
        state_dicts = self.distributed.broadcast_object(state_dicts)
        if not state_dicts:
            return None
        predictor = Predictor(
            self.dist_model,
            batch_size=self.eval_batch_size,
            distributed=self.distributed,
            report_tqdm_to_ray=self.report_tqdm_to_ray,
            model=self.model,
        )

        def evaluate() -> float:
            metrics, _ = predictor.batch_evaluation(validation_set, dataset_name="model soup")
            return metrics[self.validation_field][self.validation_metric]

        return greedy_soup(state_dicts, self.model, evaluate, is_minimized(self.validation_metric))

    def _align_encoders(self, training_set) -> None:
        """Trains the encoders to give the features of the same example similar embeddings, before the main training.

        It is the contrastive loss of CLIP between all pairs of input features. The projections into the shared space are
        only used here.
        """
        num_epochs = self.config.contrastive_pretrain_epochs
        if num_epochs == 0:
            return
        parameters = [p for p in self.model.input_features.parameters() if p.requires_grad]
        if not parameters:
            logger.warning("`contrastive_pretrain_epochs` has no effect, because no encoder has trainable parameters.")
            return

        # The prefix avoids conflicts of feature names with the attributes of modules.
        alignment_loss = ContrastiveAlignmentLoss(
            {f"input_{name}": feature.output_shape[-1] for name, feature in self.model.input_features.items()},
            projection_dim=self.config.contrastive_pretrain_projection_dim,
            temperature=self.config.contrastive_pretrain_temperature,
            learnable_temperature=self.config.contrastive_pretrain_learnable_temperature,
        ).to(self.device)
        for parameter in alignment_loss.parameters():
            self.distributed.broadcast(parameter.data)
        parameters += alignment_loss.parameters()
        optimizer = torch.optim.Adam(parameters, lr=self.base_learning_rate)

        was_training = self.model.training
        self.model.train()
        with training_set.initialize_batcher(
            batch_size=self.batch_size,
            should_shuffle=self.should_shuffle,
            random_seed=self.random_seed,
            distributed=self.distributed,
            ignore_last=True,
            augmentation_pipeline=self.model.get_augmentation_pipelines(),
        ) as batcher:
            for epoch in range(num_epochs):
                batcher.set_epoch(epoch, self.batch_size)
                losses = []
                while not batcher.last_batch():
                    inputs, _ = self._batch_to_tensors(batcher.next_batch())
                    embeddings = {}
                    for name, encoder_outputs in self.model.encode(inputs).items():
                        embedding = encoder_outputs[ENCODER_OUTPUT]
                        # Embeddings of sequences are averaged.
                        embeddings[f"input_{name}"] = (
                            embedding.flatten(1, -2).mean(1) if embedding.dim() > 2 else embedding
                        )
                    loss = alignment_loss(embeddings)
                    optimizer.zero_grad()
                    loss.backward()
                    if self.distributed.size() > 1:
                        # The encoders run without the wrapper of the model that averages the gradients.
                        for parameter in parameters:
                            if parameter.grad is not None:
                                parameter.grad = self.distributed.allreduce(parameter.grad) / self.distributed.size()
                    optimizer.step()
                    losses.append(loss.detach())
                if losses and self.is_coordinator():
                    logger.info(
                        f"Contrastive pre-alignment, epoch {epoch + 1} of {num_epochs}: "
                        f"loss {torch.stack(losses).mean().item():.4f}"
                    )
        self.model.zero_grad()
        self.model.train(was_training)

    def _initialize_anomaly_centers(self, training_set) -> None:
        """Sets the center of each anomaly output feature that has none yet to the mean of its decoder inputs."""
        features = [
            of for of in self.model.output_features.values() if of.type() == ANOMALY and not of.is_center_initialized
        ]
        if not features:
            return
        sums = [torch.zeros_like(of.decoder_obj.center) for of in features]
        counts = [torch.zeros(1, device=self.device) for _ in features]
        num_labeled_anomalies = [torch.zeros(1, device=self.device) for _ in features]
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            with training_set.initialize_batcher(
                batch_size=self.batch_size, should_shuffle=False, distributed=self.distributed
            ) as batcher:
                while not batcher.last_batch():
                    inputs, targets = self._batch_to_tensors(batcher.next_batch())
                    outputs = self.model(inputs)
                    for index, of in enumerate(features):
                        hidden = get_output_feature_tensor(outputs, of.feature_name, LAST_HIDDEN)
                        is_anomaly = targets[of.feature_name] == 1
                        num_labeled_anomalies[index] += is_anomaly.sum()
                        hidden = hidden[~is_anomaly]  # labeled anomalies are not what is normal
                        sums[index] += hidden.sum(dim=0)
                        counts[index] += len(hidden)
        self.model.train(was_training)

        def has_bias(*modules: torch.nn.Module) -> bool:
            return any(
                parameter.requires_grad and name.endswith("bias")
                for module in modules
                for name, parameter in module.named_parameters()
            )

        is_input_biased = has_bias(self.model.input_features, self.model.combiner)
        for of, total, count, num_anomalies in zip(features, sums, counts, num_labeled_anomalies, strict=True):
            total, count = self.distributed.allreduce(total), self.distributed.allreduce(count)
            num_anomalies = self.distributed.allreduce(num_anomalies)
            of.initialize_center(total / count.clamp(min=1))
            can_collapse = is_input_biased or (of.loss.type != "drocc" and has_bias(of.fc_stack))
            if can_collapse and not (of.loss.type == "deep_sad" and num_anomalies > 0) and self.is_coordinator():
                logger.warning(
                    f"The anomaly feature '{of.feature_name}' may stop to tell anomalies from normal examples in a long "
                    "training. Some layers have bias parameters, with which the model can learn to give "
                    "all examples the same score. The training loss does not show that. Check `anomaly_auroc` on a "
                    "validation set with labeled anomalies. To avoid it, use the `concat` combiner without layers, keep "
                    "`fc_use_bias: false` in the decoder, freeze "
                    "the encoders (`trainable: false`), or use the `deep_sad` loss with some labeled anomalies."
                )

    def train_online(self, dataset):
        self._initialize_anomaly_centers(dataset)
        self.dist_model.train()  # Sets model training mode.
        self._set_optimizer_mode(is_training=True)
        with dataset.initialize_batcher(
            batch_size=self.batch_size,
            should_shuffle=self.should_shuffle,
            distributed=self.distributed,
            ignore_last=True,
        ) as batcher:
            # training step loop
            progress_bar_config = {
                "desc": "Training online",
                "total": batcher.steps_per_epoch,
                "file": sys.stdout,
                "disable": is_progressbar_disabled(),
            }
            progress_bar = LudwigProgressBar(self.report_tqdm_to_ray, progress_bar_config, self.is_coordinator())

            while not batcher.last_batch():
                batch = batcher.next_batch()
                inputs, targets = self._batch_to_tensors(batch)

                self.train_step(
                    inputs,
                    targets,
                )

                progress_bar.update(1)

            progress_bar.close()
        self._set_optimizer_mode(is_training=False)
        return self.model

    @property
    def validation_field(self):
        return self._validation_field

    @property
    def validation_metric(self):
        return self._validation_metric

    @property
    def completed_epochs(self) -> int | None:
        return self._completed_epochs

    def evaluation(self, dataset, dataset_name, metrics_log, batch_size, progress_tracker):
        predictor = Predictor(
            self.dist_model,
            batch_size=batch_size,
            distributed=self.distributed,
            report_tqdm_to_ray=self.report_tqdm_to_ray,
            model=self.model,
        )
        metrics, _ = predictor.batch_evaluation(dataset, collect_predictions=False, dataset_name=dataset_name)

        return append_metrics(self.model, dataset_name, metrics, metrics_log, progress_tracker)

    def check_progress_on_validation(
        self,
        progress_tracker,
        validation_output_feature_name,
        validation_metric: str,
        save_path,
        model_hyperparameters_path,
        increase_batch_size_on_plateau,
        increase_batch_size_on_plateau_patience,
        increase_batch_size_on_plateau_rate,
        increase_batch_size_on_plateau_max,
        increase_batch_size_eval_metric,
        increase_batch_size_eval_split,
        early_stopping_steps: int,
        skip_save_model,
        checkpoint_manager: CheckpointManager,
    ) -> bool:
        """Checks the history of validation scores.

        Uses history of validation scores to reduce learning rate, increase batch size, and decide whether training
        should stop.

        Saves the model if scores have improved.

        Returns whether the model should stop training.
        """
        should_break = False
        improved_fn = get_improved_fn(validation_metric)

        all_validation_metrics = progress_tracker.validation_metrics[validation_output_feature_name]
        if not all_validation_metrics[validation_metric]:
            reported_metrics = sorted(name for name, values in all_validation_metrics.items() if values)
            raise ValueError(
                f"The validation metric `{validation_metric}` could not be computed for the output feature "
                f"`{validation_output_feature_name}`. Choose one of the metrics that this model reports: {reported_metrics}"
            )
        # The most recent validation_metric metric.
        eval_metric: TrainerMetric = all_validation_metrics[validation_metric][-1]
        eval_metric_value = eval_metric[-1]

        worst_metric_value = get_initial_validation_value(validation_metric)
        is_undefined = eval_metric_value != eval_metric_value
        if is_undefined:
            # NaN if the model diverged, or if the metric cannot be computed, such as ROC AUC with a single class. It is
            # never better than a number. As long as there was no number, the latest model is kept, so that one is saved.
            eval_metric_value = worst_metric_value
            if self.is_coordinator():
                logger.warning(
                    f"The metric '{validation_metric}' of '{validation_output_feature_name}' is not a number on the "
                    "validation set, so it cannot tell which model is the best."
                )
        is_only_choice = is_undefined and progress_tracker.best_eval_metric_value == worst_metric_value

        if is_only_choice or improved_fn(eval_metric_value, progress_tracker.best_eval_metric_value):
            previous_best_eval_metric_value = progress_tracker.best_eval_metric_value

            # Save the value, steps, epoch, and checkpoint number.
            progress_tracker.best_eval_metric_value = eval_metric_value
            progress_tracker.best_eval_metric_steps = progress_tracker.steps
            progress_tracker.best_eval_metric_epoch = progress_tracker.epoch
            progress_tracker.best_eval_metric_checkpoint_number = progress_tracker.checkpoint_number

            # Save best metrics for all data subsets.
            progress_tracker.best_eval_train_metrics = get_latest_metrics_dict(progress_tracker.train_metrics)
            progress_tracker.best_eval_validation_metrics = get_latest_metrics_dict(progress_tracker.validation_metrics)
            progress_tracker.best_eval_test_metrics = get_latest_metrics_dict(progress_tracker.test_metrics)

            if self.is_coordinator() and not is_undefined:
                logger.info(
                    f"Evaluation validation metric: '{validation_output_feature_name}' '{validation_metric}' improved."
                )
                absolute_eval_metric_value_change = round(
                    abs(previous_best_eval_metric_value - progress_tracker.best_eval_metric_value), 3
                )
                if is_minimized(validation_metric):
                    logger.info(
                        f"'{validation_output_feature_name}' '{validation_metric}' decreased by "
                        f"{absolute_eval_metric_value_change}."
                    )
                else:
                    logger.info(
                        f"'{validation_output_feature_name}' '{validation_metric}' increased by "
                        f"{absolute_eval_metric_value_change}."
                    )

            # Save the model.
            if not skip_save_model:
                logger.info("New best model saved.\n")
                checkpoint_manager.save_best(progress_tracker.steps)
                self.callback(lambda c: c.on_save_best_checkpoint(self, progress_tracker, save_path))

        # Models that are not better than the best one can still be among the best ones, which the model soup averages.
        if not skip_save_model and checkpoint_manager.top_k > 0 and not is_undefined:
            checkpoint_manager.save_top_k(progress_tracker.steps, eval_metric_value, is_minimized(validation_metric))

        last_improvement_in_steps = progress_tracker.steps - progress_tracker.best_eval_metric_steps
        progress_tracker.last_improvement_steps = last_improvement_in_steps

        if last_improvement_in_steps != 0 and self.is_coordinator():
            logger.info(
                f"Last improvement of {validation_output_feature_name} validation {validation_metric} happened "
                + f"{last_improvement_in_steps} step(s) ago.\n"
            )

        # ========== Learning Rate Schedule evaluation updates ========
        self.scheduler.eval_step(progress_tracker, validation_output_feature_name)

        # ========== Increase Batch Size Plateau logic =========
        if increase_batch_size_on_plateau > 0:
            self.increase_batch_size(
                progress_tracker,
                validation_output_feature_name,
                increase_batch_size_on_plateau,
                increase_batch_size_on_plateau_patience,
                increase_batch_size_on_plateau_rate,
                increase_batch_size_on_plateau_max,
                increase_batch_size_eval_metric,
                increase_batch_size_eval_split,
            )
            progress_tracker.last_increase_batch_size = (
                progress_tracker.steps - progress_tracker.last_increase_batch_size_steps
            )
            if (
                progress_tracker.last_increase_batch_size > 0
                and progress_tracker.last_increase_batch_size_eval_metric_improvement > 0
                and not progress_tracker.num_increases_batch_size >= increase_batch_size_on_plateau
                and not progress_tracker.batch_size >= increase_batch_size_on_plateau_max
            ):
                logger.info(
                    "Last batch size increase "
                    f"happened {progress_tracker.last_increase_batch_size} step(s) ago, "
                    f"improvement of {validation_output_feature_name} {increase_batch_size_eval_split} "
                    f"{increase_batch_size_eval_metric} happened "
                    f"{progress_tracker.last_increase_batch_size_eval_metric_improvement} step(s) ago."
                )

        # ========== Early Stop logic ==========
        # If any early stopping condition is satisfied, either lack of improvement for many steps, or via callbacks on
        # any worker, then trigger early stopping.
        early_stop_bool = 0 < early_stopping_steps <= last_improvement_in_steps
        if not early_stop_bool:
            for callback in self.callbacks:
                if callback.should_early_stop(self, progress_tracker, self.is_coordinator()):
                    early_stop_bool = True
                    break

        should_early_stop = torch.as_tensor([early_stop_bool], dtype=torch.int, device=self.device)
        should_early_stop = self.distributed.allreduce(should_early_stop)
        if should_early_stop.item():
            if self.is_coordinator():
                logger.info(
                    f"\nEARLY STOPPING due to lack of validation improvement. It has been {last_improvement_in_steps} "
                    "step(s) since last validation improvement."
                )
            should_break = True
        return should_break

    def set_steps_to_1_or_quit(self, signum, frame):
        """Custom SIGINT handler used to elegantly exit training.

        A single SIGINT will stop training after the next training step. A second SIGINT will stop training immediately.
        """
        if not self.received_sigint:
            self.total_steps = 1
            self.received_sigint = True
            logger.critical("\nReceived SIGINT, will finish this training step and then conclude training.")
            logger.critical("Send another SIGINT to immediately interrupt the process.")
        else:
            logger.critical("\nReceived a second SIGINT, will now quit")
            if self.original_sigint_handler:
                signal.signal(signal.SIGINT, self.original_sigint_handler)
            sys.exit(1)

    def _handle_pause(self, signum, frame):
        """SIGUSR1 handler: gracefully pause training after the current batch.

        Ludwig Studio sends SIGUSR1 to pause a run. Training resumes on SIGUSR2.
        """
        self._training_paused = True
        print("Ludwig: training paused (SIGUSR1). Send SIGUSR2 to resume.", flush=True)
        while self._training_paused:
            time.sleep(0.5)

    def _handle_resume(self, signum, frame):
        """SIGUSR2 handler: resume training paused by SIGUSR1."""
        self._training_paused = False
        print("Ludwig: training resumed (SIGUSR2).", flush=True)

    @staticmethod
    def resume_files_exist(
        training_progress_tracker_path: str,
        training_checkpoint_path: str,
    ) -> bool:
        missing_files = []
        # training_progress.json
        if not path_exists(training_progress_tracker_path):
            missing_files.append(training_progress_tracker_path)
        # latest.ckpt in training_checkpoints/
        latest_ckpt = os.path.join(training_checkpoint_path, "latest.ckpt")
        if not path_exists(latest_ckpt):
            missing_files.append(latest_ckpt)
        if missing_files:
            logger.warning(f"Could not find {missing_files} while trying to resume model training.")
            return False
        return True

    def resume_training_progress_tracker(self, training_progress_tracker_path):
        progress_tracker_dict = None
        if self.is_coordinator():
            logger.info(f"Loading progress tracker for model: {training_progress_tracker_path}")
            progress_tracker_dict = load_json(training_progress_tracker_path)

        logger.debug("Broadcasting model progress tracker dict to all workers")
        progress_tracker_dict = self.distributed.broadcast_object(
            progress_tracker_dict, name="broadcast_progress_tracker"
        )

        progress_tracker = ProgressTracker.load(progress_tracker_dict)
        return progress_tracker

    def resume_weights_and_optimizer(
        self,
        model_weights_progress_path: str,
        checkpoint: Checkpoint,
    ):
        CheckpointManager.load_latest_checkpoint(checkpoint, model_weights_progress_path, self.device)

    def increase_batch_size(
        self,
        progress_tracker: ProgressTracker,
        validation_output_feature_name: str,
        increase_batch_size_on_plateau: int,
        increase_batch_size_on_plateau_patience: int,
        increase_batch_size_on_plateau_rate: float,
        increase_batch_size_on_plateau_max: int,
        increase_batch_size_eval_metric: str = LOSS,
        increase_batch_size_eval_split: str = TRAINING,
    ):
        """Uses the progress tracker to determine if the batch size should be increased."""
        if (
            not progress_tracker.num_increases_batch_size >= increase_batch_size_on_plateau
            and not progress_tracker.batch_size == increase_batch_size_on_plateau_max
        ):
            if increase_batch_size_eval_split == TRAINING:
                split_metrics = progress_tracker.train_metrics
            elif increase_batch_size_eval_split == VALIDATION:
                split_metrics = progress_tracker.validation_metrics
            else:  # if increase_batch_size_eval_split == TEST:
                split_metrics = progress_tracker.test_metrics

            validation_metric = increase_batch_size_eval_metric
            last_metric = split_metrics[validation_output_feature_name][validation_metric][-1]
            last_metric_value = last_metric[-1]

            improved_fn = get_improved_fn(validation_metric)
            is_improved = improved_fn(last_metric_value, progress_tracker.best_increase_batch_size_eval_metric)
            if is_improved:
                # We update the best metric value and set it to the current one, and reset last
                # improvement step count
                progress_tracker.best_increase_batch_size_eval_metric = last_metric_value
                progress_tracker.last_increase_batch_size_eval_metric_improvement = 0
            else:
                progress_tracker.last_increase_batch_size_eval_metric_improvement += 1
                if not is_improved and (
                    # Batch size increase happened more than N steps ago
                    progress_tracker.last_increase_batch_size >= increase_batch_size_on_plateau_patience
                    and (
                        # No improvement of the evaluation metric since more than N steps ago
                        progress_tracker.last_increase_batch_size_eval_metric_improvement
                        >= increase_batch_size_on_plateau_patience
                    )
                ):
                    progress_tracker.batch_size = min(
                        int(increase_batch_size_on_plateau_rate * progress_tracker.batch_size),
                        increase_batch_size_on_plateau_max,
                    )

                    if self.is_coordinator():
                        logger.info(
                            f"PLATEAU REACHED, increasing batch size to {progress_tracker.batch_size} due to lack of "
                            f"improvement of {validation_output_feature_name} {increase_batch_size_eval_split} "
                            f"{validation_metric}."
                        )

                    progress_tracker.last_increase_batch_size_steps = progress_tracker.steps
                    progress_tracker.last_increase_batch_size = 0
                    progress_tracker.num_increases_batch_size += 1

                    if progress_tracker.num_increases_batch_size >= increase_batch_size_on_plateau:
                        if self.is_coordinator():
                            logger.info(
                                f"Batch size was already increased {progress_tracker.num_increases_batch_size} times, "
                                "not increasing it anymore."
                            )
                    elif progress_tracker.batch_size >= increase_batch_size_on_plateau_max:
                        if self.is_coordinator():
                            logger.info(
                                f"Batch size was already increased {progress_tracker.num_increases_batch_size} times, "
                                f"currently it is {progress_tracker.batch_size}, the maximum allowed."
                            )

    def is_coordinator(self):
        return self.distributed.rank() == 0

    @property
    def local_rank(self) -> int:
        return self.distributed.local_rank()

    def barrier(self):
        self.distributed.barrier()

    def callback(self, fn, coordinator_only=True):
        if not coordinator_only or self.is_coordinator():
            for callback in self.callbacks:
                fn(callback)

    @property
    def return_device(self):
        return self.device


class RemoteTrainer(Trainer):
    def __init__(self, gpus=None, gpu_memory_limit=None, allow_parallel_threads=True, **kwargs):
        super().__init__(**kwargs)

        # Only return results from rank 0 to reduce network overhead
        self.train = self.distributed.return_first(self.train)
        self.train_online = self.distributed.return_first(self.train_online)

    @property
    def return_device(self):
        # When returning the model weights from remote to driver, place them on CPU,
        # as the driver likely doesn't have a GPU.
        return "cpu"


learning_rate_scale_fns = {
    "linear": lambda n: n,
    "sqrt": lambda n: math.sqrt(n),
    "constant": lambda n: 1,
}

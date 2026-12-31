"""Alignment trainers for LLMs: DPO, KTO, ORPO and GRPO.

DPO, KTO and ORPO learn from preference data, GRPO from a reward function. In Ludwig's data model the input feature is
the prompt and the output feature is the response. The preference trainers read one more column of the dataset, named
in the trainer config (see ``ludwig.utils.preference_data``):

    model_type: llm
    input_features: [{name: prompt, type: text}]
    output_features: [{name: chosen, type: text}]
    trainer:
      type: dpo                  # or orpo; kto takes a boolean `label_column` instead
      rejected_column: rejected
      dpo_beta: 0.1
      dpo_loss_type: sigmoid     # or ipo
"""

import contextlib
import copy
import importlib
import logging
import sys
from abc import abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import torch
from transformers import GenerationConfig

from ludwig.constants import (
    COMBINED,
    IGNORE_INDEX_TOKEN_ID,
    LOGITS,
    LOSS,
    MIN_KTO_BATCH_SIZE,
    NAME,
    PROC_COLUMN,
    USED_TOKENS,
)
from ludwig.globals import is_progressbar_disabled
from ludwig.modules.dpo_loss import compute_token_log_probs, count_label_tokens, dpo_loss_from_log_probs
from ludwig.modules.preference_losses import estimate_kto_kl, grpo_loss, kto_loss, orpo_loss_from_log_probs
from ludwig.progress_bar import LudwigProgressBar
from ludwig.schema.trainer import DPOTrainerConfig, GRPOTrainerConfig, KTOTrainerConfig, ORPOTrainerConfig
from ludwig.trainers.registry import register_llm_trainer
from ludwig.trainers.trainer_llm import FineTuneTrainer, MAX_EVALUATION_EXAMPLES
from ludwig.types import FeatureConfigDict
from ludwig.utils.batch_size_tuner import BatchSizeEvaluator, LLMFinetuneTrainerBatchSizeEvaluator
from ludwig.utils.llm_utils import (
    generate_merged_ids,
    get_effective_generation_settings,
    get_remote_code_arguments,
    locate_targets,
    remove_left_padding,
)
from ludwig.utils.preference_data import get_preference_features
from ludwig.utils.torch_utils import copy_to_tensor, reg_loss
from ludwig.utils.trainer_utils import append_metrics

logger = logging.getLogger(__name__)


class AlignmentTrainer(FineTuneTrainer):
    """What the alignment trainers share: response log probs, a frozen reference model and the optimizer step.

    The reference is the model that training starts from. With an adapter, that is the model with the adapter disabled.
    Without one, it is a frozen copy.
    """

    _reference_model = None

    @property
    def needs_reference_model(self) -> bool:
        """Whether the loss compares the policy with a frozen reference model."""
        return True

    @property
    def keeps_starting_weights(self) -> bool:
        return self.needs_reference_model or super().keeps_starting_weights

    def _prepare_starting_weights(self, save_path: str | None) -> None:
        super()._prepare_starting_weights(save_path)
        # Copy the model before the parent restores a checkpoint: a resumed run must keep the original reference.
        if self.needs_reference_model:
            self._reference_model = None  # tuning the batch size may have copied other weights
            self._prepare_reference_model()

    def _prepare_reference_model(self) -> None:
        hf_model = self.model.model
        if hasattr(hf_model, "disable_adapter"):
            if getattr(self.model.config_obj.adapter, "pretrained_adapter_weights", None):
                logger.warning(
                    f"{self.config.type.upper()} uses the base model without its adapter as the reference, not the "
                    "model with the pretrained adapter weights it starts from. If those come from supervised "
                    "fine-tuning, merge them into the base model first to use that model as the reference."
                )
        elif self._reference_model is None:
            logger.info(f"{self.config.type.upper()}: no adapter, keeping a frozen copy of the model as reference.")
            reference = self.model.load_starting_model() if self.model.has_starting_weights else copy.deepcopy(hf_model)
            self._reference_model = reference.eval().requires_grad_(False)

    def _backward_and_step(self, loss: torch.Tensor, should_step: bool, profiler=None) -> None:
        """Backpropagates ``loss`` and, when ``should_step`` is set, applies one optimizer step.

        Args:
            loss: Scalar loss already divided by the gradient accumulation steps.
            should_step: Whether this micro-batch ends an accumulation window.
            profiler: Optional torch profiler to advance after the step.

        Example:
            >>> self._backward_and_step(loss, should_step=True)
        """
        if self.use_amp:
            self.scaler.scale(loss).backward()
        else:
            self.distributed.backward(loss, self.dist_model)

        if not should_step:
            return

        self.distributed.wait_optimizer_synced(self.optimizer)

        if self.use_amp:
            self.scaler.unscale_(self.optimizer)

        if self.distributed.allow_clip_gradients():
            self.clip_grads(self.dist_model.parameters())

        with self.distributed.prepare_optimizer_update(self.optimizer):
            if self.use_amp:
                self.scaler.step(self.optimizer)
            else:
                self.distributed.step(self.optimizer)

        if self.use_amp:
            self.scaler.update()

        self.distributed.zero_grad(self.optimizer)

        if profiler:
            profiler.step()

    @staticmethod
    def _left_pad(sequences: Sequence[torch.Tensor], pad_token_id: int | None) -> torch.Tensor:
        pad_value = pad_token_id if pad_token_id is not None else 0
        width = max(1, max(sequence.shape[0] for sequence in sequences))
        padded = torch.full((len(sequences), width), pad_value, dtype=torch.int64)
        for row, sequence in enumerate(sequences):
            if sequence.shape[0]:
                padded[row, -sequence.shape[0] :] = sequence.cpu()
        return padded

    @staticmethod
    def _sequence_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Prompt-learning adapters prepend virtual tokens to the logits; only the last ones line up with the labels.
        return compute_token_log_probs(logits[:, -labels.shape[1] :].float(), labels)

    def _reference_log_probs(
        self, merged_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Sequence log probs of the responses under the reference model, without gradients or dropout."""
        hf_model = self.model.model
        if hasattr(hf_model, "disable_adapter"):
            with hf_model.disable_adapter():
                return self._score_without_gradients(hf_model, merged_ids, attention_mask, labels)
        if self._reference_model is None:  # batch size tuning runs train steps before train()
            self._prepare_reference_model()
        return self._score_without_gradients(self._reference_model, merged_ids, attention_mask, labels)

    def _score_without_gradients(
        self, hf_model: torch.nn.Module, merged_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        was_training = hf_model.training
        hf_model.eval()
        try:
            with torch.no_grad():
                logits = hf_model(input_ids=merged_ids, attention_mask=attention_mask).logits
                return self._sequence_log_probs(logits, labels)
        finally:
            hf_model.train(was_training)


@dataclass
class PolicyResponses:
    """Responses scored by the model being trained.

    ``log_probs`` (summed) and ``token_counts`` have one entry per response; ``logits`` and ``labels`` cover the merged
    prompt + response sequences.
    """

    logits: torch.Tensor
    labels: torch.Tensor
    log_probs: torch.Tensor
    token_counts: torch.Tensor
    used_tokens: torch.Tensor


@dataclass
class PreferenceOutcome:
    """Loss of a batch, and the detached rewards of its preferred and dispreferred responses.

    ``num_correct`` out of ``num_compared`` preferences are already respected by the model.
    """

    loss: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    num_correct: torch.Tensor
    num_compared: int
    responses: PolicyResponses


class PreferenceMetrics:
    """Accumulates preference metrics over batches.

    Example:
        >>> metrics = PreferenceMetrics()
        >>> metrics.update(outcome)
        >>> sorted(metrics.compute())
        ['chosen_reward', 'loss', 'rejected_reward', 'reward_accuracy', 'reward_margin']
    """

    def __init__(self):
        self._totals = torch.zeros(7, dtype=torch.float64)

    def update(self, outcome: PreferenceOutcome) -> None:
        """Adds one batch, weighted by its number of examples."""
        self._totals += torch.tensor(
            [
                outcome.loss.item() * outcome.num_compared,
                outcome.num_compared,
                outcome.num_correct.item(),
                outcome.chosen_rewards.sum().item(),
                outcome.chosen_rewards.numel(),
                outcome.rejected_rewards.sum().item(),
                outcome.rejected_rewards.numel(),
            ],
            dtype=torch.float64,
        )

    def compute(self, reduce_sum: Callable[[torch.Tensor], torch.Tensor] = lambda totals: totals) -> dict[str, float]:
        """Returns the averages. A metric without examples, e.g. no undesirable response, is NaN.

        Args:
            reduce_sum: Sums the totals over the distributed workers.
        """
        loss, num_compared, num_correct, chosen, num_chosen, rejected, num_rejected = reduce_sum(self._totals)
        chosen_reward, rejected_reward = chosen / num_chosen, rejected / num_rejected
        return {
            LOSS: (loss / num_compared).item(),
            "chosen_reward": chosen_reward.item(),
            "rejected_reward": rejected_reward.item(),
            "reward_margin": (chosen_reward - rejected_reward).item(),
            "reward_accuracy": (num_correct / num_compared).item(),
        }


class PreferenceTrainer(AlignmentTrainer):
    """Base of the trainers that learn from a preference column next to the response (DPO, ORPO, KTO).

    Reports the preference loss as the loss of the output feature, so it selects checkpoints and drives early stopping,
    plus ``chosen_reward``, ``rejected_reward``, ``reward_margin`` and ``reward_accuracy``.
    """

    def __init__(self, *args, evaluation_only: bool = False, **kwargs):
        """
        Args:
            *args: Arguments of ``Trainer``.
            evaluation_only: Leave the model as it is, to call ``evaluate_dataset`` on a trained model. Training would
                wrap a merged model in a new adapter, and create an optimizer.
            **kwargs: Arguments of ``Trainer``.
        """
        self._evaluation_only = evaluation_only
        super().__init__(*args, **kwargs)
        self._training_metrics = PreferenceMetrics()
        self._warned_truncated_response = False

    def _prepare_model(self) -> None:
        if not self._evaluation_only:
            super()._prepare_model()

    def prepare(self):
        if self._evaluation_only:
            self.dist_model = self.compiled_model
        else:
            super().prepare()

    def _prepare_reference_model(self) -> None:
        if not self._evaluation_only:
            super()._prepare_reference_model()
        elif not hasattr(self.model.model, "disable_adapter"):
            logger.info(f"{self.config.type.upper()}: loading the model that training started from as reference.")
            self._reference_model = self.model.load_starting_model().eval().requires_grad_(False)

    @cached_property
    def preference_feature(self) -> FeatureConfigDict:
        """The preference column as preprocessed: rejected responses, or KTO labels."""
        return get_preference_features(self.model.config_obj.to_dict())[0]

    @abstractmethod
    def _compute_outcome(
        self, prompt_ids: torch.Tensor, response_ids: torch.Tensor, preferences: torch.Tensor
    ) -> PreferenceOutcome:
        """Computes the preference loss of a batch.

        Args:
            prompt_ids: [batch, prompt_len] left-padded prompts.
            response_ids: [batch, response_len] left-padded values of the output feature.
            preferences: Batch of the preference column.
        """

    @abstractmethod
    def _create_synthetic_preferences(self, response_ids: torch.Tensor) -> torch.Tensor:
        """Returns a preference column for a synthetic batch of responses, to tune the batch size."""

    def train(self, *args, **kwargs):
        self._training_metrics = PreferenceMetrics()  # drop the steps run to tune the batch size
        return super().train(*args, **kwargs)

    def train_step(self, inputs, targets, should_step=True, profiler=None):
        """Runs one preference optimization update.

        Args:
            inputs: Input feature name -> left-padded prompt token ids, [batch, prompt_len].
            targets: Output feature name -> left-padded response token ids, [batch, response_len], and preference
                column name -> its values.
            should_step: Whether to apply the optimizer after this micro-batch.
            profiler: Optional torch profiler.

        Returns:
            (loss, per-feature losses, used tokens), as for the other trainers.
        """
        with torch.amp.autocast("cuda") if self.use_amp else contextlib.nullcontext():
            with self.distributed.prepare_model_update(self.dist_model, should_step=should_step):
                outcome = self._compute_batch_outcome(inputs, targets)
                loss = outcome.loss
                if self.regularization_type is not None and self.regularization_lambda:
                    loss = loss + reg_loss(
                        self.model,
                        self.regularization_type,
                        l1=self.regularization_lambda,
                        l2=self.regularization_lambda,
                    )
                loss = loss / self.gradient_accumulation_steps

        self._backward_and_step(loss, should_step, profiler)
        if not self.evaluate_training_set:
            self._training_metrics.update(outcome)
        return loss, {}, outcome.responses.used_tokens

    def evaluation(self, dataset, dataset_name, metrics_log, batch_size, progress_tracker):
        """Evaluates the preference loss and metrics on a dataset, and logs them like any other metric."""
        metrics, progress_tracker.llm_eval_examples = self._evaluate(dataset, dataset_name, batch_size)
        return append_metrics(self.model, dataset_name, metrics, metrics_log, progress_tracker)

    def evaluate_dataset(self, dataset, batch_size: int) -> dict[str, dict[str, float]]:
        """Computes the preference loss and metrics on a dataset.

        Args:
            dataset: Preprocessed dataset that includes the preference column.
            batch_size: Number of prompts per batch.

        Returns:
            Output feature name -> metric name -> value, and the loss once more as the combined loss.

        Example:
            >>> trainer = DPOTrainer(config=model.config_obj.trainer, model=model, evaluation_only=True)
            >>> trainer.evaluate_dataset(test_set, batch_size=8)["chosen"]["reward_accuracy"]
            0.75
        """
        metrics, _ = self._evaluate(dataset, "", batch_size)
        return metrics

    def _evaluate(
        self, dataset, dataset_name: str, batch_size: int
    ) -> tuple[dict[str, dict[str, float]], dict[str, list[str]]]:
        """Returns the metrics by feature, and some decoded examples."""
        metrics = PreferenceMetrics()
        examples = {"inputs": [], "targets": [], "outputs": []}
        eval_steps = self.model.config_obj.trainer.eval_steps
        was_training = self.dist_model.training
        self.dist_model.eval()
        try:
            with (
                torch.no_grad(),
                dataset.initialize_batcher(batch_size, should_shuffle=False, distributed=self.distributed) as batcher,
            ):
                progress_bar_config = {
                    "desc": f"Evaluation {dataset_name: <5.5}",
                    "total": batcher.steps_per_epoch,
                    "file": sys.stdout,
                    "disable": is_progressbar_disabled(),
                    "position": 0,
                }
                progress_bar = LudwigProgressBar(self.report_tqdm_to_ray, progress_bar_config, self.is_coordinator())
                step = 0
                while not batcher.last_batch() and not (eval_steps and step >= eval_steps):
                    inputs, targets = self._batch_to_tensors(batcher.next_batch())
                    outcome = self._compute_batch_outcome(inputs, targets)
                    metrics.update(outcome)
                    self._collect_examples(examples, inputs, targets, outcome.responses)
                    progress_bar.update(1)
                    step += 1
                progress_bar.close()
        finally:
            self.dist_model.train(was_training)

        return self._metrics_by_feature(metrics), examples

    def _pop_training_metrics(self) -> dict[str, dict[str, float]]:
        metrics = self._metrics_by_feature(self._training_metrics)
        self._training_metrics = PreferenceMetrics()
        return metrics

    def _metrics_by_feature(self, metrics: PreferenceMetrics) -> dict[str, dict[str, float]]:
        feature_metrics = metrics.compute(
            lambda totals: self.distributed.allreduce(totals.to(self.device, torch.float32))
        )
        output_name = next(iter(self.model.output_features))
        return {output_name: feature_metrics, COMBINED: {LOSS: feature_metrics[LOSS]}}

    def _collect_examples(self, examples: dict[str, list[str]], inputs, targets, responses: PolicyResponses) -> None:
        """Decodes prompts, responses and the model's most likely token at each response position."""
        tokenizer = self.model.tokenizer
        prompt_ids = next(iter(inputs.values()))
        response_ids = targets[next(iter(self.model.output_features))]
        # DPO and ORPO score the chosen responses first, so the first rows line up with the output feature.
        num_examples = min(prompt_ids.shape[0], MAX_EVALUATION_EXAMPLES - len(examples["inputs"]))
        labels = responses.labels[:num_examples]
        predicted_ids = responses.logits[:num_examples, -labels.shape[1] :].argmax(dim=-1)
        for row in range(num_examples):
            predicted = predicted_ids[row, :-1][labels[row, 1:] != IGNORE_INDEX_TOKEN_ID]
            examples["inputs"].append(tokenizer.decode(prompt_ids[row], skip_special_tokens=True))
            examples["targets"].append(tokenizer.decode(response_ids[row], skip_special_tokens=True))
            examples["outputs"].append(tokenizer.decode(predicted, skip_special_tokens=True))

    def _batch_to_tensors(self, batch) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        inputs, targets = super()._batch_to_tensors(batch)
        proc_column = self.preference_feature[PROC_COLUMN]
        if proc_column not in batch:
            raise ValueError(
                f"The {self.config.type.upper()} trainer needs the column `{self.preference_feature[NAME]}`, but the "
                "dataset was preprocessed without it. Preprocess it with this model's config."
            )
        targets[self.preference_feature[NAME]] = copy_to_tensor(batch[proc_column], self.device)
        return inputs, targets

    def _compute_batch_outcome(self, inputs, targets) -> PreferenceOutcome:
        preference_name = self.preference_feature[NAME]
        if preference_name not in targets:
            raise ValueError(
                f"The {self.config.type.upper()} trainer needs targets for `{preference_name}`, got {list(targets)}."
            )
        # Preprocessing may store token ids in a narrow integer type; embeddings need int64.
        prompt_ids = next(iter(inputs.values())).long()
        response_ids = targets[next(iter(self.model.output_features))].long()
        return self._compute_outcome(prompt_ids, response_ids, targets[preference_name])

    def _score_responses(self, prompt_ids: torch.Tensor, response_ids: torch.Tensor) -> PolicyResponses:
        """Runs the model being trained on each prompt followed by its response."""
        input_name = next(iter(self.model.input_features))
        output_name = next(iter(self.model.output_features))
        outputs = self.dist_model(({input_name: prompt_ids}, {output_name: response_ids}))
        logits = next(value for key, value in outputs.items() if LOGITS in key)
        labels = self.model.model_targets
        token_counts = count_label_tokens(labels)
        if not self._warned_truncated_response and (token_counts == 0).any():
            logger.warning(
                "Some prompts fill `global_max_sequence_length`, so nothing of their response is left to learn from. "
                "Raise it, or lower the `max_sequence_length` of the prompt."
            )
            self._warned_truncated_response = True
        return PolicyResponses(
            logits=logits,
            labels=labels,
            log_probs=self._sequence_log_probs(logits, labels),
            token_counts=token_counts,
            used_tokens=outputs.get(USED_TOKENS, torch.tensor(0)),
        )

    def _score_pairs(
        self, prompt_ids: torch.Tensor, chosen_ids: torch.Tensor, rejected_ids: torch.Tensor
    ) -> PolicyResponses:
        """Scores the chosen responses, then the rejected ones, in a single forward pass.

        One pass, as in TRL: distributed wrappers do not support several forward passes per backward pass.
        """
        response_ids = self._left_pad([*chosen_ids, *rejected_ids], self.model.tokenizer.pad_token_id)
        return self._score_responses(prompt_ids.repeat(2, 1), response_ids.to(prompt_ids.device))

    def _create_batch_size_evaluator(self) -> BatchSizeEvaluator:
        return PreferenceBatchSizeEvaluator(self)


class PreferenceBatchSizeEvaluator(LLMFinetuneTrainerBatchSizeEvaluator):
    """Tunes the training batch size on synthetic batches that include the preference column."""

    def perform_step(self, inputs, targets):
        response_ids = targets[self.output_feature_name]
        preferences = self.trainer._create_synthetic_preferences(response_ids)
        super().perform_step(inputs, {**targets, self.trainer.preference_feature[NAME]: preferences})


class PairedPreferenceTrainer(PreferenceTrainer):
    """Base of the trainers that compare a chosen and a rejected response to the same prompt."""

    def _create_synthetic_preferences(self, response_ids: torch.Tensor) -> torch.Tensor:
        return response_ids.flip(dims=(1,))

    @staticmethod
    def _paired_outcome(loss, chosen_rewards, rejected_rewards, responses: PolicyResponses) -> PreferenceOutcome:
        return PreferenceOutcome(
            loss=loss,
            chosen_rewards=chosen_rewards,
            rejected_rewards=rejected_rewards,
            num_correct=(chosen_rewards > rejected_rewards).sum(),
            num_compared=chosen_rewards.numel(),
            responses=responses,
        )


@register_llm_trainer("dpo")
class DPOTrainer(PairedPreferenceTrainer):
    """Direct Preference Optimization trainer (Rafailov et al., 2023), with the IPO loss as an option.

    The output feature is the chosen response, ``rejected_column`` the rejected one. The reward of a response is
    ``beta * (log pi(y|x) - log pi_ref(y|x))``.
    """

    @staticmethod
    def get_schema_cls():
        return DPOTrainerConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = self.config.dpo_beta
        self.loss_type = self.config.dpo_loss_type
        self.label_smoothing = self.config.dpo_label_smoothing

    def _compute_outcome(self, prompt_ids, response_ids, preferences):
        responses = self._score_pairs(prompt_ids, response_ids, preferences)
        reference_log_probs = self._reference_log_probs(
            self.model.model_inputs, self.model.attention_masks, responses.labels
        )
        loss, chosen_rewards, rejected_rewards = dpo_loss_from_log_probs(
            *responses.log_probs.chunk(2),
            *reference_log_probs.chunk(2),
            *responses.token_counts.chunk(2),
            beta=self.beta,
            label_smoothing=self.label_smoothing,
            loss_type=self.loss_type,
        )
        return self._paired_outcome(loss, chosen_rewards, rejected_rewards, responses)


@register_llm_trainer("orpo")
class ORPOTrainer(PairedPreferenceTrainer):
    """Odds Ratio Preference Optimization trainer (Hong et al., 2024).

    The output feature is the chosen response, ``rejected_column`` the rejected one. The reward of a response is
    ``beta`` times its average token log prob: there is no reference model.
    """

    needs_reference_model = False

    @staticmethod
    def get_schema_cls():
        return ORPOTrainerConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = self.config.orpo_beta
        self.loss_type = "orpo"

    def _compute_outcome(self, prompt_ids, response_ids, preferences):
        responses = self._score_pairs(prompt_ids, response_ids, preferences)
        loss, chosen_rewards, rejected_rewards = orpo_loss_from_log_probs(
            *responses.log_probs.chunk(2), *responses.token_counts.chunk(2), beta=self.beta
        )
        return self._paired_outcome(loss, chosen_rewards, rejected_rewards, responses)


@register_llm_trainer("kto")
class KTOTrainer(PreferenceTrainer):
    """Kahneman-Tversky Optimization trainer (Ethayarajh et al., 2024).

    The output feature is a response, ``label_column`` whether it is desirable. The reward of a response is
    ``beta * (log pi(y|x) - log pi_ref(y|x))``. There are no pairs to compare, so ``chosen_reward`` and
    ``rejected_reward`` average over the desirable and undesirable responses, and ``reward_accuracy`` is the share of
    responses that became more likely than under the reference if desirable, less likely if undesirable.
    """

    @staticmethod
    def get_schema_cls():
        return KTOTrainerConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = self.config.kto_beta
        self.desirable_weight = self.config.kto_desirable_weight
        self.undesirable_weight = self.config.kto_undesirable_weight
        self.loss_type = "kto"

    def train(self, *args, **kwargs):
        self._check_batch_size()
        return super().train(*args, **kwargs)

    def train_online(self, *args, **kwargs):
        self._check_batch_size()
        return super().train_online(*args, **kwargs)

    def _check_batch_size(self):
        # The config check only sees an explicit batch size, not one derived from `auto`.
        if self.batch_size < MIN_KTO_BATCH_SIZE:
            raise ValueError(
                f"The KTO trainer needs a batch size of at least {MIN_KTO_BATCH_SIZE} to estimate its KL term, found "
                f"{self.batch_size}. If `trainer.batch_size` is `auto`, raise `trainer.effective_batch_size` or lower "
                "`trainer.gradient_accumulation_steps`."
            )

    def _create_batch_size_evaluator(self) -> BatchSizeEvaluator:
        evaluator = super()._create_batch_size_evaluator()
        evaluator.min_batch_size = MIN_KTO_BATCH_SIZE
        return evaluator

    def _create_synthetic_preferences(self, response_ids: torch.Tensor) -> torch.Tensor:
        return torch.arange(response_ids.shape[0], device=response_ids.device) % 2 == 0

    def _compute_outcome(self, prompt_ids, response_ids, preferences):
        is_desirable = preferences.bool()
        responses = self._score_responses(prompt_ids, response_ids)
        reference_log_probs = self._reference_log_probs(
            self.model.model_inputs, self.model.attention_masks, responses.labels
        )
        loss, rewards = kto_loss(
            responses.log_probs,
            reference_log_probs,
            is_desirable,
            self._estimate_kl(prompt_ids, response_ids),
            beta=self.beta,
            desirable_weight=self.desirable_weight,
            undesirable_weight=self.undesirable_weight,
        )
        chosen_rewards, rejected_rewards = rewards[is_desirable], rewards[~is_desirable]
        return PreferenceOutcome(
            loss=loss,
            chosen_rewards=chosen_rewards,
            rejected_rewards=rejected_rewards,
            num_correct=(chosen_rewards > 0).sum() + (rejected_rewards < 0).sum(),
            num_compared=rewards.numel(),
            responses=responses,
        )

    def _estimate_kl(self, prompt_ids: torch.Tensor, response_ids: torch.Tensor) -> torch.Tensor:
        """Estimates the KL divergence from the reference on each prompt paired with the previous row's response."""
        if prompt_ids.shape[0] < 2:
            # The last batch of an epoch may hold one example, with no other response to pair it with. Pairing it with
            # its own would cancel its reward out of the loss, so fall back to the lower bound of the divergence.
            return torch.zeros((), device=prompt_ids.device)
        mismatched_ids = response_ids.roll(1, dims=0)
        merged_ids, attention_mask = generate_merged_ids(
            prompt_ids, mismatched_ids, self.model.tokenizer, self.model.global_max_sequence_length
        )
        labels = locate_targets(
            merged_ids, prompt_ids, mismatched_ids, self.model.tokenizer, self.model.global_max_sequence_length
        )
        return estimate_kto_kl(
            self._score_without_gradients(self.model.model, merged_ids, attention_mask, labels),
            self._reference_log_probs(merged_ids, attention_mask, labels),
        )


def load_reward_function(import_path: str) -> Callable[[str, str, str], float]:
    """Imports the GRPO reward function named by ``import_path``.

    Args:
        import_path: ``package.module:function``. ``__main__:function`` resolves a function defined in the script
            that started training.

    Returns:
        The callable, invoked as ``function(prompt, completion, reference) -> float``.

    Raises:
        ValueError: If the path is malformed, the module or attribute does not exist, or it is not callable.

    Example:
        >>> reward = load_reward_function("my_rewards:exact_match")
        >>> reward("2 + 2 =", "4", "4")
        1.0
    """
    module_name, separator, function_name = import_path.partition(":")
    if not separator or not module_name or not function_name:
        raise ValueError(f"GRPO reward function must look like `package.module:function`, got `{import_path}`.")
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise ValueError(f"Could not import module `{module_name}` for GRPO reward function `{import_path}`.") from e
    reward_function = getattr(module, function_name, None)
    if reward_function is None:
        raise ValueError(f"Module `{module_name}` has no attribute `{function_name}` (GRPO reward function).")
    if not callable(reward_function):
        raise ValueError(f"GRPO reward function `{import_path}` is a {type(reward_function).__name__}, not callable.")
    return reward_function


@register_llm_trainer("grpo")
class GRPOTrainer(AlignmentTrainer):
    """Group Relative Policy Optimization trainer (Shao et al., 2024, DeepSeek-R1).

    Each train step samples ``grpo_num_generations`` completions per prompt from the current policy, scores them with
    ``grpo_reward_function``, and applies ``grpo_loss``: group-normalized rewards as advantages in a clipped policy
    objective, plus a KL penalty towards the reference model. With an adapter the reference is the base model with the
    adapter disabled; without one it is a frozen copy of the model it starts from (only when grpo_beta > 0).

    Generation follows the model's ``generation`` config (``max_new_tokens``, ``temperature``, ...), always sampling.
    A completion that hits ``max_new_tokens`` without EOS is trained with an EOS appended, like any target.
    """

    @staticmethod
    def get_schema_cls():
        return GRPOTrainerConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = getattr(self.config, "grpo_beta", 0.04)
        self.epsilon = getattr(self.config, "grpo_epsilon", 0.2)
        self.num_generations = getattr(self.config, "grpo_num_generations", 4)
        self.reward_function_path = getattr(self.config, "grpo_reward_function", None)
        self.loss_type = "grpo"
        self._reward_function = None
        self._warned_low_temperature = False
        self._training_totals = self._empty_training_totals()

    @staticmethod
    def _empty_training_totals() -> torch.Tensor:
        """Sums of the losses of the groups of completions, of groups, of the rewards and of completions."""
        return torch.zeros(4, dtype=torch.float64)

    def train(self, *args, **kwargs):
        self._training_totals = self._empty_training_totals()  # drop the steps run to tune the batch size
        return super().train(*args, **kwargs)

    def _pop_training_metrics(self) -> dict[str, dict[str, float]]:
        """Returns the mean loss and reward since the last call, and resets them.

        GRPO trains on sampled completions, not on the targets, so the metrics of the output feature do not describe
        its training.
        """
        totals = self.distributed.allreduce(self._training_totals.to(self.device, torch.float32))
        self._training_totals = self._empty_training_totals()
        loss_sum, num_groups, reward_sum, num_completions = totals
        loss = (loss_sum / num_groups).item()
        output_name = next(iter(self.model.output_features))
        return {output_name: {LOSS: loss, "reward": (reward_sum / num_completions).item()}, COMBINED: {LOSS: loss}}

    @property
    def needs_reference_model(self) -> bool:
        return self.beta > 0

    @property
    def reward_function(self) -> Callable[[str, str, str], float]:
        if self._reward_function is None:
            if not self.reward_function_path:
                raise ValueError("The GRPO trainer requires `trainer.grpo_reward_function`.")
            self._reward_function = load_reward_function(self.reward_function_path)
        return self._reward_function

    def train_step(self, inputs, targets, should_step=True, profiler=None):
        """Runs one GRPO update on a batch of prompts.

        Args:
            inputs: Input feature name -> left-padded prompt token ids, [batch, prompt_len].
            targets: Output feature name -> left-padded reference token ids, [batch, target_len]. Only passed to the
                reward function, never trained on.
            should_step: Whether to apply the optimizer after this micro-batch.
            profiler: Optional torch profiler.

        Returns:
            (loss, per-feature losses, used tokens), as for the other trainers.
        """
        llm = self.model
        tokenizer = llm.tokenizer
        input_name = next(iter(inputs))
        output_name = next(iter(targets))
        prompt_ids = inputs[input_name]
        reference_ids = targets[output_name]

        completions = self._sample_completions(prompt_ids)
        rewards = self._score_completions(prompt_ids, reference_ids, completions)

        completion_ids = self._left_pad(
            [completion for group in completions for completion in group], tokenizer.pad_token_id
        ).to(prompt_ids.device)
        repeated_inputs = {input_name: prompt_ids.repeat_interleave(self.num_generations, dim=0)}

        with torch.amp.autocast("cuda") if self.use_amp else contextlib.nullcontext():
            with self.distributed.prepare_model_update(self.dist_model, should_step=should_step):
                outputs = self.dist_model((repeated_inputs, {output_name: completion_ids}))
                policy_logits = next(value for key, value in outputs.items() if LOGITS in key)
                labels = self._completion_labels(llm.model_inputs, prompt_ids, completions)

                reference_log_probs = None
                if self.beta > 0:
                    reference_log_probs = self._reference_log_probs(llm.model_inputs, llm.attention_masks, labels)

                group_losses = []
                for group_index in range(prompt_ids.shape[0]):
                    rows = slice(group_index * self.num_generations, (group_index + 1) * self.num_generations)
                    group_loss, _ = grpo_loss(
                        policy_logits[rows],
                        labels[rows],
                        rewards[group_index].to(policy_logits.device),
                        reference_log_probs=None if reference_log_probs is None else reference_log_probs[rows],
                        beta=self.beta,
                        epsilon=self.epsilon,
                    )
                    group_losses.append(group_loss)
                loss = torch.stack(group_losses).mean() / self.gradient_accumulation_steps

        logger.debug(f"GRPO step: mean reward={rewards.mean().item():.4f}, loss={loss.item():.4f}")
        num_groups = len(group_losses)
        self._training_totals += torch.tensor(
            [
                loss.item() * self.gradient_accumulation_steps * num_groups,
                num_groups,
                rewards.sum().item(),
                rewards.numel(),
            ],
            dtype=torch.float64,
        )
        used_tokens = outputs.get(USED_TOKENS, torch.tensor(0))
        self._backward_and_step(loss, should_step, profiler)
        return loss, {}, used_tokens

    def _sample_completions(self, prompt_ids: torch.Tensor) -> list[list[torch.Tensor]]:
        """Samples ``num_generations`` completions per prompt, without EOS or anything after it.

        Returns:
            One list per prompt of ``num_generations`` 1D token tensors, on the model's device.
        """
        llm = self.model
        tokenizer = llm.tokenizer
        hf_model = llm.model
        # Not `llm.generation`, which has no sampling settings if the config asks for greedy decoding.
        settings = llm.generation_settings
        settings.update(do_sample=True, num_return_sequences=self.num_generations)
        settings["temperature"] = settings.get("temperature") or 1.0
        generation_config = GenerationConfig(**get_effective_generation_settings(settings))
        generation_config.pad_token_id = llm.generation.pad_token_id
        # Training ends each response with the token of the tokenizer, whatever tokens the config stops at.
        stop_token_ids = list(dict.fromkeys([*llm.stop_token_ids, tokenizer.eos_token_id]))
        generation_config.eos_token_id = stop_token_ids
        if generation_config.temperature < 0.5 and not self._warned_low_temperature:
            # Ludwig's default generation temperature (0.1) suits inference, but GRPO learns from differences between
            # the completions of a group: near-greedy samples barely differ, so their rewards and advantages are ~0.
            logger.warning(
                f"GRPO samples with generation.temperature={generation_config.temperature}. Completions of the same "
                "prompt will be nearly identical, leaving little reward signal; a temperature around 1.0 is typical."
            )
            self._warned_low_temperature = True
        model_device = next(hf_model.parameters()).device

        was_training = hf_model.training
        hf_model.eval()  # no dropout while sampling: the samples should come from the policy being optimized
        completions = []
        try:
            with torch.no_grad():
                for prompt in prompt_ids:
                    prompt_no_padding = remove_left_padding(prompt, tokenizer)[:, -llm.max_input_length :]
                    # Preprocessing may store token ids in a narrow integer type; embeddings need int64.
                    prompt_no_padding = prompt_no_padding.to(device=model_device, dtype=torch.int64)
                    sequences = hf_model.generate(
                        input_ids=prompt_no_padding,
                        attention_mask=torch.ones_like(prompt_no_padding),
                        generation_config=generation_config,
                        **get_remote_code_arguments(generation_config, llm.config_obj.trust_remote_code),
                    )
                    new_tokens = sequences[:, prompt_no_padding.shape[1] :]
                    # Normalize like generate_merged_ids treats targets, so the labels line up with the merged ids.
                    completions.append(
                        [
                            remove_left_padding(self._strip_after_eos(tokens, stop_token_ids), tokenizer)[0]
                            for tokens in new_tokens
                        ]
                    )
        finally:
            hf_model.train(was_training)
        return completions

    @staticmethod
    def _strip_after_eos(tokens: torch.Tensor, eos_token_ids: int | list[int]) -> torch.Tensor:
        eos_positions = torch.isin(tokens, torch.tensor(eos_token_ids, device=tokens.device)).nonzero()
        return tokens[: eos_positions[0, 0]] if len(eos_positions) else tokens

    def _score_completions(
        self, prompt_ids: torch.Tensor, reference_ids: torch.Tensor, completions: list[list[torch.Tensor]]
    ) -> torch.Tensor:
        """Returns rewards of shape [batch, num_generations] from the configured reward function."""
        tokenizer = self.model.tokenizer
        rewards = []
        for prompt, reference, group in zip(prompt_ids, reference_ids, completions):
            prompt_text = tokenizer.decode(remove_left_padding(prompt, tokenizer)[0], skip_special_tokens=True)
            reference_text = tokenizer.decode(remove_left_padding(reference, tokenizer)[0], skip_special_tokens=True)
            group_rewards = []
            for completion in group:
                completion_text = tokenizer.decode(completion, skip_special_tokens=True)
                reward = self.reward_function(prompt_text, completion_text, reference_text)
                try:
                    group_rewards.append(float(reward))
                except (TypeError, ValueError) as e:
                    raise ValueError(
                        f"GRPO reward function `{self.reward_function_path}` must return a number, "
                        f"got {type(reward).__name__}: {reward!r}"
                    ) from e
            rewards.append(group_rewards)
        # A finite Python float can still overflow when converted to float32.
        reward_tensor = torch.tensor(rewards, dtype=torch.float32)
        is_invalid = ~torch.isfinite(reward_tensor)
        if is_invalid.any():
            group_index, completion_index = is_invalid.nonzero()[0].tolist()
            raise ValueError(
                f"GRPO reward function `{self.reward_function_path}` must return finite float32 values, "
                f"got {rewards[group_index][completion_index]!r}"
            )
        return reward_tensor

    def _completion_labels(
        self, merged_ids: torch.Tensor, prompt_ids: torch.Tensor, completions: list[list[torch.Tensor]]
    ) -> torch.Tensor:
        """Labels of the merged sequences, given one group of completions per prompt."""
        prompts = [prompt for prompt, group in zip(prompt_ids, completions) for _ in group]
        responses = [completion for group in completions for completion in group]
        return locate_targets(
            merged_ids, prompts, responses, self.model.tokenizer, self.model.global_max_sequence_length
        )

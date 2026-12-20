"""DPO (Direct Preference Optimization) trainer for LLM fine-tuning.

Trains a language model to prefer "chosen" completions over "rejected" ones
without needing a separate reward model. Based on Rafailov et al., NeurIPS 2023.

Expects data with columns: prompt, chosen (preferred completion), rejected (dispreferred completion).

Config:
    model_type: llm
    trainer:
      type: dpo
      beta: 0.1
      loss_type: sigmoid  # or ipo
"""

import copy
import importlib
import logging
from collections.abc import Callable

import torch

from ludwig.constants import IGNORE_INDEX_TOKEN_ID, LOGITS, USED_TOKENS
from ludwig.modules.dpo_loss import compute_token_log_probs, dpo_loss
from ludwig.modules.preference_losses import grpo_loss
from ludwig.schema.trainer import GRPOTrainerConfig
from ludwig.trainers.registry import register_llm_trainer
from ludwig.trainers.trainer import Trainer
from ludwig.trainers.trainer_llm import FineTuneTrainer
from ludwig.utils.llm_utils import remove_left_padding

logger = logging.getLogger(__name__)


@register_llm_trainer("dpo")
class DPOTrainer(Trainer):
    """Direct Preference Optimization trainer.

    Requires input data with 'chosen' and 'rejected' text columns. The model learns to assign higher probability to
    chosen completions over rejected ones.

    The DPO loss replaces the standard next-token cross-entropy loss with a preference-based objective that implicitly
    learns a reward function.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = getattr(self.config, "dpo_beta", 0.1)
        self.loss_type = getattr(self.config, "dpo_loss_type", "sigmoid")
        self.label_smoothing = getattr(self.config, "dpo_label_smoothing", 0.0)

        # Reference model log probs can be pre-computed and cached.
        # For simplicity, we use the implicit reference (no separate model).
        # To use an explicit reference model, set reference_free=False and
        # provide reference log probs during training.
        self._reference_chosen_log_probs = None
        self._reference_rejected_log_probs = None

        logger.info(f"DPO trainer initialized: beta={self.beta}, loss_type={self.loss_type}")

    def train_step(self, inputs, targets, should_step=True, profiler=None):
        """Override train_step to compute DPO loss instead of standard CE loss.

        Expects inputs to contain 'chosen' and 'rejected' keys with tokenized sequences. The model computes forward
        passes on both and uses DPO loss to train.
        """
        import contextlib

        with torch.amp.autocast("cuda") if self.use_amp else contextlib.nullcontext():
            with self.distributed.prepare_model_update(self.dist_model, should_step=should_step):
                # Forward pass on chosen completions
                chosen_outputs = self.dist_model((inputs, targets))
                chosen_logits = None
                for key, val in chosen_outputs.items():
                    if LOGITS in key:
                        chosen_logits = val
                        break

                # For DPO, we need a second forward pass on rejected completions.
                # In Ludwig's current data pipeline, chosen and rejected are separate
                # features. If 'rejected' targets exist, use them; otherwise fall back
                # to standard loss.
                rejected_targets = {}
                has_rejected = False
                for key in targets:
                    if "rejected" in key.lower():
                        rejected_targets[key.replace("rejected", "chosen").replace("_rejected", "")] = targets[key]
                        has_rejected = True

                if has_rejected and chosen_logits is not None:
                    # Forward pass on rejected completions
                    rejected_outputs = self.dist_model((inputs, rejected_targets))
                    rejected_logits = None
                    for key, val in rejected_outputs.items():
                        if LOGITS in key:
                            rejected_logits = val
                            break

                    if rejected_logits is not None:
                        # Get labels (token IDs) for chosen and rejected
                        chosen_labels = next(iter(targets.values()))
                        rejected_labels = next(iter(rejected_targets.values()))

                        loss, chosen_rewards, rejected_rewards = dpo_loss(
                            policy_chosen_logits=chosen_logits,
                            policy_rejected_logits=rejected_logits,
                            chosen_labels=chosen_labels,
                            rejected_labels=rejected_labels,
                            reference_chosen_log_probs=self._reference_chosen_log_probs,
                            reference_rejected_log_probs=self._reference_rejected_log_probs,
                            beta=self.beta,
                            label_smoothing=self.label_smoothing,
                            loss_type=self.loss_type,
                        )
                        loss = loss / self.gradient_accumulation_steps
                    else:
                        # Fallback to standard loss if rejected logits not available
                        loss, all_losses = self.model.train_loss(
                            targets, chosen_outputs, self.regularization_type, self.regularization_lambda
                        )
                        loss = loss / self.gradient_accumulation_steps
                else:
                    # No rejected data available, use standard CE loss
                    loss, all_losses = self.model.train_loss(
                        targets, chosen_outputs, self.regularization_type, self.regularization_lambda
                    )
                    loss = loss / self.gradient_accumulation_steps

        used_tokens = chosen_outputs.get(USED_TOKENS, torch.tensor(0))
        self._backward_and_step(loss, should_step, profiler)
        return loss, {}, used_tokens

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


@register_llm_trainer("kto")
class KTOTrainer(DPOTrainer):
    """Kahneman-Tversky Optimization trainer (Ethayarajh et al., 2024)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = getattr(self.config, "kto_beta", 0.1)
        self.loss_type = "kto"


@register_llm_trainer("orpo")
class ORPOTrainer(DPOTrainer):
    """Odds Ratio Preference Optimization trainer (Hong et al., 2024)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = getattr(self.config, "orpo_beta", 0.1)
        self.loss_type = "orpo"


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
class GRPOTrainer(FineTuneTrainer):
    """Group Relative Policy Optimization trainer (Shao et al., 2024, DeepSeek-R1).

    Each train step samples ``grpo_num_generations`` completions per prompt from the current policy, scores them with
    ``grpo_reward_function``, and applies ``grpo_loss``: group-normalized rewards as advantages in a clipped policy
    objective, plus a KL penalty towards the reference model. With an adapter the reference is the base model with the
    adapter disabled; without one it is a frozen copy of the model taken at the first step (only when grpo_beta > 0).

    Generation follows the model's ``generation`` config (``max_new_tokens``, ``temperature``, ...), always sampling.
    A completion that hits ``max_new_tokens`` without EOS is trained with an EOS appended, like any target.
    """

    # Shares the optimizer step with the DPO trainers. Evaluation, batch size tuning and the rest come from
    # FineTuneTrainer, so GRPO runs evaluate like any other LLM fine-tune.
    _backward_and_step = DPOTrainer._backward_and_step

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
        self._reference_model = None
        self._warned_low_temperature = False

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
        import contextlib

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
        generation_config = copy.deepcopy(llm.generation)
        generation_config.do_sample = True
        generation_config.num_return_sequences = self.num_generations
        if not generation_config.temperature:
            generation_config.temperature = 1.0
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
                    )
                    new_tokens = sequences[:, prompt_no_padding.shape[1] :]
                    # Normalize like generate_merged_ids treats targets, so the labels line up with the merged ids.
                    completions.append(
                        [
                            remove_left_padding(self._strip_after_eos(tokens, tokenizer.eos_token_id), tokenizer)[0]
                            for tokens in new_tokens
                        ]
                    )
        finally:
            hf_model.train(was_training)
        return completions

    @staticmethod
    def _strip_after_eos(tokens: torch.Tensor, eos_token_id: int | None) -> torch.Tensor:
        if eos_token_id is None:
            return tokens
        eos_positions = (tokens == eos_token_id).nonzero()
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
        return torch.tensor(rewards, dtype=torch.float32)

    @staticmethod
    def _left_pad(sequences: list[torch.Tensor], pad_token_id: int | None) -> torch.Tensor:
        pad_value = pad_token_id if pad_token_id is not None else 0
        width = max(1, max(sequence.shape[0] for sequence in sequences))
        padded = torch.full((len(sequences), width), pad_value, dtype=torch.int64)
        for row, sequence in enumerate(sequences):
            if sequence.shape[0]:
                padded[row, -sequence.shape[0] :] = sequence.cpu()
        return padded

    def _completion_labels(
        self, merged_ids: torch.Tensor, prompt_ids: torch.Tensor, completions: list[list[torch.Tensor]]
    ) -> torch.Tensor:
        """Labels over the merged sequences: completion tokens plus the appended EOS, IGNORE_INDEX elsewhere.

        Mirrors the layout generate_merged_ids builds: left padding, prompt, completion, EOS, truncated on the right to
        the global max sequence length.
        """
        tokenizer = self.model.tokenizer
        max_sequence_length = self.model.global_max_sequence_length
        merged_length = merged_ids.shape[1]
        labels = torch.full_like(merged_ids, IGNORE_INDEX_TOKEN_ID)
        row = 0
        for prompt, group in zip(prompt_ids, completions):
            prompt_length = remove_left_padding(prompt, tokenizer).shape[1]
            for completion in group:
                row_length = prompt_length + completion.shape[0] + 1  # + EOS appended by generate_merged_ids
                if max_sequence_length:
                    row_length = min(row_length, max_sequence_length)
                start = merged_length - row_length + prompt_length
                if start < merged_length:
                    labels[row, start:] = merged_ids[row, start:]
                row += 1
        return labels

    def _reference_log_probs(
        self, merged_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Sequence log probs of the completions under the reference model, without gradients."""
        hf_model = self.model.model
        with torch.no_grad():
            if hasattr(hf_model, "disable_adapter"):
                with hf_model.disable_adapter():
                    reference_logits = hf_model(input_ids=merged_ids, attention_mask=attention_mask).logits
            else:
                if self._reference_model is None:
                    logger.info("GRPO: no adapter configured, keeping a frozen copy of the model as KL reference.")
                    self._reference_model = copy.deepcopy(hf_model).eval().requires_grad_(False)
                reference_logits = self._reference_model(input_ids=merged_ids, attention_mask=attention_mask).logits
        return compute_token_log_probs(reference_logits, labels)

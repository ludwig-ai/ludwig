"""End-to-end tests for the GRPO trainer on a tiny random model.

They run without the `llm` marker on purpose, so CI exercises them on every PR.
"""

import logging
import math

import pandas as pd
import pytest
import torch
from transformers import AutoModelForCausalLM

from ludwig.api import LudwigModel
from ludwig.constants import IGNORE_INDEX_TOKEN_ID
from ludwig.modules.dpo_loss import compute_token_log_probs
from ludwig.trainers.trainer_dpo import GRPOTrainer
from ludwig.utils.tokenizers import HFTokenizer

TEST_MODEL_NAME = "hf-internal-testing/tiny-random-OPTForCausalLM"
NUM_GENERATIONS = 2

# Filled in by the tests before training, read by the reward functions below through their import path.
REWARD_CALLS = []
FAVORED_COMPLETION_TEXT = None


def record_length_reward(prompt: str, completion: str, reference: str) -> float:
    REWARD_CALLS.append((prompt, completion, reference))
    return float(len(completion))


def favor_one_completion(prompt: str, completion: str, reference: str) -> float:
    return 1.0 if completion == FAVORED_COMPLETION_TEXT else 0.0


def _dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {"prompt": ["what is two plus two", "name a color"] * 8, "answer": ["four", "red"] * 8},
    )


def _config(reward_function: str, **trainer_overrides) -> dict:
    trainer = {
        "type": "grpo",
        "train_steps": 2,
        "batch_size": 2,
        "learning_rate": 1e-2,
        "grpo_num_generations": NUM_GENERATIONS,
        "grpo_reward_function": f"{__name__}:{reward_function}",
    }
    trainer.update(trainer_overrides)
    return {
        "model_type": "llm",
        "base_model": TEST_MODEL_NAME,
        "input_features": [{"name": "prompt", "type": "text"}],
        "output_features": [{"name": "answer", "type": "text"}],
        "adapter": {"type": "lora"},
        "generation": {"max_new_tokens": 4},
        "trainer": trainer,
        "backend": {"type": "local"},
    }


def _completion_log_prob(hf_model, tokenizer, prompt: str, completion_ids: list[int]) -> float:
    prompt_ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([prompt_ids + completion_ids + [tokenizer.eos_token_id]])
    labels = input_ids.clone()
    labels[0, : len(prompt_ids)] = IGNORE_INDEX_TOKEN_ID
    with torch.no_grad():
        logits = hf_model(input_ids=input_ids).logits
    return compute_token_log_probs(logits, labels).item()


@pytest.mark.integration_tests_i
def test_grpo_scores_sampled_completions_and_trains_adapter(tmpdir):
    REWARD_CALLS.clear()
    model = LudwigModel(_config("record_length_reward"), logging_level=logging.WARN)

    results = model.train(dataset=_dataset(), output_directory=str(tmpdir), skip_save_processed_input=True)

    # Every step scores num_generations samples for each prompt of the batch, with the row's answer as reference.
    assert len(REWARD_CALLS) >= 2 * 2 * NUM_GENERATIONS
    # The training metrics are those of the sampled completions: their loss and their reward, here their length.
    rewards = [float(len(completion)) for _, completion, _ in REWARD_CALLS]
    assert min(rewards) <= results.train_stats["training"]["answer"]["reward"][-1] <= max(rewards)
    assert all(math.isfinite(loss) for loss in results.train_stats["training"]["combined"]["loss"])
    prompts_and_references = {(prompt, reference) for prompt, _, reference in REWARD_CALLS}
    assert prompts_and_references <= {("what is two plus two", "four"), ("name a color", "red")}
    lora_b = [parameter for name, parameter in model.model.model.named_parameters() if "lora_B" in name]
    assert lora_b and all(parameter.abs().sum() > 0 for parameter in lora_b)


@pytest.mark.integration_tests_i
def test_grpo_raises_log_prob_of_rewarded_completion(tmpdir, monkeypatch):
    """With the samples fixed, only the reward decides which completion GRPO should reinforce."""
    global FAVORED_COMPLETION_TEXT
    config = _config("favor_one_completion", train_steps=4, grpo_beta=0.0)
    model = LudwigModel(config, logging_level=logging.WARN)
    tokenizer = HFTokenizer(TEST_MODEL_NAME).tokenizer  # what the LLM model loads
    favored_ids, other_ids = [100, 101, 102], [200, 201, 202]
    FAVORED_COMPLETION_TEXT = tokenizer.decode(favored_ids, skip_special_tokens=True)

    def fixed_samples(trainer, prompt_ids):
        return [[torch.tensor(favored_ids), torch.tensor(other_ids)] for _ in range(prompt_ids.shape[0])]

    monkeypatch.setattr(GRPOTrainer, "_sample_completions", fixed_samples)
    base_model = AutoModelForCausalLM.from_pretrained(TEST_MODEL_NAME).eval()
    prompt = "what is two plus two"
    favored_before = _completion_log_prob(base_model, tokenizer, prompt, favored_ids)
    other_before = _completion_log_prob(base_model, tokenizer, prompt, other_ids)

    model.train(dataset=_dataset(), output_directory=str(tmpdir), skip_save_processed_input=True)

    trained_model = model.model.model.eval()
    favored_gain = _completion_log_prob(trained_model, tokenizer, prompt, favored_ids) - favored_before
    other_gain = _completion_log_prob(trained_model, tokenizer, prompt, other_ids) - other_before
    assert favored_gain > 0
    assert other_gain < 0

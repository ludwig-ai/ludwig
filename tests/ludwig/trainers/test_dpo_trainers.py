"""Unit tests for DPO-family trainers (DPOTrainer, KTOTrainer, ORPOTrainer, GRPOTrainer).

These tests verify trainer construction and attribute initialization without a GPU
or a real LLM model. We bypass Trainer.__init__ via patch and inject a mock config.
"""

import math
import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from ludwig.constants import IGNORE_INDEX_TOKEN_ID
from ludwig.trainers.registry import get_llm_trainers_registry
from ludwig.trainers.trainer import Trainer
from ludwig.trainers.trainer_dpo import (
    DPOTrainer,
    GRPOTrainer,
    KTOTrainer,
    load_reward_function,
    ORPOTrainer,
    PreferenceMetrics,
    PreferenceOutcome,
)
from ludwig.trainers.trainer_llm import FineTuneTrainer
from ludwig.utils.llm_utils import generate_merged_ids


def _noop_trainer_init(self, *args, **kwargs):
    """Replaces Trainer.__init__ so subclass __init__ can run without full model/config setup."""


def _make_dpo(cls, extra_config_attrs: dict | None = None):
    """Create a DPO-family trainer instance, bypassing Trainer.__init__."""
    trainer = cls.__new__(cls)
    trainer.config = MagicMock(spec=[])
    # DPOTrainer reads these attributes from config
    trainer.config.dpo_beta = 0.1
    trainer.config.dpo_loss_type = "sigmoid"
    trainer.config.dpo_label_smoothing = 0.0
    trainer.config.kto_desirable_weight = 1.0
    trainer.config.kto_undesirable_weight = 1.0
    for attr, val in (extra_config_attrs or {}).items():
        setattr(trainer.config, attr, val)
    with (
        patch.object(Trainer, "__init__", _noop_trainer_init),
        patch.object(FineTuneTrainer, "__init__", _noop_trainer_init),
    ):
        cls.__init__(trainer)
    return trainer


class TestDPOTrainerDefaults:
    def test_beta_default(self):
        trainer = _make_dpo(DPOTrainer)
        assert trainer.beta == 0.1

    def test_loss_type_default(self):
        trainer = _make_dpo(DPOTrainer)
        assert trainer.loss_type == "sigmoid"

    def test_label_smoothing_default(self):
        trainer = _make_dpo(DPOTrainer)
        assert trainer.label_smoothing == 0.0


class TestKTOTrainerInit:
    def test_loss_type_is_kto(self):
        trainer = _make_dpo(KTOTrainer, {"kto_beta": 0.1})
        assert trainer.loss_type == "kto"

    def test_beta_default(self):
        trainer = _make_dpo(KTOTrainer, {"kto_beta": 0.1})
        assert trainer.beta == 0.1

    def test_beta_override_from_config(self):
        trainer = _make_dpo(KTOTrainer, {"kto_beta": 0.5})
        assert trainer.beta == 0.5


class TestORPOTrainerInit:
    def test_loss_type_is_orpo(self):
        trainer = _make_dpo(ORPOTrainer, {"orpo_beta": 0.1})
        assert trainer.loss_type == "orpo"

    def test_beta_default(self):
        trainer = _make_dpo(ORPOTrainer, {"orpo_beta": 0.1})
        assert trainer.beta == 0.1

    def test_beta_override_from_config(self):
        trainer = _make_dpo(ORPOTrainer, {"orpo_beta": 0.25})
        assert trainer.beta == 0.25


class TestGRPOTrainerInit:
    def test_loss_type_is_grpo(self):
        trainer = _make_dpo(GRPOTrainer, {"grpo_beta": 0.04, "grpo_epsilon": 0.2, "grpo_num_generations": 4})
        assert trainer.loss_type == "grpo"

    def test_beta_default(self):
        trainer = _make_dpo(GRPOTrainer, {"grpo_beta": 0.04, "grpo_epsilon": 0.2, "grpo_num_generations": 4})
        assert trainer.beta == 0.04

    def test_epsilon_default(self):
        trainer = _make_dpo(GRPOTrainer, {"grpo_beta": 0.04, "grpo_epsilon": 0.2, "grpo_num_generations": 4})
        assert trainer.epsilon == 0.2

    def test_num_generations_default(self):
        trainer = _make_dpo(GRPOTrainer, {"grpo_beta": 0.04, "grpo_epsilon": 0.2, "grpo_num_generations": 4})
        assert trainer.num_generations == 4

    def test_override_all_grpo_params(self):
        trainer = _make_dpo(GRPOTrainer, {"grpo_beta": 0.1, "grpo_epsilon": 0.4, "grpo_num_generations": 8})
        assert trainer.beta == 0.1
        assert trainer.epsilon == 0.4
        assert trainer.num_generations == 8


def _outcome(loss: float, chosen_rewards: list[float], rejected_rewards: list[float], num_correct: int):
    return PreferenceOutcome(
        loss=torch.tensor(loss),
        chosen_rewards=torch.tensor(chosen_rewards),
        rejected_rewards=torch.tensor(rejected_rewards),
        num_correct=torch.tensor(num_correct),
        num_compared=max(len(chosen_rewards), len(rejected_rewards)),
        responses=None,
    )


class TestPreferenceMetrics:
    def test_batches_are_weighted_by_size(self):
        metrics = PreferenceMetrics()
        metrics.update(_outcome(1.0, [1.0, 2.0, 3.0], [0.0, 1.0, 5.0], num_correct=2))
        metrics.update(_outcome(5.0, [6.0], [2.0], num_correct=1))
        assert metrics.compute() == pytest.approx(
            {"loss": 2.0, "chosen_reward": 3.0, "rejected_reward": 2.0, "reward_margin": 1.0, "reward_accuracy": 0.75}
        )

    def test_totals_are_summed_over_workers(self):
        metrics = PreferenceMetrics()
        metrics.update(_outcome(1.0, [1.0], [0.0], num_correct=1))
        assert metrics.compute(lambda totals: totals * 2) == metrics.compute()

    def test_missing_kind_of_response_is_nan(self):
        metrics = PreferenceMetrics()
        metrics.update(_outcome(1.0, [1.0], [], num_correct=1))
        computed = metrics.compute()
        assert math.isnan(computed["rejected_reward"]) and math.isnan(computed["reward_margin"])
        assert computed["chosen_reward"] == 1.0


class TestTrainerRegistration:
    def test_dpo_registered(self):
        assert "dpo" in get_llm_trainers_registry()

    def test_kto_registered(self):
        assert "kto" in get_llm_trainers_registry()

    def test_orpo_registered(self):
        assert "orpo" in get_llm_trainers_registry()

    def test_grpo_registered(self):
        assert "grpo" in get_llm_trainers_registry()

    def test_dpo_maps_to_dpo_trainer(self):
        assert get_llm_trainers_registry()["dpo"] is DPOTrainer

    def test_kto_maps_to_kto_trainer(self):
        assert get_llm_trainers_registry()["kto"] is KTOTrainer

    def test_orpo_maps_to_orpo_trainer(self):
        assert get_llm_trainers_registry()["orpo"] is ORPOTrainer

    def test_grpo_maps_to_grpo_trainer(self):
        assert get_llm_trainers_registry()["grpo"] is GRPOTrainer


def constant_reward(prompt: str, completion: str, reference: str) -> float:
    return 1.0


NOT_CALLABLE = 3


class TestLoadRewardFunction:
    def test_loads_function_by_import_path(self):
        assert load_reward_function(f"{__name__}:constant_reward") is constant_reward

    def test_loads_builtin_module_function(self):
        assert load_reward_function("math:sqrt") is math.sqrt

    @pytest.mark.parametrize("import_path", ["no_separator", ":function", "module:"])
    def test_rejects_malformed_path(self, import_path):
        with pytest.raises(ValueError, match="must look like"):
            load_reward_function(import_path)

    def test_rejects_missing_module(self):
        with pytest.raises(ValueError, match="Could not import module `not_a_real_module_xyz`"):
            load_reward_function("not_a_real_module_xyz:reward")

    def test_rejects_missing_attribute(self):
        with pytest.raises(ValueError, match="has no attribute `missing`"):
            load_reward_function(f"{__name__}:missing")

    def test_rejects_non_callable(self):
        with pytest.raises(ValueError, match="not callable"):
            load_reward_function(f"{__name__}:NOT_CALLABLE")


class TestGRPOCompletionHandling:
    @pytest.mark.parametrize("reward", [math.nan, math.inf, -math.inf, 1e40])
    def test_rejects_rewards_that_are_nonfinite_in_float32(self, reward):
        trainer = GRPOTrainer.__new__(GRPOTrainer)
        trainer.model = SimpleNamespace(tokenizer=MagicMock(pad_token_id=1, bos_token_id=0))
        trainer.reward_function_path = "my_rewards:score"
        trainer._reward_function = MagicMock(side_effect=[0.0, reward])
        completions = [[torch.tensor([20]), torch.tensor([21])]]

        with pytest.raises(
            ValueError, match=re.escape(f"`my_rewards:score` must return finite float32 values, got {reward!r}")
        ):
            trainer._score_completions(torch.tensor([[0, 10]]), torch.tensor([[0, 11]]), completions)

    def test_strip_after_eos_drops_eos_and_everything_after(self):
        assert torch.equal(GRPOTrainer._strip_after_eos(torch.tensor([5, 6, 2, 7, 2]), 2), torch.tensor([5, 6]))

    def test_strip_after_eos_keeps_truncated_completion(self):
        assert torch.equal(GRPOTrainer._strip_after_eos(torch.tensor([5, 6, 7]), 2), torch.tensor([5, 6, 7]))

    def test_strip_after_eos_accepts_several_tokens(self):
        assert torch.equal(GRPOTrainer._strip_after_eos(torch.tensor([5, 2, 6, 13]), [13, 2]), torch.tensor([5]))

    def test_left_pad_handles_empty_completions(self):
        padded = GRPOTrainer._left_pad([torch.tensor([5, 6]), torch.tensor([], dtype=torch.int64)], pad_token_id=1)
        assert torch.equal(padded, torch.tensor([[5, 6], [1, 1]]))

    @pytest.mark.parametrize("max_sequence_length", [None, 6])
    def test_completion_labels_cover_exactly_the_merged_completion_tokens(self, max_sequence_length):
        tokenizer = SimpleNamespace(pad_token_id=1, bos_token_id=0, eos_token_id=2)
        trainer = GRPOTrainer.__new__(GRPOTrainer)
        trainer.model = SimpleNamespace(tokenizer=tokenizer, global_max_sequence_length=max_sequence_length)
        prompt_ids = torch.tensor([[1, 1, 0, 10], [0, 11, 12, 13]])
        completions = [[torch.tensor([20, 21]), torch.tensor([22])], [torch.tensor([23, 24, 25]), torch.tensor([])]]
        completion_ids = GRPOTrainer._left_pad([c for group in completions for c in group], tokenizer.pad_token_id)
        merged_ids, _ = generate_merged_ids(
            prompt_ids.repeat_interleave(2, dim=0), completion_ids, tokenizer, max_sequence_length
        )

        labels = trainer._completion_labels(merged_ids, prompt_ids, completions)

        prompt_lengths = [2, 2, 4, 4]
        for row, completion in enumerate(c for group in completions for c in group):
            expected = torch.cat([completion.to(torch.int64), torch.tensor([2])])
            if max_sequence_length:
                expected = expected[: max(0, max_sequence_length - prompt_lengths[row])]
            assert torch.equal(labels[row][labels[row] != IGNORE_INDEX_TOKEN_ID], expected)

"""End-to-end tests for the DPO, ORPO and KTO trainers.

They train a tiny causal LM built here from a config, with random weights and its own tokenizer, so nothing is
downloaded. The prompts, the responses and the model are the same in every test: only the preferences decide which
response should become more likely.
"""

import copy
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from ludwig.api import LudwigModel
from ludwig.constants import IGNORE_INDEX_TOKEN_ID
from ludwig.data.preprocessing import preprocess_for_prediction
from ludwig.models.llm import LLM
from ludwig.modules.dpo_loss import compute_token_log_probs
from ludwig.trainers.trainer import Trainer
from ludwig.trainers.trainer_dpo import AlignmentTrainer, DPOTrainer, GRPOTrainer, KTOTrainer

pytestmark = pytest.mark.integration_tests_i

WORDS = ["name", "a", "color", "fruit", "please", "red", "green", "blue", "apple", "pear", "plum"]
PROMPTS = ["name a color", "please name a fruit"]
FIRST_RESPONSES = ["red green", "apple"]
SECOND_RESPONSES = ["blue", "pear plum"]
ADAPTER = {"type": "lora", "r": 4, "target_modules": ["q_proj", "v_proj"], "dropout": 0.0}


@pytest.fixture(scope="module")
def base_model_path(tmp_path_factory) -> str:
    path = str(tmp_path_factory.mktemp("tiny_llama"))
    vocabulary = {word: index for index, word in enumerate(["<pad>", "<s>", "</s>", "<unk>", *WORDS])}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>"
    ).save_pretrained(path)
    torch.manual_seed(0)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(vocabulary),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    ).save_pretrained(path)
    return path


def _pairs(prefer_first: bool) -> pd.DataFrame:
    chosen, rejected = (FIRST_RESPONSES, SECOND_RESPONSES) if prefer_first else (SECOND_RESPONSES, FIRST_RESPONSES)
    return pd.DataFrame({"prompt": PROMPTS * 8, "chosen": chosen * 8, "rejected": rejected * 8})


def _labeled_responses(prefer_first: bool) -> pd.DataFrame:
    dataset = pd.DataFrame({"prompt": PROMPTS * 2, "response": FIRST_RESPONSES + SECOND_RESPONSES})
    dataset["label"] = [prefer_first] * 2 + [not prefer_first] * 2
    return pd.concat([dataset] * 6, ignore_index=True)


def _config(base_model_path: str, trainer_type: str, adapter: dict | None = ADAPTER, **trainer_overrides) -> dict:
    response_column = "response" if trainer_type == "kto" else "chosen"
    config = {
        "model_type": "llm",
        "base_model": base_model_path,
        "input_features": [{"name": "prompt", "type": "text"}],
        "output_features": [{"name": response_column, "type": "text"}],
        "preprocessing": {"split": {"type": "random", "probabilities": [0.5, 0.25, 0.25]}},
        "trainer": {
            "type": trainer_type,
            "train_steps": 12,
            "batch_size": 4,
            "learning_rate": 1e-2,
            "learning_rate_scheduler": {"warmup_fraction": 0.0},
            **trainer_overrides,
        },
        "backend": {"type": "local"},
    }
    if adapter:
        config["adapter"] = copy.deepcopy(adapter)
    return config


def _dataset(trainer_type: str, prefer_first: bool) -> pd.DataFrame:
    return _labeled_responses(prefer_first) if trainer_type == "kto" else _pairs(prefer_first)


def _train(config: dict, dataset: pd.DataFrame, output_directory) -> tuple[LudwigModel, object]:
    model = LudwigModel(config, logging_level=logging.WARN)
    train_stats = model.train(
        dataset=dataset, output_directory=str(output_directory), skip_save_processed_input=True
    ).train_stats
    return model, train_stats


def _mean_margin(hf_model, tokenizer) -> float:
    """Mean log prob of the first responses minus that of the second ones, over the prompts."""
    margins = []
    for prompt, *responses in zip(PROMPTS, FIRST_RESPONSES, SECOND_RESPONSES):
        log_probs = []
        for response in responses:
            prompt_ids = tokenizer.encode(prompt)
            input_ids = torch.tensor([prompt_ids + tokenizer.encode(response) + [tokenizer.eos_token_id]])
            labels = input_ids.clone()
            labels[0, : len(prompt_ids)] = IGNORE_INDEX_TOKEN_ID
            with torch.no_grad():
                log_probs.append(compute_token_log_probs(hf_model(input_ids=input_ids).logits, labels).item())
        margins.append(log_probs[0] - log_probs[1])
    return sum(margins) / len(margins)


def _margin_gain(model: LudwigModel, base_model_path: str) -> float:
    tokenizer = PreTrainedTokenizerFast.from_pretrained(base_model_path)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path).eval()
    return _mean_margin(model.model.model.cpu().eval(), tokenizer) - _mean_margin(base_model, tokenizer)


@pytest.mark.parametrize("adapter", [ADAPTER, None], ids=["lora", "full"])
@pytest.mark.parametrize(
    "trainer_overrides",
    [
        {"type": "dpo"},
        {"type": "dpo", "dpo_loss_type": "ipo"},
        {"type": "orpo", "orpo_beta": 1.0},
        {"type": "kto"},
    ],
    ids=["dpo", "ipo", "orpo", "kto"],
)
def test_margin_follows_the_preferences(tmp_path, base_model_path, trainer_overrides, adapter):
    """Swapping the preferences must flip the sign of the margin gain."""
    trainer_overrides = dict(trainer_overrides)
    trainer_type = trainer_overrides.pop("type")
    config = _config(base_model_path, trainer_type, adapter, **trainer_overrides)

    first_preferred, _ = _train(config, _dataset(trainer_type, prefer_first=True), tmp_path / "first")
    second_preferred, _ = _train(config, _dataset(trainer_type, prefer_first=False), tmp_path / "second")

    assert _margin_gain(first_preferred, base_model_path) > 0.5
    assert _margin_gain(second_preferred, base_model_path) < -0.5


@pytest.mark.parametrize("trainer_type", ["dpo", "orpo"])
def test_rejected_responses_change_the_outcome(tmp_path, base_model_path, trainer_type):
    """With the same chosen responses, supervised fine-tuning would train the same model whatever is rejected."""
    config = _config(base_model_path, trainer_type)
    dataset = _pairs(prefer_first=True)
    model, _ = _train(config, dataset, tmp_path / "a")
    other_model, _ = _train(config, dataset.assign(rejected="plum plum"), tmp_path / "b")

    assert _margin_gain(model, base_model_path) != pytest.approx(_margin_gain(other_model, base_model_path), abs=1e-3)


@pytest.mark.parametrize("trainer_type", ["dpo", "orpo", "kto"])
def test_reports_preference_metrics(tmp_path, base_model_path, trainer_type):
    _, train_stats = _train(_config(base_model_path, trainer_type), _dataset(trainer_type, True), tmp_path)

    output_name = "response" if trainer_type == "kto" else "chosen"
    for split in ("training", "validation", "test"):
        metrics = getattr(train_stats, split)[output_name]
        assert {"loss", "chosen_reward", "rejected_reward", "reward_margin", "reward_accuracy"} <= set(metrics)
        assert metrics["loss"] == getattr(train_stats, split)["combined"]["loss"]
    assert train_stats.validation[output_name]["reward_margin"][-1] > 0
    assert train_stats.validation[output_name]["reward_accuracy"][-1] == 1.0


@pytest.mark.parametrize("adapter", [ADAPTER, None], ids=["lora", "full"])
def test_reference_model_stays_frozen(tmp_path, base_model_path, monkeypatch, adapter):
    """The reference must score a sequence like the base model does, however far the policy has moved."""
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path).eval()
    differences = []
    reference_log_probs = AlignmentTrainer._reference_log_probs

    def compare_with_base_model(trainer, merged_ids, attention_mask, labels):
        log_probs = reference_log_probs(trainer, merged_ids, attention_mask, labels)
        with torch.no_grad():
            logits = base_model(input_ids=merged_ids.cpu(), attention_mask=attention_mask.cpu()).logits
        differences.append((log_probs.cpu() - compute_token_log_probs(logits, labels.cpu())).abs().max().item())
        return log_probs

    monkeypatch.setattr(AlignmentTrainer, "_reference_log_probs", compare_with_base_model)
    _train(_config(base_model_path, "dpo", adapter), _pairs(True), tmp_path)

    assert len(differences) >= 12
    assert max(differences) < 1e-3


@pytest.mark.parametrize("trainer_type", ["dpo", "orpo"])
@pytest.mark.parametrize("accumulation_steps", [2, 4], ids=["full-window", "short-window"])
def test_gradient_accumulation_matches_a_full_batch(tmp_path, base_model_path, trainer_type, accumulation_steps):
    # ORPO averages its supervised term over tokens, so only equally long responses make micro-batches add up.
    dataset = _pairs(prefer_first=True).assign(chosen=["red green", "apple pear"] * 8)
    weights = []
    # should_shuffle is off so that both runs see the same examples before their only optimizer step.
    for name, overrides in {
        "full": {"batch_size": 4, "train_steps": 1},
        "accumulated": {"batch_size": 2, "train_steps": 2, "gradient_accumulation_steps": accumulation_steps},
    }.items():
        config = _config(base_model_path, trainer_type, optimizer={"type": "sgd"}, should_shuffle=False, **overrides)
        config["trainer"]["steps_per_checkpoint"] = overrides["train_steps"]
        config["trainer"]["learning_rate"] = 1.0
        torch.manual_seed(0)
        model, _ = _train(config, dataset, tmp_path / name)
        weights.append([p.detach().cpu() for n, p in model.model.model.named_parameters() if "lora_B" in n])

    full, accumulated = weights
    assert any(weight.abs().max() > 1e-5 for weight in full)
    for full_weight, accumulated_weight in zip(full, accumulated):
        assert torch.allclose(full_weight, accumulated_weight, atol=1e-6, rtol=1e-3)


def test_resumed_run_keeps_the_original_reference(tmp_path, base_model_path, monkeypatch):
    """Without an adapter the reference is copied, which must happen before the checkpoint is restored."""
    config = _config(base_model_path, "dpo", adapter=None)
    model = LudwigModel(config, logging_level=logging.WARN)
    output_directory = model.train(
        dataset=_pairs(True), output_directory=str(tmp_path), skip_save_processed_input=True
    ).output_directory
    references = []
    prepare_reference_model = DPOTrainer._prepare_reference_model

    def record_reference(trainer):
        prepare_reference_model(trainer)
        references.append(copy.deepcopy(trainer._reference_model).cpu())

    monkeypatch.setattr(DPOTrainer, "_prepare_reference_model", record_reference)
    config["trainer"]["train_steps"] = 14
    LudwigModel(config, logging_level=logging.WARN).train(
        dataset=_pairs(True), model_resume_path=output_directory, skip_save_processed_input=True
    )

    base_model = AutoModelForCausalLM.from_pretrained(base_model_path)
    assert references
    for reference_weight, base_weight in zip(references[0].parameters(), base_model.parameters()):
        assert torch.equal(reference_weight, base_weight)


@pytest.mark.parametrize("trainer_type", ["dpo", "kto"])
def test_auto_batch_size(tmp_path, base_model_path, trainer_type, monkeypatch):
    monkeypatch.setattr(Trainer, "is_cpu_training", lambda self: False)  # tuning is skipped on CPU
    steps = []
    trainer_class = DPOTrainer if trainer_type == "dpo" else KTOTrainer
    train_step = trainer_class.train_step

    def record_step(trainer, inputs, targets, *args, **kwargs):
        steps.append(set(targets))
        return train_step(trainer, inputs, targets, *args, **kwargs)

    monkeypatch.setattr(trainer_class, "train_step", record_step)
    config = _config(base_model_path, trainer_type, batch_size="auto", max_batch_size=4, train_steps=1)
    _train(config, _dataset(trainer_type, True), tmp_path)

    assert len(steps) > 1


def test_kto_never_tunes_below_two_examples(tmp_path, base_model_path, monkeypatch):
    """KTO's KL term is always 0 with one example per batch, which the tuner used to pick for small datasets."""
    monkeypatch.setattr(Trainer, "is_cpu_training", lambda self: False)  # tuning is skipped on CPU
    batch_sizes = []
    train_step = KTOTrainer.train_step

    def record_step(trainer, inputs, *args, **kwargs):
        batch_sizes.append(len(next(iter(inputs.values()))))
        return train_step(trainer, inputs, *args, **kwargs)

    monkeypatch.setattr(KTOTrainer, "train_step", record_step)
    dataset = _dataset("kto", True).head(12)  # the tuner allows at most 20% of the training set
    _train(_config(base_model_path, "kto", batch_size="auto", train_steps=1), dataset, tmp_path)

    assert batch_sizes == [2]


def test_kto_rejects_a_derived_batch_size_of_one(tmp_path, base_model_path):
    config = _config(
        base_model_path, "kto", batch_size="auto", effective_batch_size=4, gradient_accumulation_steps=4, train_steps=1
    )
    with pytest.raises(ValueError, match="batch size of at least 2"):
        _train(config, _dataset("kto", True), tmp_path)
    with pytest.raises(ValueError, match="batch size of at least 2"):
        LudwigModel(config).train_online(_dataset("kto", True))


@pytest.mark.parametrize("trainer_type", ["dpo", "orpo", "kto"])
def test_missing_preference_column_raises(tmp_path, base_model_path, trainer_type):
    column = "label" if trainer_type == "kto" else "rejected"
    dataset = _dataset(trainer_type, True).drop(columns=column)

    with pytest.raises(ValueError, match=f"{trainer_type.upper()} trainer needs the column `{column}`"):
        _train(_config(base_model_path, trainer_type), dataset, tmp_path)


def test_ambiguous_kto_labels_raise(tmp_path, base_model_path):
    dataset = _labeled_responses(True)
    dataset["label"] = np.where(dataset["label"], "good", "bad")

    with pytest.raises(ValueError, match="KTO label column `label` must hold booleans"):
        _train(_config(base_model_path, "kto"), dataset, tmp_path)


def test_cached_dataset_keeps_the_preference_column(tmp_path, base_model_path):
    """A cache written for one rejected column must not be reused for another."""
    dataset_path = str(tmp_path / "pairs.csv")
    dataset = _pairs(prefer_first=True)
    dataset.assign(worse="plum plum").to_csv(dataset_path, index=False)
    losses = []
    for rejected_column in ("rejected", "rejected", "worse"):
        config = _config(base_model_path, "dpo", train_steps=4, rejected_column=rejected_column)
        model = LudwigModel(config, logging_level=logging.WARN)
        train_stats = model.train(dataset=dataset_path, output_directory=str(tmp_path / "results")).train_stats
        losses.append(train_stats.validation["chosen"]["loss"][-1])

    assert math.isclose(losses[0], losses[1], rel_tol=1e-6)
    assert not math.isclose(losses[0], losses[2], rel_tol=1e-6)


@pytest.mark.parametrize("trainer_type", ["dpo", "kto"])
def test_trained_model_predicts_without_the_preference_column(tmp_path, base_model_path, trainer_type):
    config = _config(base_model_path, trainer_type, train_steps=2)
    config["generation"] = {"max_new_tokens": 2}
    _train(config, _dataset(trainer_type, True), tmp_path)
    model = LudwigModel.load(str(next(tmp_path.glob("*/model"))), backend={"type": "local"})

    predictions, _ = model.predict(dataset=pd.DataFrame({"prompt": PROMPTS}))

    assert len(predictions) == len(PROMPTS)


def _evaluate_like_training(model: LudwigModel, dataset: pd.DataFrame, train_stats, response_column: str) -> None:
    """Checks that evaluating the test split gives the metrics that training reported for the same weights."""
    stats, _, _ = model.evaluate(dataset, split="test")
    reported = {name: values[-1] for name, values in train_stats["test"][response_column].items()}
    assert {"loss", "chosen_reward", "rejected_reward", "reward_margin", "reward_accuracy"} <= reported.keys()
    for name, value in reported.items():
        assert stats[response_column][name] == pytest.approx(value, rel=1e-3, abs=1e-4, nan_ok=True), name
    assert stats["combined"]["loss"] == stats[response_column]["loss"]


@pytest.mark.parametrize("adapter", ["lora", "merged", "full"])
@pytest.mark.parametrize("trainer_type", ["dpo", "orpo", "kto"])
def test_evaluate_reports_the_metrics_of_training(tmp_path, base_model_path, trainer_type, adapter):
    """``evaluate`` used to report the next token loss, which can grow while the model learns the preferences."""
    adapter_config = {
        "lora": ADAPTER,
        "merged": {**ADAPTER, "postprocessor": {"merge_adapter_into_base_model": True}},
        "full": None,
    }[adapter]
    config = _config(
        base_model_path, trainer_type, adapter_config, train_steps=4, steps_per_checkpoint=4, eval_batch_size=4
    )
    config["generation"] = {"max_new_tokens": 2}
    dataset = _dataset(trainer_type, True)
    model, train_stats = _train(config, dataset, tmp_path)
    response_column = config["output_features"][0]["name"]
    weights = {name: weight.clone() for name, weight in model.model.model.state_dict().items()}

    _evaluate_like_training(model, dataset, train_stats, response_column)

    evaluated_weights = model.model.model.state_dict()
    assert evaluated_weights.keys() == weights.keys(), "evaluating added an adapter"
    assert all(torch.equal(evaluated_weights[name], weight) for name, weight in weights.items())
    loaded = LudwigModel.load(str(next(tmp_path.glob("*/model"))), backend={"type": "local"})
    _evaluate_like_training(loaded, dataset, train_stats, response_column)


def _continue_training(path: str, dataset: pd.DataFrame, output_directory) -> tuple[LudwigModel, object, str]:
    model = LudwigModel.load(path, backend={"type": "local"})
    train_results = model.train(dataset=dataset, output_directory=str(output_directory), skip_save_processed_input=True)
    train_stats = train_results.train_stats
    run_directory = train_results.output_directory
    return model, train_stats, run_directory


@pytest.mark.parametrize("adapter", ["merged", "full"])
@pytest.mark.parametrize("trainer_type", ["dpo", "kto"])
def test_evaluate_uses_the_reference_of_continued_training(tmp_path, base_model_path, trainer_type, adapter):
    """The reference is the model that the last training started from, which is no longer the base model."""
    adapter_config = (
        {**ADAPTER, "postprocessor": {"merge_adapter_into_base_model": True}} if adapter == "merged" else None
    )
    config = _config(
        base_model_path, trainer_type, adapter_config, train_steps=4, steps_per_checkpoint=4, eval_batch_size=4
    )
    config["generation"] = {"max_new_tokens": 2}
    dataset = _dataset(trainer_type, True)
    _train(config, dataset, tmp_path / "first")
    model, train_stats, _ = _continue_training(
        str(next((tmp_path / "first").glob("*/model"))), dataset, tmp_path / "second"
    )
    response_column = config["output_features"][0]["name"]

    _evaluate_like_training(model, dataset, train_stats, response_column)

    model.save(str(tmp_path / "copy"))
    for path in (next((tmp_path / "second").glob("*/model")), tmp_path / "copy"):
        loaded = LudwigModel.load(str(path), backend={"type": "local"})
        _evaluate_like_training(loaded, dataset, train_stats, response_column)


def test_models_trained_from_the_base_model_do_not_store_it(tmp_path, base_model_path):
    config = _config(base_model_path, "dpo", adapter=None, train_steps=2)
    model, _ = _train(config, _pairs(True), tmp_path)
    assert not list(tmp_path.glob("**/starting_weights"))

    # Saving over a model that had other starting weights must not leave them there.
    (tmp_path / "saved" / "starting_weights").mkdir(parents=True)
    model.save(str(tmp_path / "saved"))
    assert not (tmp_path / "saved" / "starting_weights").exists()


@pytest.mark.parametrize("trainer_type", ["finetune", "dpo"])
def test_resumed_adapter_training_keeps_the_merged_weights_under_it(
    tmp_path, base_model_path, trainer_type, monkeypatch
):
    """Checkpoints only hold the adapter, so the weights that an earlier adapter was merged into have to be restored."""
    adapter = {**ADAPTER, "postprocessor": {"merge_adapter_into_base_model": True}}
    config = _config(base_model_path, trainer_type, adapter, train_steps=6)
    _train(config, _pairs(True), tmp_path / "first")
    model, _, run_directory = _continue_training(
        str(next((tmp_path / "first").glob("*/model"))), _pairs(True), tmp_path / "second"
    )
    trained = model.model.model.cpu().state_dict()

    restore_starting_weights = LLM.restore_starting_weights
    trainable = []

    def record_trainable(llm, save_path):
        parameters = dict(llm.model.named_parameters())
        assert restore_starting_weights(llm, save_path)
        restored = dict(llm.model.named_parameters())
        assert all(restored[name] is parameter for name, parameter in parameters.items())
        trainable.extend(name for name, parameter in restored.items() if parameter.requires_grad)

    monkeypatch.setattr(LLM, "restore_starting_weights", record_trainable)
    # All steps are done already, so resuming only restores the model.
    resumed = LudwigModel(config, logging_level=logging.WARN)
    resumed.train(dataset=_pairs(True), model_resume_path=run_directory, skip_save_processed_input=True)

    assert trainable and all("lora_" in name for name in trainable)
    for name, weight in resumed.model.model.cpu().state_dict().items():
        assert torch.allclose(weight, trained[name], atol=1e-5), name

    # Loading the last checkpoint instead of the final weights needs them too. It has the adapter, not merged yet.
    checkpoint = LudwigModel.load(f"{run_directory}/model", backend={"type": "local"}, from_checkpoint=True)
    under_adapter = checkpoint.model.model.unload().cpu().state_dict()
    starting = AutoModelForCausalLM.from_pretrained(f"{run_directory}/model/starting_weights").state_dict()
    for name, weight in under_adapter.items():
        assert torch.equal(weight, starting[name]), name


def test_saving_through_a_symbolic_link_keeps_the_starting_weights(tmp_path, base_model_path):
    config = _config(base_model_path, "dpo", adapter=None, train_steps=2)
    _train(config, _pairs(True), tmp_path / "first")
    _, _, run_directory = _continue_training(
        str(next((tmp_path / "first").glob("*/model"))), _pairs(True), tmp_path / "second"
    )
    (tmp_path / "link").symlink_to(run_directory)
    model = LudwigModel.load(f"{run_directory}/model", backend={"type": "local"})
    before = sorted(path.name for path in Path(run_directory, "model", "starting_weights").iterdir())

    model.save(str(tmp_path / "link" / "model"))

    assert before and before == sorted(path.name for path in Path(run_directory, "model", "starting_weights").iterdir())


def test_model_can_be_saved_after_its_directory_was_moved(tmp_path, base_model_path, caplog):
    config = _config(base_model_path, "dpo", adapter=None, train_steps=2)
    _train(config, _pairs(True), tmp_path / "first")
    _, _, run_directory = _continue_training(
        str(next((tmp_path / "first").glob("*/model"))), _pairs(True), tmp_path / "second"
    )
    model = LudwigModel.load(f"{run_directory}/model", backend={"type": "local"}, logging_level=logging.WARNING)
    Path(run_directory).rename(tmp_path / "moved")

    other_weights = tmp_path / "saved" / "starting_weights"
    other_weights.mkdir(parents=True)
    (other_weights / "marker").touch()

    with caplog.at_level(logging.WARNING):
        model.save(str(tmp_path / "saved"))

    assert "are no longer at" in caplog.text
    # They may belong to another model, so they are neither used nor deleted.
    assert not other_weights.exists()
    assert len(list((tmp_path / "saved").glob("starting_weights_unverified_*/marker"))) == 1
    assert (tmp_path / "saved" / "training_set_metadata.json").exists()
    with pytest.raises(FileNotFoundError, match="Load the model from its new location"):
        model.model.load_starting_model()


def test_grpo_samples_with_the_settings_of_the_config(base_model_path):
    """The settings have no effect on inference with `do_sample: false`, but GRPO always samples."""
    config = _config(base_model_path, "grpo", grpo_reward_function="tests.unused:reward")
    config["generation"] = {"do_sample": False, "temperature": 0.7, "top_p": 0.5, "max_new_tokens": 2}
    model = LudwigModel(config, logging_level=logging.WARN)
    llm = LudwigModel.create_model(model.config_obj)
    used = []
    trainer = GRPOTrainer.__new__(GRPOTrainer)  # without creating an optimizer
    trainer.model, trainer.num_generations, trainer._warned_low_temperature = llm, 2, False
    llm.model.generate = lambda input_ids, generation_config, **_: used.append(generation_config) or input_ids

    trainer._sample_completions(torch.tensor([[4, 5]]))

    assert (used[0].do_sample, used[0].temperature, used[0].top_p) == (True, 0.7, 0.5)
    assert llm.generation.temperature is None


@pytest.mark.parametrize("split", ["full", "test"])
def test_evaluate_without_the_preference_column_warns(tmp_path, base_model_path, split, caplog):
    config = _config(base_model_path, "dpo", train_steps=2)
    config["generation"] = {"max_new_tokens": 2}
    model, _ = _train(config, _pairs(True), tmp_path)

    with caplog.at_level(logging.WARNING, logger="ludwig.api"):
        stats, _, _ = model.evaluate(_pairs(True).drop(columns="rejected"), split=split)

    assert "the dataset has no column `rejected`" in caplog.text
    assert "loss" in stats["chosen"] and "reward_margin" not in stats["chosen"]


def test_split_ignores_rows_without_a_rejected_response(tmp_path, base_model_path):
    """Training drops these rows before splitting, so evaluation has to do the same to get the same test split."""
    dataset = _pairs(True)
    dataset["prompt"] = [f"{prompt} {word}" for prompt, word in zip(dataset["prompt"], WORDS * 2)]
    dataset.loc[::5, "rejected"] = None
    model, _ = _train(_config(base_model_path, "dpo", train_steps=2), dataset, tmp_path)
    trained = model.preprocess(dataset, skip_save_processed_input=True).test_set

    for include_outputs in (True, False):
        evaluated, _ = preprocess_for_prediction(
            model.config_obj, dataset, model.training_set_metadata, split="test", include_outputs=include_outputs
        )
        column = next(iter(model.model.input_features.values())).proc_column
        assert evaluated.size == trained.size
        assert [list(row) for row in evaluated.dataset[column]] == [list(row) for row in trained.dataset[column]]

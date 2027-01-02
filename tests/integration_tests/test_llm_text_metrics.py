"""Checks the metrics of LLMs with text outputs against values computed from the model itself.

The tests train a tiny causal LM built here from a config, with random weights and its own tokenizer, so nothing is
downloaded. The responses have different lengths, because the errors that these tests guard against come from comparing
tokens at the wrong positions.
"""

import copy
import json
import logging
import math

import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from ludwig.api import LudwigModel
from ludwig.constants import MAXIMIZE, RESPONSE, TEXT
from ludwig.models.llm import LLM
from ludwig.modules.metric_modules import LudwigMetric
from ludwig.modules.metric_registry import get_metric_feature_type_registry, get_metric_registry, register_metric

pytestmark = pytest.mark.integration_tests_i

WORDS = list("abcdefghij")
EOS_ID = 2
# The prompt is a letter, the response the letters after it.
ROWS = [(WORDS[i % 10], " ".join(WORDS[(i + k) % 10] for k in range(1, 2 + i % 4))) for i in range(40)]
TEST_ROWS = ROWS[30:]


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerFast:
    vocabulary = {word: index for index, word in enumerate(["<pad>", "<s>", "</s>", "<unk>", *WORDS])}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>"
    )


@pytest.fixture(scope="module")
def base_model_path(tmp_path_factory, tokenizer) -> str:
    path = str(tmp_path_factory.mktemp("tiny_llama"))
    tokenizer.save_pretrained(path)
    torch.manual_seed(0)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(tokenizer),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=EOS_ID,
        )
    ).save_pretrained(path)
    return path


@pytest.mark.parametrize("streaming", [False, True])
def test_generate_without_quantization_on_cpu(base_model_path, tokenizer, monkeypatch, streaming):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = LudwigModel(
        {
            "model_type": "llm",
            "base_model": base_model_path,
            "input_features": [{"name": "prompt", "type": "text"}],
            "output_features": [{"name": "answer", "type": "text"}],
            "trainer": {"type": "none"},
            "generation": {"max_new_tokens": 4, "do_sample": False},
        },
        backend="local",
    )
    inputs = tokenizer("a b", return_tensors="pt", return_token_type_ids=False)
    expected = model.model.model.generate(**inputs, generation_config=model.model.generation)

    assert model.generate("a b", streaming=streaming) == tokenizer.decode(expected[0], skip_special_tokens=True)

    # A longer prompt in the same batch must not change the shorter one's greedy continuation.
    prompts = ["a", "a b c"]
    expected_texts = [model.generate(prompt, streaming=streaming) for prompt in prompts]
    assert model.generate(prompts, streaming=streaming) == expected_texts


def _train(
    base_model_path: str,
    tmp_path,
    loss: str = "next_token_softmax_cross_entropy",
    generation: dict | None = None,
    **trainer_overrides,
):
    dataset = pd.DataFrame(ROWS, columns=["prompt", "answer"])
    dataset["split"] = [0] * 20 + [1] * 10 + [2] * 10
    config = {
        "model_type": "llm",
        "base_model": base_model_path,
        "input_features": [{"name": "prompt", "type": "text"}],
        "output_features": [{"name": "answer", "type": "text", "loss": {"type": loss}}],
        "preprocessing": {"split": {"type": "fixed"}},
        "generation": {"max_new_tokens": 8, "do_sample": False, **(generation or {})},
        "trainer": {
            "type": "finetune",
            "epochs": 12,
            "learning_rate": 0.01,
            "learning_rate_scheduler": {"warmup_fraction": 0.0},
            "batch_size": 4,
            "eval_batch_size": 4,  # the last batch is smaller, but must not count more
            **trainer_overrides,
        },
        "backend": {"type": "local"},
    }
    model = LudwigModel(config, logging_level=logging.ERROR)
    results = model.train(dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    return model, dataset, results


def _expected_metrics(model: LudwigModel, tokenizer) -> dict[str, float]:
    """Computes the metrics of the test rows one by one, without any padding."""
    hf_model = model.model.model.eval()
    device = next(hf_model.parameters()).device
    total_loss, num_correct, num_tokens, num_exact = 0.0, 0, 0, 0
    for prompt, answer in TEST_ROWS:
        prompt_ids = tokenizer.encode(prompt)
        answer_ids = torch.tensor(tokenizer.encode(answer) + [EOS_ID], device=device)
        input_ids = torch.cat([torch.tensor(prompt_ids, device=device), answer_ids])[None]
        with torch.no_grad():
            logits = hf_model(input_ids).logits[0, len(prompt_ids) - 1 : -1].float()
        total_loss += torch.nn.functional.cross_entropy(logits, answer_ids, reduction="sum").item()
        is_correct = logits.argmax(dim=-1) == answer_ids
        num_correct += is_correct.sum().item()
        num_exact += int(is_correct.all())
        num_tokens += len(answer_ids)
    loss = total_loss / num_tokens
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "next_token_perplexity": math.exp(loss),
        "token_accuracy": num_correct / num_tokens,
        "sequence_accuracy": num_exact / len(TEST_ROWS),
    }


@pytest.mark.parametrize("loss", ["next_token_softmax_cross_entropy", "sequence_softmax_cross_entropy"])
def test_metrics_compare_each_token_with_its_prediction(tmp_path, base_model_path, tokenizer, loss):
    model, dataset, results = _train(base_model_path, tmp_path, loss)
    expected = _expected_metrics(model, tokenizer)
    assert expected["token_accuracy"] > 0.3, "the model learned too little for a meaningful comparison"

    # The model has the weights of the checkpoint with the best validation loss.
    validation_losses = results.train_stats.validation["answer"]["loss"]
    best = validation_losses.index(min(validation_losses))
    reported = {name: values[best] for name, values in results.train_stats.test["answer"].items()}
    assert {name: reported[name] for name in expected} == pytest.approx(expected, rel=1e-3)

    evaluated, _, _ = model.evaluate(dataset, split="test")
    # Greedy generation returns the expected response exactly if every token of it is the most likely one. The other
    # accuracy differs: a wrong token changes what is generated after it.
    del expected["token_accuracy"]
    assert {name: evaluated["answer"][name] for name in expected} == pytest.approx(expected, rel=1e-3)
    assert evaluated["combined"]["loss"] == pytest.approx(expected["loss"], rel=1e-3)


def test_evaluate_compares_generated_tokens_from_the_first_one(tmp_path, base_model_path, tokenizer):
    model, dataset, _ = _train(base_model_path, tmp_path)
    evaluated, predictions, _ = model.evaluate(dataset, split="test", collect_predictions=True)

    num_correct, num_tokens = 0, 0
    for (_, answer), generated in zip(TEST_ROWS, predictions["answer_predictions"]):
        words, generated = answer.split(), list(generated)
        # The token after the response has to end it. It is decoded as an empty string, like the padding after it, which
        # is not part of what was generated.
        if "" in generated:
            generated = generated[: generated.index("") + 1]
        num_correct += sum(a == b for a, b in zip([*words, ""], generated))
        num_tokens += len(words) + 1

    assert evaluated["answer"]["token_accuracy"] == pytest.approx(num_correct / num_tokens)


@pytest.mark.parametrize("packing", [False, True])
def test_training_counts_eos_when_it_is_also_padding(tmp_path, base_model_path, packing):
    path = tmp_path / "pad_is_eos"
    tokenizer = PreTrainedTokenizerFast.from_pretrained(base_model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(path)
    LlamaForCausalLM.from_pretrained(base_model_path).save_pretrained(path)

    output = tmp_path / "run"
    _train(str(path), output, epochs=1, packing=packing, should_shuffle=False)

    # Each training row contributes its prompt, answer and one EOS, regardless of how the rows are padded.
    expected = sum(len(tokenizer.encode(x)) + len(tokenizer.encode(y)) + 1 for x, y in ROWS[:20])
    progress = json.loads(next(output.glob("*/model/training_progress.json")).read_text())
    assert progress["total_tokens_used"] == expected


def test_packing_trains_the_same_model(tmp_path, base_model_path, monkeypatch):
    overrides = {"epochs": 2, "should_shuffle": False}
    model, _, _ = _train(base_model_path, tmp_path / "padded", **overrides)
    shapes = []
    forward = LLM.forward

    def record_shape(llm, inputs, mask=None):
        outputs = forward(llm, inputs, mask)
        if llm.training:
            shapes.append((llm.model_inputs.shape[0], len(next(iter(inputs[0].values())))))
        return outputs

    monkeypatch.setattr(LLM, "forward", record_shape)
    packed_model, _, _ = _train(base_model_path, tmp_path / "packed", packing=True, **overrides)

    assert shapes and all(num_rows < num_examples for num_rows, num_examples in shapes)
    for weight, packed_weight in zip(model.model.model.parameters(), packed_model.model.model.parameters()):
        assert torch.allclose(weight, packed_weight, atol=1e-4)


def test_packing_reports_the_same_training_metrics(tmp_path, base_model_path):
    """Several sequences share a row, but each one counts for the sequence accuracy."""
    overrides = {"epochs": 8, "should_shuffle": False}
    _, _, padded = _train(base_model_path, tmp_path / "padded", **overrides)
    _, _, packed = _train(base_model_path, tmp_path / "packed", packing=True, **overrides)

    metrics = padded.train_stats.training["answer"]
    assert max(metrics["sequence_accuracy"]) > 0
    for name in ("loss", "token_accuracy", "sequence_accuracy", "perplexity", "next_token_perplexity"):
        assert packed.train_stats.training["answer"][name] == pytest.approx(metrics[name], rel=0.02), name


def test_metrics_of_texts_get_the_whole_response(tmp_path, base_model_path, monkeypatch):
    """The generated text goes on where the expected one ends, and both can be decoded."""
    texts = []

    @register_metric("recorded_text", [TEXT], MAXIMIZE, RESPONSE)
    class RecordedText(LudwigMetric):
        def __init__(self, **kwargs):
            super().__init__()

        def update(self, preds, target):
            texts.extend(zip(target, preds))

        def compute(self):
            return torch.tensor(0.0)

    try:
        model, dataset, _ = _train(base_model_path, tmp_path, epochs=1)
        texts.clear()
        _, predictions, _ = model.evaluate(dataset, split="test", collect_predictions=True)
    finally:
        get_metric_registry().pop("recorded_text")
        get_metric_feature_type_registry()[TEXT].pop("recorded_text")

    assert [target for target, _ in texts] == [answer for _, answer in TEST_ROWS]
    assert [text for _, text in texts] == [" ".join(filter(None, row)) for row in predictions["answer_predictions"]]
    assert any(len(text) > len(target) for target, text in texts)


def test_contrastive_search_settings_survive_training(tmp_path, base_model_path):
    """Transformers refuses to save them, which must not lose the trained model."""
    _train(base_model_path, tmp_path, generation={"penalty_alpha": 0.6, "top_k": 4}, epochs=1)

    loaded = LudwigModel.load(str(next(tmp_path.glob("*/model"))), backend={"type": "local"})

    assert (loaded.model.generation.penalty_alpha, loaded.model.generation.top_k) == (0.6, 4)
    with pytest.raises(ValueError, match="trust_remote_code: true"):
        loaded.predict(pd.DataFrame({"prompt": ["a"]}))


def test_saving_keeps_all_stop_tokens(tmp_path, base_model_path, tokenizer):
    """Chat models end a turn with another token than the one of the tokenizer."""
    end_of_turn_id = tokenizer.convert_tokens_to_ids("j")
    hf_model = LlamaForCausalLM.from_pretrained(base_model_path)
    hf_model.generation_config.eos_token_id = [EOS_ID, end_of_turn_id]
    hf_model.save_pretrained(tmp_path / "chat")
    tokenizer.save_pretrained(tmp_path / "chat")

    model, _, _ = _train(str(tmp_path / "chat"), tmp_path / "run", epochs=1)
    loaded = LudwigModel.load(str(next((tmp_path / "run").glob("*/model"))), backend={"type": "local"})

    for llm in (model.model, loaded.model):
        assert llm.stop_token_ids == [EOS_ID, end_of_turn_id]
        assert llm.model.generation_config.eos_token_id == [EOS_ID, end_of_turn_id]


@pytest.mark.parametrize(
    "version, adds_bos, is_warned", [("0.18.2", True, True), ("0.18.3", True, False), ("0.18.2", False, False)]
)
def test_warns_about_models_trained_with_a_start_token(
    tmp_path, base_model_path, tokenizer, caplog, version, adds_bos, is_warned
):
    path = str(tmp_path / "base")
    LlamaForCausalLM.from_pretrained(base_model_path).save_pretrained(path)
    adding_tokenizer = copy.deepcopy(tokenizer)
    if adds_bos:
        adding_tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
            single="<s> $A", special_tokens=[("<s>", tokenizer.bos_token_id)]
        )
    adding_tokenizer.save_pretrained(path)
    _train(path, tmp_path / "run", epochs=1)
    model_path = next((tmp_path / "run").glob("*/model"))
    config = json.loads((model_path / "model_hyperparameters.json").read_text())
    (model_path / "model_hyperparameters.json").write_text(json.dumps({**config, "ludwig_version": version}))

    for _ in range(2):  # saving updates the Ludwig version of the model, but not what it learned
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            model = LudwigModel.load(str(model_path), backend={"type": "local"}, logging_level=logging.WARNING)
        assert ("between each prompt and its response" in caplog.text) is is_warned
        model_path = tmp_path / "saved_again"
        model.save(str(model_path))
        config = json.loads((model_path / "model_hyperparameters.json").read_text())
        (model_path / "model_hyperparameters.json").write_text(json.dumps({**config, "ludwig_version": "0.18.3"}))


@pytest.mark.parametrize(
    "generation",
    [
        {},
        {"num_beams": 3},
        {"eos_token_id": 13},
        # These forbid the only tokens that a label can continue with.
        {"min_new_tokens": 4},
        {"min_new_tokens": 4, "do_sample": True},
        {"min_new_tokens": 4, "num_beams": 3},
        {"no_repeat_ngram_size": 1, "do_sample": True},
    ],
)
def test_constrained_generation_returns_labels(tmp_path, base_model_path, generation):
    """The untrained model would write anything else. One label contains another one, and both have several tokens."""
    labels = ["b c", "a b c", "d"]
    dataset = pd.DataFrame({"prompt": WORDS, "label": [labels[i % 3] for i in range(10)]})
    config = {
        "model_type": "llm",
        "base_model": base_model_path,
        "input_features": [{"name": "prompt", "type": "text"}],
        "output_features": [
            {
                "name": "label",
                "type": "category",
                "preprocessing": {"fallback_label": "d"},
                "decoder": {
                    "type": "category_extractor",
                    "constrain_to_vocabulary": True,
                    "match": {label: {"type": "contains", "value": label} for label in labels},
                },
            }
        ],
        "generation": {"max_new_tokens": 5, "do_sample": False, **generation},
        "backend": {"type": "local"},
    }
    model = LudwigModel(config, logging_level=logging.ERROR)
    model.train(dataset, output_directory=str(tmp_path), skip_save_processed_input=True)
    llm, tokenizer = model.model, model.model.tokenizer
    generated = []
    original_generate = llm.model.generate

    def generate(**kwargs):
        outputs = original_generate(**kwargs)
        new_ids = outputs.sequences[0, kwargs["input_ids"].shape[1] :]
        generated.append(tokenizer.decode(new_ids, skip_special_tokens=False).split())
        return outputs

    llm.model.generate = generate
    predictions, _ = model.predict(dataset)

    stop_token = tokenizer.convert_ids_to_tokens(llm.stop_token_ids[0])
    for tokens, prediction in zip(generated, predictions["label_predictions"], strict=True):
        assert " ".join(tokens[: tokens.index(stop_token)]) == prediction

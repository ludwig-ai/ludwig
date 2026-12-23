"""Checks the metrics of LLMs with text outputs against values computed from the model itself.

The tests train a tiny causal LM built here from a config, with random weights and its own tokenizer, so nothing is
downloaded. The responses have different lengths, because the errors that these tests guard against come from comparing
tokens at the wrong positions.
"""

import logging
import math

import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from ludwig.api import LudwigModel
from ludwig.models.llm import LLM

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


def _train(base_model_path: str, tmp_path, loss: str = "next_token_softmax_cross_entropy", **trainer_overrides):
    dataset = pd.DataFrame(ROWS, columns=["prompt", "answer"])
    dataset["split"] = [0] * 20 + [1] * 10 + [2] * 10
    config = {
        "model_type": "llm",
        "base_model": base_model_path,
        "input_features": [{"name": "prompt", "type": "text"}],
        "output_features": [{"name": "answer", "type": "text", "loss": {"type": loss}}],
        "preprocessing": {"split": {"type": "fixed"}},
        "generation": {"max_new_tokens": 8, "do_sample": False},
        "trainer": {
            "type": "finetune",
            "epochs": 12,
            "learning_rate": 0.01,
            "learning_rate_scheduler": {"warmup_fraction": 0.0},
            "batch_size": 4,
            "eval_batch_size": 10,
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

"""Tests for picking the generation scores that belong to the sequence ``generate`` returned."""

from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModelForCausalLM, GenerationConfig

from ludwig.models.llm import scores_of_returned_sequence

TINY_MODEL = "hf-internal-testing/tiny-random-GPTJForCausalLM"


def test_follows_beam_indices_and_stops_when_sequence_finished():
    step_one = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    step_two = torch.tensor([[4.0, 5.0], [6.0, 7.0]])
    step_three = torch.tensor([[8.0, 9.0], [10.0, 11.0]])
    outputs = SimpleNamespace(scores=(step_one, step_two, step_three), beam_indices=torch.tensor([[1, 0, -1]]))

    selected = scores_of_returned_sequence(outputs)

    assert len(selected) == 2
    assert torch.equal(selected[0], torch.tensor([2.0, 3.0]))
    assert torch.equal(selected[1], torch.tensor([4.0, 5.0]))


def test_without_scores_returns_empty_tuple():
    assert scores_of_returned_sequence(SimpleNamespace(scores=None)) == ()


@pytest.mark.parametrize("num_beams", [1, 4])
def test_selected_scores_match_the_returned_tokens(num_beams):
    """Each selected row must score the token that was actually generated, as transformers computes it."""
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(TINY_MODEL)
    input_ids = torch.tensor([[5, 17, 42, 8]])
    model_outputs = model.generate(
        input_ids,
        generation_config=GenerationConfig(num_beams=num_beams, max_new_tokens=5, do_sample=False, pad_token_id=0),
        return_dict_in_generate=True,
        output_scores=True,
    )

    selected = scores_of_returned_sequence(model_outputs)
    generated_tokens = model_outputs.sequences[0, input_ids.shape[1] :]
    expected_token_scores = model.compute_transition_scores(
        model_outputs.sequences,
        model_outputs.scores,
        getattr(model_outputs, "beam_indices", None),
        normalize_logits=False,
    )[0]

    assert len(selected) == generated_tokens.shape[0]
    for step, step_scores in enumerate(selected):
        assert step_scores.shape == (model.config.vocab_size,)
        assert torch.allclose(step_scores[generated_tokens[step]], expected_token_scores[step])

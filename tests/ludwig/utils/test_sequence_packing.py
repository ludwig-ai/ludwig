"""Tests for sequence packing utilities."""

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from ludwig.utils.sequence_packing import keeps_packed_sequences_apart, pack_sequences, unpack_sequences


def _pack(lengths, max_length, **kwargs):
    """Packs sequences whose tokens are 10 for the first one, 20 for the second one and so on."""
    sequences = [torch.full((length,), 10 * (index + 1)) for index, length in enumerate(lengths)]
    return pack_sequences(sequences, [sequence + 1 for sequence in sequences], max_length=max_length, **kwargs)


def test_rows_are_as_long_as_the_fullest_one():
    packed = _pack([3, 2, 1], max_length=100, pad_token_id=9)

    assert packed.input_ids.tolist() == [[10, 10, 10, 20, 20, 30]]
    assert packed.target_ids.tolist() == [[-100, 11, 11, -100, 21, -100]]
    assert packed.position_ids.tolist() == [[0, 1, 2, 0, 1, 0]]


def test_sequences_that_do_not_fit_start_a_new_row():
    packed = _pack([2, 5], max_length=6, pad_token_id=9)

    assert packed.input_ids.tolist() == [[20, 20, 20, 20, 20], [10, 10, 9, 9, 9]]
    assert packed.target_ids[1].tolist() == [-100, 11, -100, -100, -100]


def test_limits_the_sequences_per_row():
    assert _pack([1, 1, 1, 1, 1], max_length=8, max_sequences_per_pack=2).input_ids.shape == (3, 2)


def _tiny_model(model_type: str, **overrides):
    config = AutoConfig.for_model(
        model_type, vocab_size=16, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, **overrides
    )
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config).eval()


LLAMA = {"intermediate_size": 32, "num_key_value_heads": 2, "pad_token_id": 0}


@pytest.mark.parametrize(
    "model_type, overrides",
    [
        ("llama", {**LLAMA, "attn_implementation": "sdpa"}),
        ("llama", {**LLAMA, "attn_implementation": "eager"}),
        ("mistral", {**LLAMA, "sliding_window": 2}),  # shorter than the sequences
        ("gpt2", {}),  # learned positions
    ],
    ids=["sdpa", "eager", "sliding_window", "learned_positions"],
)
def test_packed_sequences_have_the_logits_they_have_alone(model_type, overrides):
    model = _tiny_model(model_type, **overrides)
    sequences = [torch.tensor([5, 6, 7, 8]), torch.tensor([9, 10, 11]), torch.tensor([12, 13, 14, 15, 3])]
    packed = pack_sequences(sequences, sequences, max_length=7)
    assert packed.input_ids.tolist() == [[12, 13, 14, 15, 3, 0, 0], [5, 6, 7, 8, 9, 10, 11]]

    with torch.no_grad():
        logits = model(packed.input_ids, position_ids=packed.position_ids, use_cache=False).logits
        for row, start, sequence in [(0, 0, sequences[2]), (1, 0, sequences[0]), (1, 4, sequences[1])]:
            alone = model(sequence[None]).logits[0]
            assert torch.allclose(logits[row, start : start + len(sequence)], alone, atol=1e-5)


def test_detects_models_that_mix_sequences():
    llama, mamba = _tiny_model("llama", **LLAMA), _tiny_model("mamba")
    device = torch.device("cpu")
    with torch.no_grad():
        assert keeps_packed_sequences_apart(
            lambda ids, positions: llama(ids, position_ids=positions, use_cache=False).logits, device
        )
        assert not keeps_packed_sequences_apart(lambda ids, positions: llama(ids, use_cache=False).logits, device)
        assert not keeps_packed_sequences_apart(lambda ids, positions: mamba(ids, use_cache=False).logits, device)


def test_refuses_a_sequence_that_is_too_long():
    with pytest.raises(ValueError, match="Cannot pack a sequence of 7 tokens into rows of at most 6 tokens"):
        _pack([7], max_length=6)


def test_unpack_sequences():
    packed = _pack([2, 5], max_length=6, pad_token_id=9)
    unpacked = unpack_sequences(packed.input_ids, packed.position_ids, padding_value=0)
    padding = [[9, 0, 0, 0, 0]] * 3
    assert unpacked.tolist() == [[20, 20, 20, 20, 20], [10, 10, 0, 0, 0], *padding]

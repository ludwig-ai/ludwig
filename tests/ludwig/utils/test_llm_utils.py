from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from ludwig.modules.training_hooks import NEFTuneHook
from ludwig.utils.llm_utils import (
    add_left_padding,
    align_generated_ids_with_targets,
    create_attention_mask,
    FALLBACK_CONTEXT_LEN,
    generate_merged_ids,
    get_context_len,
    get_effective_generation_settings,
    get_remote_code_arguments,
    get_response_ids,
    has_padding_token,
    load_pretrained_from_config,
    locate_targets,
    remove_left_padding,
)
from ludwig.utils.tokenizers import HFTokenizer

pytestmark = [pytest.mark.llm]

# Pad token ID is 1 for OPT even though it uses the GPT2 tokenizer
# BOS token ID is 2
TEST_MODEL_NAME = "hf-internal-testing/tiny-random-OPTForCausalLM"


@pytest.fixture
def tokenizer():
    return HFTokenizer(TEST_MODEL_NAME).tokenizer


@pytest.fixture
def input_ids():
    # Provide sample input IDs tensor
    return torch.tensor([[3, 4, 5], [6, 7, 8]])


@pytest.fixture
def target_ids():
    # Provide sample target IDs tensor
    return torch.tensor([[9, 10, 11], [12, 13, 14]])


class TestSetContextLen:
    def test_max_sequence_length(self):
        # Test when 'max_sequence_length' is present in the model configuration
        config = AutoConfig.from_pretrained("huggyllama/llama-7b")
        assert get_context_len(config) == config.max_sequence_length

    def test_max_position_embeddings(self):
        # Test when 'max_position_embeddings' is present in the model configuration
        config = AutoConfig.from_pretrained("huggyllama/llama-7b")
        del config.max_sequence_length
        assert get_context_len(config) == config.max_position_embeddings

    def test_n_positions(self):
        # Test when 'n_positions' is present in the model configuration
        config = AutoConfig.from_pretrained("hf-internal-testing/tiny-random-GPTJForCausalLM")
        assert get_context_len(config) == config.n_positions

    def test_default_value(self):
        config = AutoConfig.from_pretrained("hf-internal-testing/tiny-random-GPTJForCausalLM")
        del config.n_positions
        assert get_context_len(config) == FALLBACK_CONTEXT_LEN


def test_load_pretrained_from_config_multimodal():
    config_obj = SimpleNamespace(
        base_model="some/vlm", is_multimodal=True, model_parameters=None, quantization=None, trust_remote_code=False
    )
    with mock.patch("transformers.AutoModelForImageTextToText.from_pretrained") as from_pretrained:
        model = load_pretrained_from_config(config_obj)

    assert model is from_pretrained.return_value
    from_pretrained.assert_called_once_with("some/vlm", trust_remote_code=False, dtype=torch.float32)


def test_has_padding_token_with_padding_tokens(tokenizer):
    input_sentence = "This is an example sentence."
    input_ids = tokenizer([input_sentence])
    input_ids["input_ids"] = torch.tensor(input_ids["input_ids"])
    padded_input_ids = torch.nn.functional.pad(input_ids["input_ids"], (10 - len(input_ids["input_ids"]), 1), value=1)

    assert has_padding_token(padded_input_ids, tokenizer)


def test_has_padding_token_without_padding_tokens(tokenizer):
    input_sentence = "This is an example sentence."
    input_ids = tokenizer([input_sentence])
    input_ids["input_ids"] = torch.tensor(input_ids["input_ids"])

    assert not has_padding_token(input_ids["input_ids"], tokenizer)


@pytest.mark.parametrize(
    "input_ids, expected",
    [
        # No padding
        (torch.tensor([5]), torch.tensor([5])),
        (torch.tensor([5, 3]), torch.tensor([5, 3])),
        # Padding
        (torch.tensor([1, 5, 5, 3]), torch.tensor([5, 5, 3])),
        # EOS token
        (torch.tensor([2, 5, 5, 3]), torch.tensor([2, 5, 5, 3])),
        # Padding + EOS token
        (torch.tensor([1, 2, 5, 5, 3]), torch.tensor([2, 5, 5, 3])),
    ],
)
def test_remove_left_padding(input_ids, expected, tokenizer):
    assert torch.equal(remove_left_padding(input_ids, tokenizer).squeeze(0), expected)


@pytest.mark.parametrize(
    "input_ids, max_length, pad_value, expected",
    [
        (torch.tensor([1, 2, 3]), 3, 0, torch.tensor([1, 2, 3])),
        (torch.tensor([1, 2, 3]), 5, 0, torch.tensor([0, 0, 1, 2, 3])),
        (torch.tensor([4, 5, 6, 7]), 6, 2, torch.tensor([2, 2, 4, 5, 6, 7])),
        (torch.tensor([8, 9]), 3, 1, torch.tensor([1, 8, 9])),
    ],
)
def test_add_left_padding(input_ids, max_length, pad_value, expected):
    padded = add_left_padding(input_ids, max_length, pad_value).squeeze(0)

    assert torch.equal(padded, expected)


def test_create_attention_mask_last_token_padding(tokenizer):
    input_ids = torch.tensor([3, 4, tokenizer.pad_token_id])
    attention_mask = create_attention_mask(input_ids, tokenizer)
    assert attention_mask[-1] == 1


@pytest.mark.parametrize(
    "input_ids, expected_output",
    [
        # No padding
        (torch.tensor([3, 4, 5]), torch.tensor([1, 1, 1])),
        (torch.tensor([1, 1, 4, 6, 8]), torch.tensor([0, 0, 1, 1, 1])),
        # All padding
        (torch.tensor([1, 1, 1]), torch.tensor([0, 0, 1])),
    ],
)
def test_create_attention_mask(input_ids, expected_output, tokenizer):
    attention_mask = create_attention_mask(input_ids, tokenizer)

    assert torch.equal(attention_mask, expected_output)


def test_generate_merged_ids_with_target(tokenizer, input_ids, target_ids):
    # Test case when target_ids is not None
    merged_ids, attention_masks = generate_merged_ids(input_ids, target_ids, tokenizer)
    assert torch.equal(merged_ids, torch.tensor([[3, 4, 5, 9, 10, 11, 2], [6, 7, 8, 12, 13, 14, 2]]))
    assert merged_ids.shape == (2, 7)  # Check the shape of merged_ids
    assert attention_masks.shape == (2, 7)  # Check the shape of attention_masks


def test_generate_merged_ids_masks_nonzero_padding_in_mixed_batch():
    tokenizer = SimpleNamespace(pad_token_id=1, bos_token_id=2, eos_token_id=2)
    input_ids = torch.tensor([[1, 3, 0], [4, 5, 6]])
    target_ids = torch.tensor([[1, 7], [8, 9]])

    merged_ids, attention_masks = generate_merged_ids(input_ids, target_ids, tokenizer)

    assert torch.equal(merged_ids, torch.tensor([[1, 1, 3, 0, 7, 2], [4, 5, 6, 8, 9, 2]]))
    assert torch.equal(attention_masks, torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]))


def test_generate_merged_ids_without_bos_token():
    """Qwen2 and Falcon tokenizers have no BOS token: the prompt starts right after the padding."""
    tokenizer = SimpleNamespace(pad_token_id=0, bos_token_id=None, eos_token_id=2)
    input_ids = torch.tensor([[0, 3, 4], [5, 6, 7]])
    target_ids = torch.tensor([[8], [9]])

    # Callers index the batch dimension, as with a BOS token.
    assert torch.equal(remove_left_padding(input_ids[0], tokenizer), torch.tensor([[3, 4]]))

    merged_ids, attention_masks = generate_merged_ids(input_ids, target_ids, tokenizer)

    assert torch.equal(merged_ids, torch.tensor([[0, 3, 4, 8, 2], [5, 6, 7, 9, 2]]))
    assert torch.equal(attention_masks, torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]]))


def test_generate_merged_ids_without_pad_token_falls_back_to_zero():
    tokenizer = SimpleNamespace(pad_token_id=None, bos_token_id=2, eos_token_id=2)
    # Everything before the first BOS is dropped, so the first row merges one token shorter than the second.
    input_ids = torch.tensor([[3, 2], [5, 6]])
    target_ids = torch.tensor([[7, 8], [7, 8]])

    merged_ids, _ = generate_merged_ids(input_ids, target_ids, tokenizer)

    assert torch.equal(merged_ids, torch.tensor([[0, 2, 7, 8, 2], [5, 6, 7, 8, 2]]))


# A tokenizer that reuses EOS as PAD, like Llama and Mistral once Ludwig fills in their missing pad token.
PAD_IS_EOS_TOKENIZER = SimpleNamespace(pad_token_id=2, bos_token_id=1, eos_token_id=2)
PAD_IS_ZERO_TOKENIZER = SimpleNamespace(pad_token_id=0, bos_token_id=1, eos_token_id=2)


def test_remove_left_padding_keeps_eos_when_pad_is_eos():
    # Two-turn prompt: BOS 5 EOS BOS 6, left padded with the same id as EOS.
    input_ids = torch.tensor([2, 2, 1, 5, 2, 1, 6])

    assert torch.equal(remove_left_padding(input_ids, PAD_IS_EOS_TOKENIZER)[0], torch.tensor([1, 5, 2, 1, 6]))


def test_generate_merged_ids_attends_to_eos_when_pad_is_eos():
    input_ids = torch.tensor([[2, 2, 1, 5, 2, 1, 6], [1, 7, 8, 9, 10, 11, 12]])
    target_ids = torch.tensor([[2, 1, 9], [1, 3, 4]])

    merged_ids, attention_masks = generate_merged_ids(input_ids, target_ids, PAD_IS_EOS_TOKENIZER)

    assert torch.equal(merged_ids[0, 3:], torch.tensor([1, 5, 2, 1, 6, 9, 2]))
    assert torch.equal(attention_masks[0], torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 1, 1]))
    assert torch.equal(attention_masks[1], torch.ones(10, dtype=torch.int64))


def test_generate_merged_ids_with_max_sequence_length(tokenizer, input_ids, target_ids):
    # Test case when max_sequence_length is provided
    max_sequence_length = 5
    merged_ids, attention_masks = generate_merged_ids(input_ids, target_ids, tokenizer, max_sequence_length)
    assert merged_ids.shape == (2, 5)  # Check the shape of merged_ids with truncation
    assert attention_masks.shape == (2, 5)  # Check the shape of attention_masks


def test_generate_merged_ids_padding_removal(tokenizer, input_ids, target_ids):
    # Test case to check removal of left padding from inputs and targets during merge
    padding_tokens = torch.tensor([tokenizer.pad_token_id, tokenizer.pad_token_id])

    # Adds 2 padding tokens to the left of input_ids and target_ids individually. Typically, if we just merged this
    # naively, we would expect to see [1, 1, 3, 4, 5, 1, 1, 9, 10, 11, 1], but we shouldn't see the padding tokens
    # except for the padding token at the end.
    input_ids_with_padding = torch.cat((padding_tokens.unsqueeze(0).expand(input_ids.size(0), -1), input_ids), dim=1)
    target_ids_with_padding = torch.cat((padding_tokens.unsqueeze(0).expand(target_ids.size(0), -1), target_ids), dim=1)

    merged_ids, attention_masks = generate_merged_ids(input_ids_with_padding, target_ids_with_padding, tokenizer)

    assert merged_ids.shape == (2, 7)  # Check the shape of merged_ids
    assert attention_masks.shape == (2, 7)  # Check the shape of attention_masks

    assert torch.equal(merged_ids[0][:3], input_ids[0])  # Check the input_ids part without padding
    assert torch.equal(merged_ids[0][3:-1], target_ids[0])  # Check the target_ids part without padding
    assert torch.equal(merged_ids[0][-1], torch.tensor(tokenizer.eos_token_id))  # Check the padding tokens

    assert torch.all(attention_masks == 1)


def test_generate_merged_ids_returns_tensor(tokenizer, input_ids, target_ids):
    # Test that the function returns torch.Tensor objects
    merged_ids, attention_masks = generate_merged_ids(input_ids, target_ids, tokenizer)
    assert isinstance(merged_ids, torch.Tensor)
    assert isinstance(attention_masks, torch.Tensor)


def test_locate_targets_at_any_length():
    """Rows with a prompt longer or shorter than the target, with and without left padding."""
    input_ids = torch.tensor([[0, 0, 5], [6, 7, 8]])
    target_ids = torch.tensor([[7, 9], [0, 8]])
    merged_ids, _ = generate_merged_ids(input_ids, target_ids, PAD_IS_ZERO_TOKENIZER)

    located = locate_targets(merged_ids, input_ids, target_ids, PAD_IS_ZERO_TOKENIZER)

    # The target of the second row is the last token of its prompt too, which must stay masked.
    assert merged_ids.tolist() == [[0, 5, 7, 9, 2], [6, 7, 8, 8, 2]]
    assert located.tolist() == [[-100, -100, 7, 9, 2], [-100, -100, -100, 8, 2]]


@pytest.mark.parametrize(
    "max_sequence_length, expected",
    [(4, [[-100, -100, -100, 8]]), (3, [[-100, -100, -100]]), (2, [[-100, -100]])],
)
def test_locate_truncated_targets(max_sequence_length, expected):
    input_ids, target_ids = torch.tensor([[6, 7, 8]]), torch.tensor([[8, 9]])
    merged_ids, _ = generate_merged_ids(input_ids, target_ids, PAD_IS_ZERO_TOKENIZER, max_sequence_length)
    located = locate_targets(merged_ids, input_ids, target_ids, PAD_IS_ZERO_TOKENIZER, max_sequence_length)
    assert located.tolist() == expected


def test_align_generated_ids_with_targets():
    targets = torch.tensor([[0, 0, 7], [7, 8, 9]])
    # The first response goes on after the expected end, the second one ends too early and is padded with 0.
    generated = torch.tensor([[7, 5], [2, 0]])

    aligned, aligned_targets = align_generated_ids_with_targets(generated, targets, PAD_IS_ZERO_TOKENIZER)

    assert aligned_targets.tolist() == [[7, 2, -100, -100, -100], [7, 8, 9, 2, -100]]
    assert aligned.tolist() == [[7, 5, -1, -1, -1], [2, -1, -1, -1, -1]]


@pytest.mark.parametrize(
    "settings, expected",
    [
        (
            {"do_sample": False, "temperature": 0.1, "top_k": 20},
            {"do_sample": False, "temperature": None, "top_k": None},
        ),
        ({"do_sample": True, "temperature": 0.0}, {"do_sample": False, "temperature": None}),
        ({"do_sample": True, "temperature": 0.1}, {"do_sample": True, "temperature": 0.1}),
        (
            {"num_beams": 1, "length_penalty": 2.0, "early_stopping": True},
            {"length_penalty": None, "early_stopping": None},
        ),
        (
            {"num_beams": 2, "length_penalty": 2.0, "early_stopping": True},
            {"length_penalty": 2.0, "early_stopping": True},
        ),
        ({"max_new_tokens": 8, "max_length": 32}, {"max_new_tokens": 8, "max_length": None}),
    ],
)
def test_effective_generation_settings_can_be_saved(tmp_path, settings, expected):
    effective = get_effective_generation_settings(settings)
    assert expected.items() <= effective.items()
    GenerationConfig(**effective).save_pretrained(tmp_path)  # raises an error if settings contradict each other


def _setup_models_for_neftune():
    module_without_hook = AutoModelForCausalLM.from_pretrained(TEST_MODEL_NAME)
    module_with_hook = AutoModelForCausalLM.from_pretrained(TEST_MODEL_NAME)

    # Only module_with_hook should have the NEFTuneHook
    neftune_hook = NEFTuneHook(neftune_noise_alpha=5)
    module_with_hook = neftune_hook.activate_hook(module_with_hook)

    return module_without_hook, module_with_hook


def _forward_pass_and_assert_neftune_hook(module_without_hook, module_with_hook, mode):
    assert module_with_hook.get_input_embeddings()._forward_hooks
    assert not module_without_hook.get_input_embeddings()._forward_hooks

    if mode == "train":
        module_without_hook.train()
        module_with_hook.train()
    elif mode == "eval":
        module_without_hook.eval()
        module_with_hook.eval()

    input_tensor = torch.tensor([[1, 2, 3]])
    output_tensor_with_noise = module_with_hook.get_input_embeddings()(input_tensor)
    output_tensor_without_noise = module_without_hook.get_input_embeddings()(input_tensor)

    if mode == "train":
        assert not torch.equal(output_tensor_with_noise, output_tensor_without_noise)
    elif mode == "eval":
        assert torch.equal(output_tensor_with_noise, output_tensor_without_noise)


def test_neftune_hook_with_noise_alpha_train_mode():
    """Test that the NEFTuneHook is only applied when the module is in training mode."""
    module_without_hook, module_with_hook = _setup_models_for_neftune()
    _forward_pass_and_assert_neftune_hook(module_without_hook, module_with_hook, mode="train")


def test_neftune_hook_with_noise_alpha_eval_mode():
    """Test that the NEFTuneHook is not applied when the module is in eval mode."""
    module_without_hook, module_with_hook = _setup_models_for_neftune()
    _forward_pass_and_assert_neftune_hook(module_without_hook, module_with_hook, mode="eval")


def test_response_ids_have_no_bos_and_one_eos():
    """OPT and Llama start every encoded text with BOS, and some tokenizers end it with EOS."""
    same_bos_and_eos = SimpleNamespace(pad_token_id=1, bos_token_id=2, eos_token_id=2)
    assert get_response_ids(torch.tensor([0, 1, 7, 8]), PAD_IS_ZERO_TOKENIZER).tolist() == [7, 8, 2]
    assert get_response_ids(torch.tensor([0, 1, 7, 2]), PAD_IS_ZERO_TOKENIZER).tolist() == [7, 2]
    assert get_response_ids(torch.tensor([1, 2, 7, 8]), same_bos_and_eos).tolist() == [7, 8, 2]
    assert get_response_ids(torch.tensor([0, 0]), PAD_IS_ZERO_TOKENIZER).tolist() == [2]


@pytest.mark.parametrize(
    "generated, expected_ids, expected_targets",
    [
        ([7, 8], [7, 8, -1], [7, 8, -100]),  # stopped at the maximum length, before it could end the response
        ([7, 9], [7, 9, -1], [7, 8, -100]),
        ([7, 2], [7, 2, -1, -1], [7, 8, 2, -100]),
        ([1, 7, 8, 2], [7, 8, 2, -1], [7, 8, 2, -100]),  # a model that was trained with BOS before the response
    ],
)
def test_align_generated_ids_at_the_maximum_length_and_with_bos(generated, expected_ids, expected_targets):
    ids, targets = align_generated_ids_with_targets(
        torch.tensor([generated]), torch.tensor([[1, 7, 8]]), PAD_IS_ZERO_TOKENIZER
    )
    assert ids.tolist() == [expected_ids]
    assert targets.tolist() == [expected_targets]


@pytest.mark.parametrize(
    "settings, mode",
    [
        ({"penalty_alpha": 0.1, "top_k": 2, "do_sample": False}, "contrastive search"),
        ({"num_beams": 2, "num_beam_groups": 2, "diversity_penalty": 0.5}, "group beam search"),
    ],
)
def test_decoding_with_remote_code_needs_permission(settings, mode):
    config = GenerationConfig(**get_effective_generation_settings(settings))
    assert get_remote_code_arguments(config, trust_remote_code=True) == {"trust_remote_code": True}
    with pytest.raises(ValueError, match=f"select {mode}.*trust_remote_code: true"):
        get_remote_code_arguments(config, trust_remote_code=False)


@pytest.mark.parametrize("settings", [{}, {"num_beams": 2}, {"do_sample": True, "top_k": 5}])
def test_decoding_without_remote_code(settings):
    assert get_remote_code_arguments(GenerationConfig(**settings), trust_remote_code=False) == {}


def test_other_stop_tokens_end_a_response():
    generated, targets = torch.tensor([[7, 8, 5, 0], [7, 5, 0, 0]]), torch.tensor([[7, 8], [7, 8]])

    ids, _ = align_generated_ids_with_targets(generated, targets, PAD_IS_ZERO_TOKENIZER, stop_token_ids=[2, 5])

    assert ids.tolist() == [[7, 8, 2, -1], [7, 2, -1, -1]]

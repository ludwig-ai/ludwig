import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer

from ludwig.backend import LocalBackend
from ludwig.constants import (
    ENCODER_OUTPUT,
    IGNORE_INDEX_TOKEN_ID,
    LENGTHS,
    LOGITS,
    MODEL_ECD,
    MODEL_LLM,
    PREDICTIONS,
    PREPROCESSING,
    PROBABILITIES,
    TEXT,
)
from ludwig.features import text_feature
from ludwig.schema.features.utils import get_input_feature_cls, get_output_feature_cls
from ludwig.utils.strings_utils import SpecialSymbol

TEST_MODEL_NAME = "hf-internal-testing/tiny-random-OPTForCausalLM"


def test_backwards_compatibility():
    # Tests that legacy level-based metadata keys are supported.
    metadata = {
        "SibSp": {
            "char_idx2str": ["<EOS>", "<SOS>", "<PAD>", "<UNK>", "0", "1", "2", "4", "3", "8", "5"],
            "char_max_sequence_length": 3,
            "char_pad_idx": 2,
            "char_pad_symbol": "<PAD>",
            "char_str2freq": {
                "0": 608,
                "1": 209,
                "2": 28,
                "3": 16,
                "4": 18,
                "5": 5,
                "8": 7,
                "<EOS>": 0,
                "<PAD>": 0,
                "<SOS>": 0,
                "<UNK>": 0,
            },
            "char_str2idx": {
                "0": 4,
                "1": 5,
                "2": 6,
                "3": 8,
                "4": 7,
                "5": 10,
                "8": 9,
                "<EOS>": 0,
                "<PAD>": 2,
                "<SOS>": 1,
                "<UNK>": 3,
            },
            "char_unk_symbol": "<UNK>",
            "char_vocab_size": 11,
            "preprocessing": {
                "char_most_common": 70,
                "char_sequence_length_limit": 1024,
                "char_tokenizer": "characters",
                "char_vocab_file": None,
                "computed_fill_value": "<UNK>",
                "fill_value": "<UNK>",
                "lowercase": True,
                "missing_value_strategy": "fill_with_const",
                "padding": "right",
                "padding_symbol": "<PAD>",
                "pretrained_model_name_or_path": None,
                "unknown_symbol": "<UNK>",
                "word_most_common": 20000,
                "word_sequence_length_limit": 256,
                "word_tokenizer": "space_punct",
                "word_vocab_file": None,
            },
            "word_idx2str": ["<EOS>", "<SOS>", "<PAD>", "<UNK>", "0", "1", "2", "4", "3", "8", "5"],
            "word_max_sequence_length": 3,
            "word_pad_idx": 2,
            "word_pad_symbol": "<PAD>",
            "word_str2freq": {
                "0": 608,
                "1": 209,
                "2": 28,
                "3": 16,
                "4": 18,
                "5": 5,
                "8": 7,
                "<EOS>": 0,
                "<PAD>": 0,
                "<SOS>": 0,
                "<UNK>": 0,
            },
            "word_str2idx": {
                "0": 4,
                "1": 5,
                "2": 6,
                "3": 8,
                "4": 7,
                "5": 10,
                "8": 9,
                "<EOS>": 0,
                "<PAD>": 2,
                "<SOS>": 1,
                "<UNK>": 3,
            },
            "word_unk_symbol": "<UNK>",
            "word_vocab_size": 11,
        }
    }

    column = pd.core.series.Series(["hello world", "hello world"])

    feature_data = text_feature.TextInputFeature.feature_data(
        column, metadata["SibSp"], metadata["SibSp"]["preprocessing"], LocalBackend()
    )

    assert list(feature_data[0]) == [1, 3, 3]
    assert list(feature_data[1]) == [1, 3, 3]


@pytest.mark.parametrize("vocab_size", [8])
@pytest.mark.parametrize(
    "targets",
    [
        ([78, 79, 504, 76, 397, 84, 0], [" first she 18 yearman our<s>"]),
        ([IGNORE_INDEX_TOKEN_ID, IGNORE_INDEX_TOKEN_ID, IGNORE_INDEX_TOKEN_ID, 76, 397, 84, 0], [" yearman our<s>"]),
    ],
)
@pytest.mark.parametrize("predictions", [[78, 79, 504, 76, 397, 84, 0]])
def test_get_decoded_targets_and_predictions(vocab_size, targets, predictions):
    tokenizer = AutoTokenizer.from_pretrained(TEST_MODEL_NAME)

    # Scenario 1: Prediction and target tensors have the same length, so nothing should change
    targets, decoded_texts_gt = targets
    targets = torch.tensor([targets])
    predictions = {
        PREDICTIONS: torch.tensor([predictions], dtype=torch.int64),
        PROBABILITIES: torch.randn(1, 7, vocab_size).to(torch.float32),
        LOGITS: torch.randn(1, 7, vocab_size).to(torch.float32),
    }
    (
        decoded_targets,
        decoded_predictions,
    ) = text_feature.get_decoded_targets_and_predictions(targets, predictions, tokenizer)

    assert isinstance(decoded_targets, list)
    assert isinstance(decoded_predictions, list)
    assert all(isinstance(x, str) for x in decoded_targets)
    assert all(isinstance(x, str) for x in decoded_predictions)
    assert decoded_targets == decoded_predictions == decoded_texts_gt


def _create_text_input_feature(pad_idx: int | None, encoder_type: str = "bert"):
    """Creates a feature with a small encoder from a config that was saved and loaded."""
    encoder = {
        "type": encoder_type,
        "use_pretrained": False,
        "reduce_output": "cls_pooled",
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 16,
        "max_position_embeddings": 32,
    }
    feature_cls = get_input_feature_cls(MODEL_ECD, TEXT)
    config = feature_cls.from_dict({"name": "text", "type": TEXT, "encoder": encoder})
    metadata = {
        "idx2str": [str(i) for i in range(20)],
        "max_sequence_length": 8,
        "pad_idx": pad_idx,
        "str2freq": {},
        "str2idf": None,
        PREPROCESSING: {},
    }
    text_feature.TextInputFeature.update_config_with_metadata(config, metadata)
    return text_feature.TextInputFeature(feature_cls.from_dict(config.to_dict())).eval()


@pytest.mark.parametrize("encoder_type, pad_idx", [("bert", 0), ("roberta", 1), ("bert", 2)])
def test_padding_does_not_change_the_encoding(encoder_type, pad_idx):
    """The mask has to use the padding id of the tokenizer, also after the config was saved and loaded."""
    feature = _create_text_input_feature(pad_idx, encoder_type)
    text = [5, 6, 7, 8]
    with torch.no_grad():
        padded = feature(torch.tensor([text + [pad_idx] * 4, [9] * 8]))
        alone = feature(torch.tensor([text]))
    assert padded[LENGTHS].tolist() == [4, 8]
    torch.testing.assert_close(padded[ENCODER_OUTPUT][0], alone[ENCODER_OUTPUT][0])


def test_mask_of_text_input_feature():
    masks = []

    def forward(inputs, mask):
        masks.append(mask.tolist())
        return {}

    inputs = torch.tensor([[1, 2, 3, 0], [0, 0, 0, 0]])
    # Models that were saved without a padding id keep the mask that they were trained with.
    for pad_idx in (0, None):
        feature = _create_text_input_feature(pad_idx)
        feature.encoder_obj.forward = forward
        feature(inputs)
    assert masks[0] == [[True, True, True, False], [True] * 4]  # an empty text is not masked
    assert masks[1] == [[True, False, True, True], [True] * 4]


@pytest.mark.parametrize("model_type", [MODEL_ECD, MODEL_LLM])
@pytest.mark.parametrize("pad_idx", [0, None])
def test_padding_of_text_targets_does_not_count(model_type, pad_idx):
    """ECD models pad targets with the padding id of the tokenizer, and models saved without it with the one of Ludwig.

    LLMs mask the tokens that are not targets with -100 instead, and only they predict the next token.
    """
    decoder = {"type": "text_extractor", "pretrained_model_name_or_path": TEST_MODEL_NAME}
    feature_cls = get_output_feature_cls(model_type, TEXT)
    config = feature_cls.from_dict(
        {"name": "text", "type": TEXT, "input_size": 8, **({"decoder": decoder} if model_type == MODEL_LLM else {})}
    )
    metadata = {
        "vocab_size": 20,
        "max_sequence_length": 8,
        "pad_idx": pad_idx,
        "idx2str": [str(i) for i in range(20)],
        "str2idx": {str(i): i for i in range(20)},
    }
    text_feature.TextOutputFeature.update_config_with_metadata(config, metadata)
    feature = text_feature.TextOutputFeature(feature_cls.from_dict(config.to_dict()), {})

    if model_type == MODEL_LLM:
        expected_padding_id = IGNORE_INDEX_TOKEN_ID
    else:
        expected_padding_id = SpecialSymbol.PADDING.value if pad_idx is None else pad_idx
    assert feature.train_loss_function.padding_id == expected_padding_id
    for name in ("token_accuracy", "sequence_accuracy", "perplexity"):
        assert feature.get_metric_function(name).padding_id == expected_padding_id
    assert ("next_token_perplexity" in feature.metric_names) == (model_type == MODEL_LLM)


def test_metadata_sets_only_the_parameters_that_the_decoder_takes():
    """The decoder of LLMs takes the sequence length but not the vocabulary size, so a saved config loads cleanly."""
    import warnings

    decoder = {"type": "text_extractor", "pretrained_model_name_or_path": TEST_MODEL_NAME}
    feature_cls = get_output_feature_cls(MODEL_LLM, TEXT)
    config = feature_cls.from_dict({"name": "text", "type": TEXT, "decoder": decoder})
    metadata = {"vocab_size": 20, "max_sequence_length": 8, "pad_idx": 0, "str2idx": {}, "idx2str": []}

    text_feature.TextOutputFeature.update_config_with_metadata(config, metadata)
    assert config.decoder.max_sequence_length == 8
    assert "vocab_size" not in config.decoder.to_dict()

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        feature_cls.from_dict(config.to_dict())

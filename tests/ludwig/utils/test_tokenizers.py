import pytest

from ludwig.utils.tokenizers import (
    EnglishLemmatizeFilterTokenizer,
    EnglishLemmatizeTokenizer,
    NgramTokenizer,
    StringSplitTokenizer,
    tokenizer_registry,
)


def test_ngram_tokenizer():
    inputs = "Hello, I'm a single sentence!"
    tokenizer = NgramTokenizer(ngram_size=2)
    tokens_expected = [
        "Hello,",
        "I'm",
        "a",
        "single",
        "sentence!",
        "Hello, I'm",
        "I'm a",
        "a single",
        "single sentence!",
    ]
    tokens = tokenizer(inputs)
    assert tokens == tokens_expected


def test_string_split_tokenizer():
    inputs = "Multiple,Elements,Are here!"
    tokenizer = StringSplitTokenizer(",")
    tokens = tokenizer(inputs)
    assert tokens == ["Multiple", "Elements", "Are here!"]


def test_english_lemmatize_filter_tokenizer():
    inputs = "Hello, I'm a single sentence!"
    tokenizer = EnglishLemmatizeFilterTokenizer()
    tokens = tokenizer(inputs)
    assert len(tokens) > 0


def test_english_lemmatize_tokenizer_returns_the_lemmas_of_the_words():
    """The lemmatizer needs the part of speech tags of the tagger, without them it only lowercases the words."""
    assert EnglishLemmatizeTokenizer()("The children were running") == ["the", "child", "be", "run"]


@pytest.mark.parametrize(
    "model_name,expected_cls",
    [
        # Standard BERT models must use BERTTokenizer (WordPiece)
        ("bert-base-uncased", "BERTTokenizer"),
        ("bert-large-cased", "BERTTokenizer"),
        # Models with "bert" in their name that use different tokenization
        # must NOT use BERTTokenizer
        ("roberta-base", "HFTokenizer"),
        ("albert-base-v2", "HFTokenizer"),
        ("distilbert-base-uncased", "HFTokenizer"),
        # ModernBERT uses BPE (no [UNK] token) — must NOT use BERTTokenizer
        ("answerdotai/ModernBERT-base", "HFTokenizer"),
        ("answerdotai/ModernBERT-large", "HFTokenizer"),
    ],
)
def test_get_hf_tokenizer_routing(model_name, expected_cls):
    """Regression: get_hf_tokenizer() must route ModernBERT and RoBERTa-family
    models to HFTokenizer, not BERTTokenizer.

    ModernBERT uses BPE (no [UNK] token), so loading it via BertTokenizer raises
    'WordPiece error: Missing [UNK] token from the vocabulary'.
    """
    from unittest.mock import MagicMock, patch

    from ludwig.utils.tokenizers import get_hf_tokenizer

    mock_tokenizer = MagicMock()
    with (
        patch("ludwig.utils.tokenizers.BERTTokenizer") as mock_bert,
        patch("ludwig.utils.tokenizers.HFTokenizer") as mock_hf,
    ):
        mock_bert.return_value = mock_tokenizer
        mock_hf.return_value = mock_tokenizer
        get_hf_tokenizer(model_name)

    if expected_cls == "BERTTokenizer":
        mock_bert.assert_called_once()
        mock_hf.assert_not_called()
    else:
        mock_hf.assert_called_once()
        mock_bert.assert_not_called()


@pytest.mark.parametrize("name, separator", [("comma", ","), ("underscore", "_")])
def test_separators_with_whitespace(name, separator):
    tokenizer = tokenizer_registry[name]()
    text = " a b ,  c,,\t d\n, ".replace(",", separator)
    assert tokenizer(text) == ["a b", "c", "", "d", ""]
    assert tokenizer("") == [""]
    # The time was quadratic in the number of spaces, which would be hours for this text.
    assert tokenizer("a" + " " * 5_000_000 + "b") == ["a" + " " * 5_000_000 + "b"]

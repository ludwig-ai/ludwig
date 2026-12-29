import json

import pytest
import torch
import transformers

from ludwig.constants import ENCODER_OUTPUT, MODEL_ECD, TEXT
from ludwig.encoders.pretrained_utils import get_architecture
from ludwig.encoders.registry import get_encoder_registry
from ludwig.schema.encoders.utils import get_encoder_cls

SEQUENCE_LENGTH = 12
VOCAB_SIZE = 60

# Names of the parameters for the size of a model, which differ between encoders.
SMALL_SIZES = {
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "intermediate_size": 32,
    "pooler_hidden_size": 32,
    "embedding_size": 16,
    "n_embd": 32,
    "n_layer": 1,
    "n_head": 2,
    "n_inner": 32,
    "d_model": 32,
    "n_layers": 1,
    "n_heads": 2,
    "num_layers": 1,
    "num_heads": 2,
    "d_ff": 32,
    "d_kv": 16,
    "d_inner": 32,
    "dim": 32,
    "hidden_dim": 32,
    "attention_window": 4,
    "max_position_embeddings": 64,
    "n_positions": 64,
}
ENCODERS_WITH_CLS_TOKEN = [
    "albert",
    "bert",
    "camembert",
    "deberta",
    "longformer",
    "modernbert",
    "roberta",
    "xlmroberta",
]
ENCODERS_WITHOUT_CLS_TOKEN = ["distilbert", "electra", "gpt", "gpt2", "t5", "xlnet"]


def _create_config(encoder_type: str, **parameters):
    config_class = get_encoder_cls(MODEL_ECD, TEXT, encoder_type)
    return config_class.from_dict(
        {
            "type": encoder_type,
            "use_pretrained": False,
            "vocab_size": VOCAB_SIZE,
            "max_sequence_length": SEQUENCE_LENGTH,
            **{name: size for name, size in SMALL_SIZES.items() if name in config_class.model_fields},
            **parameters,
        }
    )


def _create_encoder(config):
    parameters = {name: value for name, value in config.to_dict().items() if name not in ("type", "skip")}
    return get_encoder_registry()[TEXT][config.type](encoder_config=config, **parameters).eval()


@pytest.mark.parametrize("reduce_output", ["cls_pooled", "sum", "concat", "attention", "attention_pooling", None])
@pytest.mark.parametrize("encoder_type", ENCODERS_WITH_CLS_TOKEN + ENCODERS_WITHOUT_CLS_TOKEN)
def test_all_reductions_and_rebuild_from_checkpoint(encoder_type: str, reduce_output: str | None):
    if reduce_output == "cls_pooled" and encoder_type in ENCODERS_WITHOUT_CLS_TOKEN:
        with pytest.raises(ValueError, match="cls_pooled"):
            _create_config(encoder_type, reduce_output=reduce_output)
        return

    encoder = _create_encoder(_create_config(encoder_type, reduce_output=reduce_output))
    tokens = torch.randint(5, VOCAB_SIZE - 1, (2, SEQUENCE_LENGTH), dtype=torch.int32)
    output = encoder(tokens)[ENCODER_OUTPUT]
    assert output.shape[1:] == encoder.output_shape

    # Ludwig builds the encoder of a saved model from the config, without the pretrained weights.
    config = encoder.config
    config.saved_weights_in_checkpoint = True
    restored_encoder = _create_encoder(config)
    restored_encoder.load_state_dict(encoder.state_dict())
    torch.testing.assert_close(restored_encoder(tokens)[ENCODER_OUTPUT], output)


def test_deberta_uses_its_parameters():
    encoder = _create_encoder(_create_config("deberta", hidden_size=48, num_hidden_layers=2, position_buckets=32))
    transformer_config = encoder.transformer.module.config
    assert transformer_config.hidden_size == 48
    assert transformer_config.num_hidden_layers == 2
    assert transformer_config.position_buckets == 32


def test_architecture_does_not_change_when_it_is_saved():
    model = transformers.BertModel(
        transformers.BertConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, num_labels=3)
    )
    architecture = get_architecture("model", model)
    assert json.loads(json.dumps(architecture)) == architecture
    assert transformers.BertConfig.from_dict(architecture["config"]).num_labels == 3


@pytest.mark.parametrize(
    "reduce_output,can_cache", [("mean", True), ("attention", False), ("attention_pooling", False)]
)
def test_embeddings_of_trained_reductions_are_not_cached(reduce_output: str, can_cache: bool):
    assert _create_config("bert", trainable=False, reduce_output=reduce_output).can_cache_embeddings() is can_cache


def test_model_saved_without_architecture_keeps_the_vocabulary_of_the_pretrained_model(tmp_path):
    # Earlier versions saved the size of the tokenizer's vocabulary for DeBERTa, which can be smaller than the model's.
    pretrained_config = transformers.DebertaV2Config(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, vocab_size=VOCAB_SIZE + 4
    )
    pretrained_config.save_pretrained(tmp_path)
    config = _create_config("deberta", use_pretrained=True, pretrained_model_name_or_path=str(tmp_path))
    config.saved_weights_in_checkpoint = True
    transformer = _create_encoder(config).transformer.module
    assert transformer.embeddings.word_embeddings.weight.shape == (VOCAB_SIZE + 4, 32)


@pytest.mark.parametrize("reduce_output", ["last", "sum", "mean", "max", "attention", "attention_pooling"])
@pytest.mark.parametrize(
    "encoder_type", ["albert", "bert", "deberta", "distilbert", "electra", "gpt2", "roberta", "t5"]
)
def test_padding_does_not_change_the_reduction(encoder_type: str, reduce_output: str):
    torch.manual_seed(0)
    encoder = _create_encoder(_create_config(encoder_type, reduce_output=reduce_output))
    tokens = torch.randint(5, VOCAB_SIZE - 1, (1, 6), dtype=torch.int32)
    padded_tokens = torch.cat([tokens, torch.ones(1, SEQUENCE_LENGTH - 6, dtype=torch.int32)], dim=1)
    mask = torch.arange(SEQUENCE_LENGTH).unsqueeze(0) < 6

    with torch.no_grad():
        expected = encoder(tokens, mask=mask[:, :6])[ENCODER_OUTPUT]
        output = encoder(padded_tokens, mask=mask)[ENCODER_OUTPUT]
    torch.testing.assert_close(output, expected, atol=1e-4, rtol=1e-4)

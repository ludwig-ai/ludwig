import pytest
import torch

from ludwig.constants import ENCODER_OUTPUT, ENCODER_OUTPUT_STATE
from ludwig.encoders.sequence_encoders import (
    MambaEncoder,
    ParallelCNN,
    SequenceEmbedEncoder,
    SequencePassthroughEncoder,
    StackedCNN,
    StackedCNNRNN,
    StackedParallelCNN,
    StackedRNN,
    StackedTransformer,
)
from ludwig.utils.torch_utils import get_torch_device
from tests.integration_tests.parameter_update_utils import check_module_parameters_updated

DEVICE = get_torch_device()
RANDOM_SEED = 1919


@pytest.mark.parametrize("reduce_output", ["mean", "last", "concat", None])
def test_sequence_passthrough_encoder(reduce_output: str):
    batch_size = 10
    sequence_length = 32
    sequence_passthrough_encoder = SequencePassthroughEncoder(
        reduce_output=reduce_output, max_sequence_length=sequence_length, encoding_size=8
    ).to(DEVICE)
    inputs = torch.rand(batch_size, sequence_length, 8).to(DEVICE)
    outputs = sequence_passthrough_encoder(inputs)
    # SequencePassthroughEncoder does not implement output_shape, expect output to match input shape after reduce.
    assert outputs[ENCODER_OUTPUT].shape[1:] == sequence_passthrough_encoder.reduce_sequence.output_shape


@pytest.mark.parametrize(
    "encoder_type",
    [SequenceEmbedEncoder, StackedRNN, StackedTransformer],
)
@pytest.mark.parametrize("reduce_output", ["mean", "last", "concat", None])
@pytest.mark.parametrize("vocab_size", [2, 1024])  # Uses vocabularies smaller than (and larger than) embedding size.
def test_sequence_encoders(encoder_type: type, reduce_output: str, vocab_size: int):
    # make repeatable
    torch.manual_seed(RANDOM_SEED)

    batch_size = 10
    sequence_length = 32
    sequence_encoder = encoder_type(
        vocab=list(range(1, vocab_size + 1)), max_sequence_length=sequence_length, reduce_output=reduce_output
    ).to(DEVICE)
    inputs = torch.randint(2, (batch_size, sequence_length)).to(DEVICE)
    outputs = sequence_encoder(inputs)
    assert outputs[ENCODER_OUTPUT].shape[1:] == sequence_encoder.output_shape

    # check for parameter updating
    target = torch.randn(outputs[ENCODER_OUTPUT].shape)
    fpc, tpc, upc, not_updated = check_module_parameters_updated(sequence_encoder, (inputs,), target)

    assert upc == tpc, (
        f"Not all parameters updated.  Parameters not updated: {not_updated}.\nModule: {sequence_encoder}"
    )


@pytest.mark.parametrize(
    "encoder_type,number_of_layers,filter_sizes",
    [
        (ParallelCNN, {"num_conv_layers": 2}, [5, 5]),
        (StackedCNN, {"num_conv_layers": 2}, [5, 5]),
        (StackedCNNRNN, {"num_conv_layers": 2}, [5, 5]),
        (StackedParallelCNN, {"num_stacked_layers": 2}, [2, 3, 4, 5, 2, 3, 4, 5]),
    ],
)
def test_number_of_layers_of_cnn_encoders(encoder_type: type, number_of_layers: dict, filter_sizes: list[int]):
    encoder = encoder_type(
        vocab=list("abcd"), max_sequence_length=32, num_filters=8, filter_size=5, **number_of_layers
    ).to(DEVICE)
    conv_layers = [module for module in encoder.modules() if isinstance(module, torch.nn.Conv1d)]
    assert [layer.kernel_size for layer in conv_layers] == [(size,) for size in filter_sizes]
    outputs = encoder(torch.randint(4, (3, 32)).to(DEVICE))
    assert outputs[ENCODER_OUTPUT].shape[1:] == encoder.output_shape


@pytest.mark.parametrize("reduce_output", ["last", "sum", "mean", "max", "attention", "attention_pooling"])
def test_padding_does_not_change_the_output_of_mamba(reduce_output: str):
    torch.manual_seed(RANDOM_SEED)
    encoder = MambaEncoder(
        vocab=list("abcdef"), max_sequence_length=7, d_model=16, n_layers=3, reduce_output=reduce_output
    ).eval()
    tokens = torch.tensor([[1, 3, 4, 5]])
    padded_tokens = torch.tensor([[1, 3, 4, 5, 2, 2, 2], [2, 2, 2, 1, 3, 4, 5]])

    expected = encoder(tokens)[ENCODER_OUTPUT]
    padded = encoder(padded_tokens, mask=padded_tokens != 2)[ENCODER_OUTPUT]
    only_padding = encoder(torch.full((1, 7), 2), mask=torch.zeros(1, 7, dtype=torch.bool))[ENCODER_OUTPUT]

    torch.testing.assert_close(padded, expected.expand_as(padded), atol=1e-5, rtol=1e-5)
    assert only_padding.isfinite().all()


def test_padding_of_mamba_receives_no_gradient():
    torch.manual_seed(RANDOM_SEED)
    # Without a reduction there are no fully connected layers, whose ReLU can make all gradients zero.
    encoder = MambaEncoder(
        vocab=list("abcdef"), max_sequence_length=6, d_model=16, n_layers=3, dropout=0.0, reduce_output=None
    )
    tokens = torch.tensor([[2, 2, 1, 3, 4, 5], [1, 3, 4, 5, 2, 2]])
    mask = tokens != 2
    # The final layer normalization makes the sum of each element constant, so weight them.
    output = encoder(tokens, mask=mask)[ENCODER_OUTPUT][mask]
    (output * torch.randn(output.shape)).sum().backward()
    gradient = encoder.embed_sequence.embeddings.weight.grad
    assert torch.count_nonzero(gradient[2]) == 0
    assert torch.count_nonzero(gradient[3]) > 0


@pytest.mark.parametrize("reduce_output", ["last", "sum", "mean", "max", "attention", "attention_pooling"])
@pytest.mark.parametrize(
    "encoder_type,parameters",
    [
        (SequenceEmbedEncoder, {}),
        (ParallelCNN, {"num_filters": 8}),
        (StackedRNN, {"cell_type": "rnn"}),
        (StackedRNN, {"cell_type": "gru", "num_layers": 2}),
        (StackedRNN, {"cell_type": "lstm", "num_layers": 2, "bidirectional": True}),
    ],
)
def test_padding_does_not_change_the_output(encoder_type: type, parameters: dict, reduce_output: str):
    torch.manual_seed(RANDOM_SEED)
    encoder = encoder_type(
        vocab=list("abcdef"), max_sequence_length=9, reduce_output=reduce_output, **parameters
    ).eval()
    tokens = torch.tensor([[1, 3, 4, 5, 3, 1]])
    padded_tokens = torch.tensor([[1, 3, 4, 5, 3, 1, 2, 2, 2], [2, 2, 2, 1, 3, 4, 5, 3, 1]])

    expected = encoder(tokens)
    padded = encoder(padded_tokens, mask=padded_tokens != 2)
    only_padding = encoder(torch.full((1, 9), 2), mask=torch.zeros(1, 9, dtype=torch.bool))

    torch.testing.assert_close(padded[ENCODER_OUTPUT], expected[ENCODER_OUTPUT].expand(2, -1), atol=1e-5, rtol=1e-5)
    assert only_padding[ENCODER_OUTPUT].isfinite().all()
    if ENCODER_OUTPUT_STATE in expected:
        states = zip(_as_tuple(padded[ENCODER_OUTPUT_STATE]), _as_tuple(expected[ENCODER_OUTPUT_STATE]))
        for padded_state, expected_state in states:
            torch.testing.assert_close(padded_state, expected_state.expand(2, -1), atol=1e-5, rtol=1e-5)


def _as_tuple(state: torch.Tensor | tuple) -> tuple:
    return state if isinstance(state, tuple) else (state,)


@pytest.mark.parametrize("position_encoding", ["learned", "rope"])
@pytest.mark.parametrize("reduce_output", ["last", "sum", "mean", "max", "attention"])
def test_transformer_ignores_padding(reduce_output: str, position_encoding: str):
    """The positions are absolute, so it is the content of the padding that must not matter."""
    torch.manual_seed(RANDOM_SEED)
    encoder = StackedTransformer(
        vocab=list("abcdef"),
        max_sequence_length=6,
        hidden_size=16,
        num_heads=2,
        num_layers=2,
        reduce_output=reduce_output,
        use_rope=position_encoding == "rope",
    ).eval()
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1]], dtype=torch.bool)
    tokens = torch.tensor([[1, 3, 4, 5, 2, 2], [2, 2, 1, 3, 4, 5]])
    output = encoder(tokens, mask=mask)[ENCODER_OUTPUT]
    other_padding = encoder(tokens.masked_fill(~mask, 0), mask=mask)[ENCODER_OUTPUT]
    other_tokens = encoder(tokens.masked_fill(tokens == 4, 0), mask=mask)[ENCODER_OUTPUT]

    torch.testing.assert_close(output, other_padding)
    assert not torch.allclose(output, other_tokens, atol=1e-3)


@pytest.mark.parametrize("reduce_output", ["last", "sum", "mean", "max", "attention", None])
@pytest.mark.parametrize(
    "encoder_type,parameters",
    [
        (ParallelCNN, {"pool_size": 2}),
        (StackedCNN, {"num_conv_layers": 2, "filter_size": 3, "pool_size": 2}),
        (StackedCNN, {"num_conv_layers": 2, "filter_size": 3, "pool_size": 2, "pool_function": "average"}),
        (StackedCNN, {"num_conv_layers": 2, "filter_size": 3, "padding": "valid", "strides": 2, "pool_size": None}),
        (StackedParallelCNN, {"num_stacked_layers": 2}),
        (StackedParallelCNN, {"num_stacked_layers": 2, "pool_size": 2}),
        (StackedCNNRNN, {"num_conv_layers": 2, "filter_size": 3, "pool_size": 2}),
        (StackedCNN, {"num_conv_layers": 2, "filter_size": 3, "pool_size": 2, "norm": "layer"}),
        (StackedCNN, {"num_conv_layers": 2, "filter_size": 3, "pool_size": 2, "norm": "batch"}),
    ],
)
def test_cnn_encoders_ignore_padding(encoder_type: type, parameters: dict, reduce_output: str | None):
    """These encoders make the sequence shorter, so it is the content of the padding that must not matter."""
    torch.manual_seed(RANDOM_SEED)
    encoder = encoder_type(
        vocab=list("abcdef"), max_sequence_length=24, num_filters=8, reduce_output=reduce_output, **parameters
    ).eval()
    is_right_padded = torch.arange(24) < 9
    mask = torch.stack([is_right_padded, is_right_padded.flip(0)])
    tokens = torch.randint(3, 6, (2, 24)).masked_fill(~mask, 2)

    output = encoder(tokens, mask=mask)[ENCODER_OUTPUT]
    other_padding = encoder(tokens.masked_fill(~mask, 0), mask=mask)[ENCODER_OUTPUT]
    other_tokens = encoder(torch.where(mask, (tokens + 1) % 6, tokens), mask=mask)[ENCODER_OUTPUT]

    assert output.shape[1:] == encoder.output_shape
    torch.testing.assert_close(output, other_padding)
    assert not torch.allclose(output, other_tokens, atol=1e-4)


@pytest.mark.parametrize("reduce_output", ["last", "sum", "mean", "max"])
@pytest.mark.parametrize("norm", [None, "layer", "batch"])
@pytest.mark.parametrize("encoder_type", [ParallelCNN, StackedCNN, StackedParallelCNN, StackedCNNRNN])
def test_side_of_padding_does_not_change_the_output_of_cnn_encoders(
    encoder_type: type, reduce_output: str, norm: str | None
):
    torch.manual_seed(RANDOM_SEED)
    num_layers = {"num_stacked_layers": 2} if encoder_type is StackedParallelCNN else {"num_conv_layers": 2}
    encoder = encoder_type(
        vocab=list("abcdef"),
        max_sequence_length=32,
        num_filters=8,
        filter_size=3,
        pool_size=2,
        norm=norm,
        reduce_output=reduce_output,
        **num_layers,
    )
    # In training mode, the batch normalization uses the statistics of the batch.
    encoder.train(norm == "batch")
    tokens = torch.tensor([[1, 3, 4, 5, 3, 1, 4]])
    padding = torch.full((1, 25), 2)
    outputs = []
    for padded_tokens in (
        torch.cat([tokens, padding], dim=1),
        torch.cat([padding, tokens], dim=1),
        torch.cat([padding[:, :3], tokens, padding[:, 3:]], dim=1),
    ):
        outputs.append(encoder(padded_tokens, mask=padded_tokens != 2)[ENCODER_OUTPUT])
    torch.testing.assert_close(outputs[1], outputs[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(outputs[2], outputs[0], atol=1e-5, rtol=1e-5)

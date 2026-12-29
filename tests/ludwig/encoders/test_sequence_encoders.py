import pytest
import torch

from ludwig.constants import ENCODER_OUTPUT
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

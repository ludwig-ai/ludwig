import pytest
import torch

from ludwig.modules.embedding_modules import Embed, EmbedSequence, EmbedSet, EmbedWeighted, TokenAndPositionEmbedding
from ludwig.utils.torch_utils import get_torch_device

DEVICE = get_torch_device()


@pytest.mark.parametrize("vocab", [["a", "b", "c"]])
@pytest.mark.parametrize("embedding_size", [2])
@pytest.mark.parametrize("representation", ["dense", "sparse"])
def test_embed(
    vocab: list[str],
    embedding_size: int,
    representation: str,
):
    embed = Embed(
        vocab=vocab,
        embedding_size=embedding_size,
        representation=representation,
    ).to(DEVICE)
    inputs = torch.randint(0, 2, size=(2, 1)).bool().to(DEVICE)
    outputs = embed(inputs)
    assert outputs.shape[1:] == embed.output_shape


@pytest.mark.parametrize("vocab", [["a", "b", "c", "d"]])
@pytest.mark.parametrize("embedding_size", [3])
@pytest.mark.parametrize("representation", ["dense", "sparse"])
def test_embed_set(
    vocab: list[str],
    embedding_size: int,
    representation: str,
):
    embed = EmbedSet(
        vocab=vocab,
        embedding_size=embedding_size,
        representation=representation,
    ).to(DEVICE)
    inputs = torch.randint(0, 2, size=(2, len(vocab))).bool().to(DEVICE)
    outputs = embed(inputs)
    assert outputs.shape[1:] == embed.output_shape


@pytest.mark.parametrize("vocab", [["a", "b", "c", "d", "e", "f", "g", "h"]])
@pytest.mark.parametrize("embedding_size", [5, 10])
@pytest.mark.parametrize("representation", ["dense", "sparse"])
def test_embed_weighted(
    vocab: list[str],
    embedding_size: int,
    representation: str,
):
    embed_weighted = EmbedWeighted(vocab=vocab, embedding_size=embedding_size, representation=representation).to(DEVICE)
    inputs = torch.randint(0, 2, size=(2, len(vocab))).bool().to(DEVICE)
    outputs = embed_weighted(inputs)
    assert outputs.shape[1:] == embed_weighted.output_shape


@pytest.mark.parametrize("vocab", [["a", "b", "c"]])
@pytest.mark.parametrize("embedding_size", [2])
@pytest.mark.parametrize("representation", ["dense", "sparse"])
def test_embed_sequence(
    vocab: list[str],
    embedding_size: int,
    representation: str,
):
    embed = EmbedSequence(
        vocab=vocab,
        embedding_size=embedding_size,
        max_sequence_length=10,
        representation=representation,
    ).to(DEVICE)
    inputs = torch.randint(0, 2, size=(2, 10)).to(DEVICE)
    outputs = embed(inputs)
    assert outputs.shape[1:] == embed.output_shape


@pytest.mark.parametrize("vocab", [["a", "b", "c"]])
@pytest.mark.parametrize("embedding_size", [10])
@pytest.mark.parametrize("representation", ["dense", "sparse"])
def test_token_and_position_embedding(
    vocab: list[str],
    embedding_size: int,
    representation: str,
):
    embed = TokenAndPositionEmbedding(
        vocab=vocab,
        embedding_size=embedding_size,
        max_sequence_length=10,
        representation=representation,
    ).to(DEVICE)
    inputs = torch.randint(0, 2, size=(2, 10)).to(DEVICE)
    outputs = embed(inputs)
    assert outputs.shape[1:] == embed.output_shape


@pytest.mark.parametrize("dtype", [torch.bool, torch.int64, torch.float32])
def test_embed_set_sparse_is_binary_multi_hot(dtype: torch.dtype):
    vocab = ["a", "b", "c", "d"]
    embed = EmbedSet(vocab=vocab, embedding_size=len(vocab), representation="sparse").to(DEVICE)
    inputs = torch.tensor(
        [
            [1, 0, 0, 1],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=dtype,
        device=DEVICE,
    )
    outputs = embed(inputs)
    torch.testing.assert_close(outputs, inputs.float())


def test_embed_set_dense_weights_and_gradients_are_unscaled():
    vocab = ["a", "b", "c", "d"]
    embed = EmbedSet(vocab=vocab, embedding_size=3, representation="dense").to(DEVICE)
    weights = torch.arange(12, dtype=torch.float32, device=DEVICE).reshape(4, 3)
    with torch.no_grad():
        embed.embeddings.weight.copy_(weights)
    inputs = torch.tensor([[True, False, False, True]], device=DEVICE)

    outputs = embed(inputs)
    torch.testing.assert_close(outputs, (weights[0] + weights[3]).unsqueeze(0))

    outputs.sum().backward()
    expected_grad = torch.tensor([[1.0], [0.0], [0.0], [1.0]], device=DEVICE).expand_as(weights)
    torch.testing.assert_close(embed.embeddings.weight.grad, expected_grad)


def test_embed_set_of_mean_input_is_mean_embedding():
    """The baseline of explanations is the mean of the samples, which has fractions."""
    embed = EmbedSet(vocab=["a", "b", "c", "d"], embedding_size=3).to(DEVICE)
    inputs = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]], device=DEVICE)
    torch.testing.assert_close(embed(inputs.mean(dim=0, keepdim=True)), embed(inputs).mean(dim=0, keepdim=True))


@pytest.mark.parametrize("dtype", [torch.bool, torch.int64, torch.float32])
def test_embed_set_avg_is_mean_over_present_tokens(dtype: torch.dtype):
    embed = EmbedSet(vocab=["a", "b", "c", "d"], embedding_size=3, aggregation_function="avg").to(DEVICE)
    inputs = torch.tensor([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=dtype, device=DEVICE)
    weights = embed.embeddings.weight
    expected = torch.stack([(weights[0] + weights[3]) / 2, weights[1], torch.zeros_like(weights[0])])
    torch.testing.assert_close(embed(inputs), expected)

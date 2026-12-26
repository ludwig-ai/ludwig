import pytest
import torch

from ludwig.modules.normalization_modules import (
    BatchNorm1dForAnyBatch,
    BatchNorm2dForAnyBatch,
    create_norm_layer,
    GhostBatchNormalization,
)

BATCH_SIZE = 16
OUTPUT_SIZE = 8


@pytest.mark.parametrize("virtual_batch_size", [None, BATCH_SIZE // 2, BATCH_SIZE - 14, BATCH_SIZE - 10])
@pytest.mark.parametrize("mode", [True, False])  # training (True) or eval(False)
def test_ghostbatchnormalization(mode: bool, virtual_batch_size: int | None) -> None:
    # setup up GhostBatchNormalization layer
    ghost_batch_norm = GhostBatchNormalization(OUTPUT_SIZE, virtual_batch_size=virtual_batch_size)

    # set training or eval mode
    ghost_batch_norm.train(mode=mode)

    # setup inputs to test
    inputs = torch.randn([BATCH_SIZE, OUTPUT_SIZE], dtype=torch.float32)

    # run tensor through
    norm_tensor = ghost_batch_norm(inputs)

    # check for correctness of output
    assert isinstance(norm_tensor, torch.Tensor)
    assert norm_tensor.shape == (BATCH_SIZE, OUTPUT_SIZE)

    # check for required properties
    assert ghost_batch_norm.input_shape == inputs.shape[1:]
    assert ghost_batch_norm.output_shape == inputs.shape[1:]
    assert ghost_batch_norm.input_dtype == torch.float32

    assert isinstance(ghost_batch_norm.moving_mean, torch.Tensor)
    assert ghost_batch_norm.moving_mean.shape == (OUTPUT_SIZE,)

    assert isinstance(ghost_batch_norm.moving_variance, torch.Tensor)
    assert ghost_batch_norm.moving_variance.shape == (OUTPUT_SIZE,)


def test_ghostbatchnormalization_chunk_size_2() -> None:
    """Test GhostBatchNormalization with virtual_batch_size=2 and batch_size=7 This creates chunks of size 2, 2, 2,
    1, and the last one is normalized with the running statistics."""
    # setup up GhostBatchNormalization layer
    ghost_batch_norm = GhostBatchNormalization(6, virtual_batch_size=2)

    # setup inputs to test
    inputs = torch.randn([7, 6], dtype=torch.float32)

    # Set to training mode
    ghost_batch_norm.train(mode=True)

    # run tensor through
    ghost_batch_norm(inputs)


@pytest.mark.parametrize("input_rank", [1, 4])
def test_create_norm_layer_batch_rejects_unsupported_input_rank(input_rank: int) -> None:
    with pytest.raises(ValueError, match="`input_rank` parameter expected to be either 2 or 3"):
        create_norm_layer("batch", input_rank, OUTPUT_SIZE)


def _trained_batch_norm(batch_norm: torch.nn.Module) -> torch.nn.Module:
    """Gives the batch norm running statistics and a weight and a bias that are not the defaults."""
    batch_norm.train()
    for _ in range(3):
        batch_norm(torch.randn(8, *batch_norm.example_shape) * 3 + 2)
    with torch.no_grad():
        batch_norm.weight.uniform_(0.5, 2.0)
        batch_norm.bias.uniform_(-1.0, 1.0)
    return batch_norm


@pytest.mark.parametrize(
    "batch_norm_class,example_shape",
    [(BatchNorm1dForAnyBatch, (4,)), (BatchNorm2dForAnyBatch, (4, 1, 1))],
    ids=["1d", "2d"],
)
def test_batch_norm_of_one_example(batch_norm_class, example_shape):
    torch.manual_seed(0)
    batch_norm = batch_norm_class(4)
    batch_norm.example_shape = example_shape
    batch_norm = _trained_batch_norm(batch_norm)
    inputs = torch.randn(5, *example_shape)

    # In eval mode a single example is normalized as it is in a larger batch.
    batch_norm.eval()
    assert torch.allclose(batch_norm(inputs[:1]), batch_norm(inputs)[:1])

    # In training it is normalized with the running statistics, which do not change, and the weight and the bias get
    # gradients, as distributed data parallel training needs.
    expected_output = batch_norm(inputs[:1])
    running_mean = batch_norm.running_mean.clone()
    batch_norm.train()
    output = batch_norm(inputs[:1])
    output.sum().backward()

    assert torch.allclose(output, expected_output)
    assert torch.equal(batch_norm.running_mean, running_mean)
    assert batch_norm.weight.grad is not None and batch_norm.bias.grad is not None


def test_batch_norm_2d_of_one_image_uses_its_statistics():
    # One image of more than one pixel has a variance, so batch normalization works as usual.
    torch.manual_seed(0)
    batch_norm = BatchNorm2dForAnyBatch(3).train()
    inputs = torch.randn(1, 3, 4, 4)

    assert torch.allclose(batch_norm(inputs), torch.nn.functional.batch_norm(inputs, None, None, training=True))


def test_ghost_batch_normalization_chunk_of_one_example():
    torch.manual_seed(0)
    ghost_batch_norm = GhostBatchNormalization(6, virtual_batch_size=2).train()
    inputs = torch.randn([7, 6])

    output = ghost_batch_norm(inputs)
    output.sum().backward()

    # The last chunk has one example, and it is normalized with the running statistics.
    ghost_batch_norm.eval()
    assert torch.allclose(output[-1:], ghost_batch_norm(inputs[-1:]))
    assert ghost_batch_norm.bn.weight.grad is not None

import pytest
import torch

from ludwig.modules import reduction_modules
from ludwig.utils.torch_utils import get_torch_device

DEVICE = get_torch_device()


@pytest.mark.parametrize("reduce_mode", ["last", "sum", "mean", "avg", "max", "concat", "attention", None])
@pytest.mark.parametrize("test_input_shape", [(16, 1, 4), (4, 10, 16)])
def test_sequence_reducer(reduce_mode: str, test_input_shape: tuple[int, ...]):
    batch_size, max_sequence_length, encoding_size = test_input_shape
    sequence_reducer = reduction_modules.SequenceReducer(
        reduce_mode=reduce_mode, max_sequence_length=max_sequence_length, encoding_size=encoding_size
    ).to(DEVICE)
    inputs = torch.zeros(test_input_shape)
    # Generates random sequence of random length for each instance in batch.
    for batch_index in range(batch_size):
        sequence_length = torch.randint(max_sequence_length, (1,))
        inputs[batch_index, :sequence_length] = torch.rand((sequence_length, encoding_size))
    outputs = sequence_reducer(inputs.to(DEVICE))
    assert outputs.shape[1:] == sequence_reducer.output_shape


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int32])
@pytest.mark.parametrize("reduce_mode", ["last", "sum", "mean", "avg", "max", "attention", "attention_pooling"])
def test_padding_does_not_change_the_reduction(reduce_mode: str, mask_dtype: torch.dtype):
    torch.manual_seed(0)
    reducer = reduction_modules.SequenceReducer(reduce_mode=reduce_mode, max_sequence_length=5, encoding_size=4)
    sequence = torch.randn(3, 4) - 1  # mostly negative, so that a maximum over zeros would be wrong
    padding = torch.full((2, 4), 100.0)
    inputs = torch.stack([torch.cat([sequence, padding]), torch.cat([padding, sequence])])
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]], dtype=mask_dtype)

    expected = reducer(sequence.unsqueeze(0)).expand(2, -1)
    torch.testing.assert_close(reducer(inputs, mask=mask), expected)


@pytest.mark.parametrize("reduce_mode", ["last", "sum", "mean", "max", "attention", "attention_pooling"])
def test_reduction_of_only_padding_is_that_without_a_mask(reduce_mode: str):
    reducer = reduction_modules.SequenceReducer(reduce_mode=reduce_mode, max_sequence_length=5, encoding_size=4)
    inputs = torch.randn(2, 5, 4)
    torch.testing.assert_close(reducer(inputs, mask=torch.zeros(2, 5, dtype=torch.bool)), reducer(inputs))


@pytest.mark.parametrize("reduce_mode,expected", [("last", 2.0), ("sum", 3.0), ("mean", 1.5), ("max", 2.0)])
def test_masked_reduction_of_scalars(reduce_mode: str, expected: float):
    reducer = reduction_modules.SequenceReducer(reduce_mode=reduce_mode)
    output = reducer(torch.tensor([[9.0, 1.0, 2.0, 9.0]]), mask=torch.tensor([[False, True, True, False]]))
    assert output.tolist() == [expected]

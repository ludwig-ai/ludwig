import pytest
import torch

from ludwig.utils.batch_size_tuner import BatchSizeEvaluator


class FixedThroughputEvaluator(BatchSizeEvaluator):
    """Returns the given throughputs instead of measuring them, and raises the ones that are errors."""

    def __init__(self, throughputs: dict[int, float | Exception]):
        self.throughputs = throughputs

    def evaluate(self, batch_size: int, total_steps: int = 5, global_max_sequence_length: int | None = None) -> float:
        throughput = self.throughputs[batch_size]
        if isinstance(throughput, Exception):
            raise throughput
        return throughput


@pytest.mark.parametrize(
    "throughputs, expected_batch_size",
    [
        ({1: 1.0, 2: 2.0, 4: 3.0, 8: 2.5}, 4),
        ({1: 2.0, 2: 1.0}, 1),
        ({1: 1.0, 2: 1.0, 4: 0.5}, 2),
        ({1: 1.0, 2: 2.0, 4: torch.cuda.OutOfMemoryError("CUDA out of memory")}, 2),
        ({1: torch.cuda.OutOfMemoryError("CUDA out of memory")}, 1),
        # The next batch size, 32, is more than 20% of the dataset.
        ({1: 1.0, 2: 2.0, 4: 3.0, 8: 4.0, 16: 5.0}, 16),
    ],
)
def test_select_best_batch_size(throughputs: dict[int, float | Exception], expected_batch_size: int):
    assert FixedThroughputEvaluator(throughputs).select_best_batch_size(dataset_len=100) == expected_batch_size


def test_select_best_batch_size_raises_other_errors():
    with pytest.raises(RuntimeError, match="shapes"):
        FixedThroughputEvaluator({1: RuntimeError("shapes")}).select_best_batch_size(dataset_len=100)

from collections import Counter
from unittest import mock

import pytest

from ludwig.data.sampler import DistributedSampler


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("num_replicas", [1, 2, 3, 8])
@pytest.mark.parametrize("dataset_size", [1, 3, 4, 10])
def test_distributed_sampler(dataset_size: int, num_replicas: int, shuffle: bool):
    """All replicas get the same number of examples, also if there are fewer examples than replicas."""
    samplers = [
        DistributedSampler(
            dataset_size,
            shuffle=shuffle,
            distributed=mock.Mock(size=lambda: num_replicas, rank=lambda rank=rank: rank),
        )
        for rank in range(num_replicas)
    ]

    indices_of_replicas = [list(sampler) for sampler in samplers]

    num_samples = -(-dataset_size // num_replicas)
    assert [len(indices) for indices in indices_of_replicas] == [num_samples] * num_replicas
    counts = Counter(index for indices in indices_of_replicas for index in indices)
    assert set(counts) == set(range(dataset_size))
    assert max(counts.values()) - min(counts.values()) <= 1

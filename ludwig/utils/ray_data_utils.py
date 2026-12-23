"""Helpers for datasets of Ray Data."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ray.data import Dataset


def keep_order(dataset: "Dataset") -> "Dataset":
    """Makes Ray return the rows of a dataset in the order of its input.

    By default, Ray returns the batches in the order in which they are finished. Predictions, labels and rows of the input
    belong together by their position, so their order matters. This is not set for the whole process, because it can make
    other datasets slower. Datasets that are derived from this one, or that it is derived from, can be affected.

    Args:
        dataset: Dataset that was not executed yet.

    Returns:
        The same dataset.

    Example:
        >>> keep_order(ray.data.range(100).map_batches(predict)).to_pandas()
    """
    dataset.context.execution_options.preserve_order = True
    return dataset

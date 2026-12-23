"""Helpers for datasets of Ray Data."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ray.data import Dataset


def keep_order(dataset: "Dataset") -> "Dataset":
    """Makes Ray return the rows of a dataset in the order of its input.

    By default, Ray returns the batches in the order in which they are finished. Predictions, labels and rows of the input
    belong together by their position, so their order matters. Only this dataset is changed, because keeping the order can
    make others, such as those for training, slower.

    Args:
        dataset: Dataset that was not executed yet.

    Returns:
        The same dataset.

    Example:
        >>> keep_order(ray.data.range(100).map_batches(predict)).to_pandas()
    """
    dataset.context.execution_options.preserve_order = True
    return dataset

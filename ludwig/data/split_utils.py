"""Dataset splitting utilities.

Provides functions for splitting datasets into train/validation/test sets
using various strategies: random, stratified, fixed column, datetime, hash.

Extracted from preprocessing.py for modularity. The main split logic remains
in ludwig/data/split.py; this module provides additional utilities.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def _check_probabilities(probabilities: tuple[float, float, float]) -> None:
    """Raise a ValueError if the split ratios do not sum to 1."""
    if abs(sum(probabilities) - 1.0) >= 1e-6:
        raise ValueError(
            f"Split probabilities must sum to 1, got {sum(probabilities)}.\n"
            f"Fix: ensure your train/validation/test split fractions sum to 1.0 (e.g., [0.7, 0.1, 0.2])."
        )


def get_split_indices(
    n_samples: int,
    probabilities: tuple[float, float, float] = (0.7, 0.1, 0.2),
    random_seed: int = 42,
) -> np.ndarray:
    """Generate split indices (0=train, 1=validation, 2=test) for a dataset.

    Args:
        n_samples: Number of samples in the dataset.
        probabilities: (train, val, test) split ratios. Must sum to 1.
        random_seed: Random seed for reproducibility.

    Returns:
        Array of split indices (0, 1, or 2) for each sample.
    """
    _check_probabilities(probabilities)

    rng = np.random.RandomState(random_seed)
    indices = rng.permutation(n_samples)
    splits = np.zeros(n_samples, dtype=int)

    train_end = int(n_samples * probabilities[0])
    val_end = train_end + int(n_samples * probabilities[1])

    splits[indices[train_end:val_end]] = 1
    splits[indices[val_end:]] = 2

    return splits


def stratified_split_indices(
    labels: np.ndarray,
    probabilities: tuple[float, float, float] = (0.7, 0.1, 0.2),
    random_seed: int = 42,
) -> np.ndarray:
    """Generate stratified split indices that maintain label distribution.

    A label can have any number of samples. The rounding errors of the labels cancel each other out, so the splits have
    the right size even if every label has only a few samples. A label with a single sample is always in the training
    split, because a model could not learn it otherwise.

    Args:
        labels: Array of class labels for each sample.
        probabilities: (train, val, test) split ratios. Must sum to 1.
        random_seed: Random seed for reproducibility.

    Returns:
        Array of split indices (0, 1, or 2) for each sample.

    Example:
        >>> np.bincount(stratified_split_indices(np.array(["cat"] * 5 + ["dog"] * 5))).tolist()
        [7, 1, 2]
    """
    _check_probabilities(probabilities)

    # Shuffle the samples of the labels that occur more than once, and sort them by label.
    _, label_ids, label_sizes = np.unique(labels, return_inverse=True, return_counts=True)
    indices = np.random.RandomState(random_seed).permutation(np.flatnonzero(label_sizes[label_ids] > 1))
    indices = indices[np.argsort(label_ids[indices], kind="stable")]

    def take_evenly(indices: np.ndarray, n: int) -> np.ndarray:
        """Take n samples at equal distances, which is the same share of every label if they are sorted by label."""
        return indices[((np.arange(n) + 0.5) * len(indices) / n).astype(int)]

    n_test = round(len(indices) * probabilities[2])
    n_held_out = round(len(indices) * (probabilities[1] + probabilities[2]))
    held_out = take_evenly(indices, n_held_out)

    splits = np.zeros(len(labels), dtype=int)
    splits[held_out] = 1
    splits[take_evenly(held_out, n_test)] = 2
    return splits

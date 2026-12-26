"""Tests for split utilities."""

import numpy as np
import pytest

from ludwig.data.split_utils import get_split_indices, stratified_split_indices


class TestGetSplitIndices:
    def test_default_proportions(self):
        splits = get_split_indices(1000)
        train = (splits == 0).sum()
        val = (splits == 1).sum()
        test = (splits == 2).sum()
        assert abs(train - 700) < 10
        assert abs(val - 100) < 10
        assert abs(test - 200) < 10

    def test_custom_proportions(self):
        splits = get_split_indices(1000, probabilities=(0.8, 0.1, 0.1))
        train = (splits == 0).sum()
        assert abs(train - 800) < 10

    def test_reproducible(self):
        s1 = get_split_indices(100, random_seed=42)
        s2 = get_split_indices(100, random_seed=42)
        assert np.array_equal(s1, s2)

    def test_different_seeds(self):
        s1 = get_split_indices(100, random_seed=42)
        s2 = get_split_indices(100, random_seed=99)
        assert not np.array_equal(s1, s2)


class TestStratifiedSplitIndices:
    def test_maintains_distribution(self):
        labels = np.array([0] * 500 + [1] * 500)
        splits = stratified_split_indices(labels)

        train_0 = ((splits == 0) & (labels == 0)).sum()
        train_1 = ((splits == 0) & (labels == 1)).sum()
        # Both classes should have ~70% in training
        assert abs(train_0 - 350) < 20
        assert abs(train_1 - 350) < 20

    def test_imbalanced(self):
        labels = np.array([0] * 900 + [1] * 100)
        splits = stratified_split_indices(labels)

        # Minority class should still be split proportionally
        test_1 = ((splits == 2) & (labels == 1)).sum()
        assert test_1 >= 10  # At least some minority in test

    @pytest.mark.parametrize("n_samples", [2, 3, 5, 8])
    def test_few_samples_per_label(self, n_samples):
        labels = np.repeat(np.arange(20), n_samples)
        splits = stratified_split_indices(labels, probabilities=(0.7, 0.1, 0.2))

        assert np.bincount(splits) == pytest.approx(len(labels) * np.array([0.7, 0.1, 0.2]), abs=1)
        # Every label has 70% of its samples in training, rounded up or down
        assert np.bincount(labels[splits == 0], minlength=20) == pytest.approx(np.full(20, 0.7 * n_samples), abs=0.99)

    @pytest.mark.parametrize("random_seed", range(5))
    def test_label_with_one_sample_is_in_training(self, random_seed):
        labels = np.array(["a"] * 8 + ["b"] * 8 + ["c"])
        splits = stratified_split_indices(labels, random_seed=random_seed)

        assert splits[-1] == 0
        assert np.bincount(splits).tolist() == [12, 2, 3]

    @pytest.mark.parametrize("probabilities", [(0.8, 0.2, 0.0), (0.8, 0.0, 0.2), (1.0, 0.0, 0.0)])
    def test_zero_probability_split_is_empty(self, probabilities):
        splits = stratified_split_indices(np.repeat(np.arange(10), 8), probabilities)

        assert np.bincount(splits, minlength=3) == pytest.approx(80 * np.array(probabilities))

    def test_probabilities_have_to_sum_to_one(self):
        with pytest.raises(ValueError, match="must sum to 1, got 100"):
            stratified_split_indices(np.array([0, 0, 1, 1]), probabilities=(70, 10, 20))

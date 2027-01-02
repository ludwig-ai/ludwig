import logging

import numpy as np
import pandas as pd
import pytest

from ludwig.data.negative_sampling import negative_sample


def test_negative_sample():
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3],
            "item_id": ["a", "b", "b", "c", "a"],
            "label": [1, 1, 1, 1, 1],
        }
    )

    df_with_samples = negative_sample(df, "user_id", "item_id", "label")

    assert 9 <= len(df_with_samples) <= 10
    assert df_with_samples["label"].sum() == 5

    # Check data types
    assert df_with_samples["user_id"].dtype == "int64"
    assert df_with_samples["item_id"].dtype == df["item_id"].dtype

    # Check that the negative samples are unique user-item pairs
    assert len(df_with_samples) == len(df_with_samples.drop_duplicates(["user_id", "item_id"]))


@pytest.mark.parametrize("neg_val", [0, -1])
def test_known_negatives_are_not_sampled_again(neg_val: int):
    # Each user likes one of four items and dislikes two, so there is only one item left.
    df = pd.DataFrame(
        {"user_id": [1, 1, 1, 2, 2, 2], "item_id": list("abcbcd"), "label": [1, neg_val, neg_val] * 2},
    )

    samples = negative_sample(df, "user_id", "item_id", "label", neg_val=neg_val)[len(df) :]

    assert list(samples.itertuples(index=False, name=None)) == [(1, "d", neg_val), (2, "a", neg_val)]


def test_positive_interactions_are_not_sampled():
    """The labels of an item can cancel each other out, like those of a user who first likes an item."""
    df = pd.DataFrame({"user_id": [1, 1, 1, 2], "item_id": list("aabc"), "label": [1, -1, 1, 1]})

    samples = negative_sample(df, "user_id", "item_id", "label", neg_pos_ratio=3)[len(df) :]

    pairs = sorted(samples[["user_id", "item_id"]].itertuples(index=False, name=None))
    assert pairs == [(1, "c"), (2, "a"), (2, "b")]


def test_log_progress_with_few_users(caplog):
    df = pd.DataFrame({"user_id": [1, 2], "item_id": ["a", "b"], "label": [1, 1]})
    with caplog.at_level(logging.INFO):
        assert len(negative_sample(df, "user_id", "item_id", "label", log_pct=10)) == 4
    assert [record.getMessage()[:32] for record in caplog.records] == [
        "Negative sampling progress: 0% i",
        "Negative sampling progress: 50% ",
    ]


def test_duplicate_positives_count_once():
    df = pd.DataFrame({"user": [1, 1, 2, 2], "item": list("aabc"), "label": [1, 1, 0, 0]})
    samples = negative_sample(df, "user", "item", "label")[len(df) :]
    assert samples["user"].tolist() == [1]
    assert samples["item"].iloc[0] in ("b", "c")


def test_negative_sample_matches_seeded_dense_choice(monkeypatch):
    # Consecutive and repeated observations, a user with no unseen items,
    # and a shortfall that must carry over to the last user.
    df = pd.DataFrame(
        {
            "user": [1] * 4 + [2] * 7 + [3],
            "item": [5, 2, 1, 2, *range(7), 3],
            "label": [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1],
        }
    )
    rng = np.random.RandomState(42)
    expected = [
        *[(1, item, 0) for item in rng.choice([0, 3, 4, 6], 2, replace=False)],
        *[(3, item, 0) for item in rng.choice([0, 1, 2, 4, 5, 6], 2, replace=False)],
    ]
    monkeypatch.setattr(np.random, "choice", np.random.RandomState(42).choice)

    samples = negative_sample(df, "user", "item", "label")[len(df) :]

    assert list(samples.itertuples(index=False, name=None)) == expected

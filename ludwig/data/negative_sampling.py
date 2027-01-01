import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import scipy

from ludwig.utils.types import DataFrame


def _negative_sample_user(
    interaction_row: np.ndarray, num_positives: int, neg_pos_ratio: int, extra_samples: int
) -> tuple[list[int], int]:
    """Returns a list of negative item indices for given user-item interactions.

    If there are not enough negative items, takes all of them and adds the difference to the extra_samples
    otherwise, samples with replacement.

    Params:
        interaction_row: whether there is an interaction of the user with each item
        num_positives: number of items with a positive interaction
        neg_pos_ratio: number of negative samples per positive sample
        extra_samples: number of additional samples to add to the negative sample list
    Returns:
        Tuple of list of negative item indices and number of extra samples
    """
    # Find all items that are not interacted with by the user
    neg_items = np.flatnonzero(~interaction_row)
    available_samples = len(neg_items)

    # Randomly sample negative items
    samples_required = num_positives * neg_pos_ratio + extra_samples
    should_sample = samples_required <= available_samples

    neg_items = np.random.choice(neg_items, samples_required, replace=False) if should_sample else neg_items

    return neg_items.tolist(), max(0, samples_required - available_samples)


def negative_sample(
    df: DataFrame,
    user_id_col: str = "customer_id",
    item_id_col: str = "article_id",
    label_col: str = "label",
    neg_pos_ratio: int = 1,
    neg_val: Any = 0,
    log_pct: int = 0,
):
    """Negative sampling for implicit feedback datasets.

    Params:
        df: DataFrame containing user-item interactions
        user_id_col: column name for user ids
        item_id_col: column name for item ids
        label_col: column name for interaction labels (e.g. 1 for positive interaction)
        neg_pos_ratio: number of negative samples per positive sample
        neg_val: label value for the negative samples
        log_pct: log progress every log_pct percent. 0 to disable
    Returns:
        Input DataFrame with negative samples appended

    Source: https://petamind.com/fast-uniform-negative-sampling-for-rating-matrix/
    """
    # TODO(joppe): support out of memory negative sampling using Dask
    if not isinstance(df, pd.DataFrame):
        df = df.compute()

    user_id_cat = df[user_id_col].astype("category").cat
    user_id_codes = user_id_cat.codes.values

    item_id_cat = df[item_id_col].astype("category").cat
    item_id_codes = item_id_cat.codes.values

    # Create the user-item matrices of all interactions and of the positive ones. The labels cannot be used as values,
    # because they can be 0 or cancel each other out.
    codes = (user_id_codes, item_id_codes)
    interactions = scipy.sparse.coo_matrix((np.ones(len(df)), codes)).toarray() > 0
    is_positive = (df[label_col] != neg_val).to_numpy(dtype=float)
    positives = scipy.sparse.coo_matrix((is_positive, codes)).toarray() > 0

    nrows = len(interactions)
    niter_log = max(1, int(nrows * log_pct / 100))
    start_time = time.time()

    user_indices, item_indices = [], []
    extra_samples = 0
    for user_idx, (interaction_row, num_positives) in enumerate(zip(interactions, positives.sum(axis=1))):
        if log_pct > 0 and user_idx % niter_log == 0:
            logging.info(
                f"Negative sampling progress: {float(user_idx) * 100 / nrows:0.0f}% in {time.time() - start_time:0.2f}s"
            )

        neg_items_for_user, extra_samples = _negative_sample_user(
            interaction_row, num_positives, neg_pos_ratio, extra_samples
        )

        # Add to negative user-item pairs
        item_indices += neg_items_for_user
        user_indices += [user_idx] * len(neg_items_for_user)

    negative_samples = pd.DataFrame(
        {
            # Map back to original user and item ids
            user_id_col: user_id_cat.categories[user_indices],
            item_id_col: item_id_cat.categories[item_indices],
            label_col: [neg_val] * len(item_indices),
        }
    )

    return pd.concat([df[[user_id_col, item_id_col, label_col]], negative_samples])

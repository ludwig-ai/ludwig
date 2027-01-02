import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import scipy

from ludwig.utils.types import DataFrame


def _negative_sample_user(
    observed: np.ndarray, num_items: int, num_positives: int, neg_pos_ratio: int, extra_samples: int
) -> tuple[list[int], int]:
    """Sample unseen items without replacement from sorted, unique observed item indices.

    If there are too few unseen items, return all of them in order and carry the shortfall to the next user.
    """
    available = num_items - len(observed)
    required = num_positives * neg_pos_ratio + extra_samples
    ranks = np.random.choice(available, required, replace=False) if required <= available else np.arange(available)

    # Each observed item shifts all unseen ranks at or beyond its position.
    # For example, observed [1, 2, 5] has gaps at ranks [1, 1, 3], so
    # ranks [0, 1, 2, 3] map to items [0, 3, 4, 6].
    gaps = observed - np.arange(len(observed))
    items = ranks + np.searchsorted(gaps, ranks, side="right")
    return items.tolist(), max(0, required - available)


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

    # Keep one entry per observed pair, even when labels cancel or repeat.
    codes = (user_id_codes, item_id_codes)
    interactions = scipy.sparse.csr_matrix((np.ones(len(df), dtype=bool), codes))
    is_positive = (df[label_col] != neg_val).to_numpy(dtype=bool)
    positives = scipy.sparse.csr_matrix((is_positive, codes))
    positives.eliminate_zeros()
    positive_counts = positives.getnnz(axis=1)

    nrows = interactions.shape[0]
    niter_log = max(1, int(nrows * log_pct / 100))
    start_time = time.time()

    user_indices, item_indices = [], []
    extra_samples = 0
    for user_idx, num_positives in enumerate(positive_counts):
        if log_pct > 0 and user_idx % niter_log == 0:
            logging.info(
                f"Negative sampling progress: {float(user_idx) * 100 / nrows:0.0f}% in {time.time() - start_time:0.2f}s"
            )

        # CSR construction from coordinates sorts and deduplicates each row.
        start, end = interactions.indptr[user_idx : user_idx + 2]
        neg_items_for_user, extra_samples = _negative_sample_user(
            interactions.indices[start:end], interactions.shape[1], num_positives, neg_pos_ratio, extra_samples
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

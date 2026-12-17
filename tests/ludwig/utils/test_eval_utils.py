import pytest

from ludwig.utils.eval_utils import ConfusionMatrix

# Imbalanced 3-class example from issue #4223. Class supports are 6, 2 and 1.
CONDITIONS = [0, 0, 0, 0, 0, 0, 1, 1, 2]
PREDICTIONS = [0, 0, 0, 0, 1, 2, 1, 2, 2]


def test_confusion_matrix_stats_averages():
    stats = ConfusionMatrix(CONDITIONS, PREDICTIONS).stats()

    # Per-class precision is 1, 1/2, 1/3 and per-class recall is 4/6, 1/2, 1.
    assert stats["avg_precision_macro"] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    assert stats["avg_recall_macro"] == pytest.approx((4 / 6 + 1 / 2 + 1) / 3)

    # Single-label micro precision and recall both reduce to accuracy.
    assert stats["avg_precision_micro"] == pytest.approx(6 / 9)
    assert stats["avg_recall_micro"] == pytest.approx(6 / 9)

    # Weighted averages weight each class by its support, so they must differ from micro here.
    assert stats["avg_precision_weighted"] == pytest.approx((6 * 1 + 2 * 1 / 2 + 1 * 1 / 3) / 9)
    assert stats["avg_recall_weighted"] == pytest.approx((6 * 4 / 6 + 2 * 1 / 2 + 1 * 1) / 9)
    assert stats["avg_precision_weighted"] != pytest.approx(stats["avg_precision_micro"])

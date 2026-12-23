"""Average aligned fold-model probabilities before thresholding (Equation 14)."""

from collections.abc import Iterable

import numpy as np


def average_probabilities(
    folds: Iterable[np.ndarray], *, expected_folds: int
) -> np.ndarray:
    """Average matched arrays in fold order with a float32 accumulator."""
    total = None
    count = 0
    for probability in folds:
        values = np.asarray(probability, dtype=np.float32)
        if not values.size or not np.isfinite(values).all():
            raise ValueError("Fold probability maps must be nonempty and finite")
        if total is None:
            total = values.copy()
        elif total.shape == values.shape:
            total += values
        else:
            raise ValueError("Fold probability maps must have identical shapes")
        count += 1
    if total is None or count != expected_folds:
        raise ValueError(f"Expected {expected_folds} fold maps, got {count}")
    total /= np.float32(count)
    return total

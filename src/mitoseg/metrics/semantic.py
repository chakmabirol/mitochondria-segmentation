"""Pool valid-region counts for Dice and IoU (Equations 11–12)."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class SemanticCounts:
    """Valid-region pixel counts for a section or a pooled volume."""

    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def dice(self) -> float:
        """Compute Dice, including the score of one for two empty masks."""
        pixels = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / pixels if pixels else 1.0

    @property
    def iou(self) -> float:
        """Compute IoU, including the score of one for two empty masks."""
        union = self.tp + self.fp + self.fn
        return self.tp / union if union else 1.0

    def metrics(self) -> dict[str, int | float]:
        """Return counts and fractional scores without rounding."""
        return {**asdict(self), "dice": self.dice, "iou": self.iou}


def semantic_counts(
    prediction: np.ndarray, target: np.ndarray, valid: np.ndarray
) -> SemanticCounts:
    """Count only annotated pixels in matching arrays."""
    if prediction.shape != target.shape or target.shape != valid.shape:
        raise ValueError("Prediction, target and valid mask shapes must match")
    valid = np.asarray(valid) > 0
    predicted = (np.asarray(prediction) > 0) & valid
    truth = (np.asarray(target) > 0) & valid
    tp = int(np.count_nonzero(predicted & truth))
    fp = int(np.count_nonzero(predicted)) - tp
    fn = int(np.count_nonzero(truth)) - tp
    return SemanticCounts(tp, fp, fn, int(np.count_nonzero(valid)) - tp - fp - fn)


def pool_semantic(rows: Iterable[SemanticCounts]) -> SemanticCounts:
    """Sum section or fold counts before calculating Dice and IoU."""
    tp = fp = fn = tn = 0
    for row in rows:
        tp += row.tp
        fp += row.fp
        fn += row.fn
        tn += row.tn
    return SemanticCounts(tp, fp, fn, tn)

"""Calculate pooled PQ, SQ and RQ, and slice-mean AJI+ (Section 4.3.3)."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class InstanceCounts:
    """Matched and unmatched objects and AJI+ for one section."""

    tp: int
    fp: int
    fn: int
    sum_matched_iou: float
    aji_plus: float


def _overlap(
    reference: np.ndarray, prediction: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Connected-component labels use consecutive positive IDs with zero background.
    n_ref = int(reference.max()) + 1
    n_pred = int(prediction.max()) + 1
    keys = reference.ravel().astype(np.int64) * n_pred + prediction.ravel()
    pairs = np.bincount(keys, minlength=n_ref * n_pred).reshape(n_ref, n_pred)
    ref_areas = pairs.sum(axis=1)[1:].astype(np.float64)
    pred_areas = pairs.sum(axis=0)[1:].astype(np.float64)
    return pairs[1:, 1:].astype(np.float64), ref_areas, pred_areas


def instance_counts(
    reference: np.ndarray, prediction: np.ndarray, *, match_iou: float
) -> InstanceCounts:
    """Match 2D components using a strict PQ cutoff and full AJI+ assignment."""
    if reference.ndim != 2 or reference.shape != prediction.shape or not reference.size:
        raise ValueError("Expected nonempty matching 2D instance arrays")
    if not 0.5 <= match_iou < 1.0:
        raise ValueError("The strict cutoff must ensure one-to-one PQ matches")
    intersection, ref_areas, pred_areas = _overlap(reference, prediction)
    union = ref_areas[:, None] + pred_areas[None, :] - intersection
    iou = np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 0
    )
    pq_pairs = iou > match_iou
    tp = int(pq_pairs.sum())
    # Keep the archived summation order of qualifying pairs.
    sum_iou = float(sum(iou[pq_pairs]))
    rows, columns = linear_sum_assignment(-iou)
    positive = intersection[rows, columns] > 0
    rows, columns = rows[positive], columns[positive]
    numerator = float(sum(intersection[rows, columns]))
    denominator = float(sum(union[rows, columns]))
    unmatched_ref = np.ones(len(ref_areas), dtype=bool)
    unmatched_pred = np.ones(len(pred_areas), dtype=bool)
    unmatched_ref[rows] = False
    unmatched_pred[columns] = False
    denominator += float(sum(ref_areas[unmatched_ref]))
    denominator += float(sum(pred_areas[unmatched_pred]))
    return InstanceCounts(
        tp,
        int(np.count_nonzero(pred_areas)) - tp,
        int(np.count_nonzero(ref_areas)) - tp,
        sum_iou,
        numerator / denominator if denominator else 1.0,
    )


def pool_instances(sections: Sequence[InstanceCounts]) -> dict[str, int | float]:
    """Pool PQ matching totals and average AJI+ by section."""
    if not sections:
        raise ValueError("At least one scored section is required")
    tp = sum(row.tp for row in sections)
    fp = sum(row.fp for row in sections)
    fn = sum(row.fn for row in sections)
    matched = float(np.sum([row.sum_matched_iou for row in sections]))
    denominator = tp + 0.5 * fp + 0.5 * fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "sum_matched_iou": matched,
        "pq": matched / denominator if denominator else 1.0,
        "sq": matched / tp if tp else (0.0 if denominator else 1.0),
        "rq": tp / denominator if denominator else 1.0,
        "slice_mean_aji_plus": float(np.mean([row.aji_plus for row in sections])),
    }

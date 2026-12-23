"""Select semantic thresholds on raw per-section IoU (Equation 13)."""

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from mitoseg.config import Settings

Section = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class SemanticCalibration:
    """The selected threshold, its pooled curve IoU and the candidate scores."""

    threshold: float
    pooled_iou: float
    thresholds: np.ndarray
    mean_ious: np.ndarray


def threshold_grid(settings: Settings) -> np.ndarray:
    """Generate the inclusive threshold grid in decimal steps."""
    start, stop, step = (
        Decimal(str(settings[key])) for key in ("start", "stop", "step")
    )
    if not 0 < start <= stop < 1 or step <= 0 or (stop - start) % step:
        raise ValueError(
            "Expected an inclusive threshold grid strictly between 0 and 1"
        )
    return np.array(
        [float(start + i * step) for i in range(int((stop - start) / step) + 1)]
    )


def select_threshold(grid: np.ndarray, scores: np.ndarray, center: float) -> int:
    """Prefer the highest score, then distance to center, then lower threshold."""
    if len(grid) != len(scores) or not len(grid) or not np.isfinite(scores).all():
        raise ValueError("Expected finite threshold scores on a nonempty grid")
    reference = Decimal(str(center))
    return min(
        range(len(grid)),
        key=lambda i: (-scores[i], abs(Decimal(str(grid[i])) - reference), grid[i]),
    )


def calibrate_semantic(
    sections: Iterable[Section], settings: Settings
) -> SemanticCalibration:
    """Give each calibration section equal weight and pool curve counts separately."""
    grid = threshold_grid(settings["thresholds"])
    intersection = np.zeros(len(grid), dtype=np.int64)
    union = np.zeros_like(intersection)
    scores = np.zeros(len(grid), dtype=np.float64)
    count = 0
    for probability, target, valid in sections:
        if probability.shape != target.shape or target.shape != valid.shape:
            raise ValueError("Calibration sections and masks must have matching shapes")
        valid = valid > 0.5
        p = np.asarray(probability, dtype=np.float32)[valid]
        truth = target[valid] > 0.5
        if not np.isfinite(p).all():
            raise FloatingPointError("Calibration probabilities must be finite")
        order = np.argsort(p, kind="stable")
        prefix = np.concatenate(([0], np.cumsum(truth[order], dtype=np.int64)))
        cut = np.searchsorted(p[order], grid, side="left")
        tp = prefix[-1] - prefix[cut]
        section_union = p.size - cut + prefix[-1] - tp
        intersection += tp
        union += section_union
        scores += tp / (section_union + settings["iou_epsilon"])
        count += 1

    if not count:
        raise ValueError("Threshold calibration needs at least one development section")
    mean = scores / count
    best = select_threshold(grid, mean, settings["tie_center"])
    pooled = intersection[best] / union[best] if union[best] else 1.0
    return SemanticCalibration(float(grid[best]), float(pooled), grid, mean)

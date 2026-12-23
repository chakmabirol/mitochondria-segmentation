"""Apply semantic cleanup and label 2D components (Sections 4.2.4 and 4.3)."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from mitoseg.config import Settings


@dataclass(frozen=True)
class InstancePolicy:
    """Frozen threshold and morphology for the instance branch."""

    threshold: float
    min_pixels: int
    opening: int
    closing: int
    fill_holes: bool
    label_neighbors: int
    morphology_neighbors: int


def _structure(neighbors: int) -> np.ndarray:
    if neighbors not in (4, 8):
        raise ValueError("Expected 4- or 8-neighbor connectivity")
    return ndimage.generate_binary_structure(2, 1 if neighbors == 4 else 2)


def _morphology(
    mask: np.ndarray, neighbors: int, opening: int, closing: int, fill_holes: bool
) -> np.ndarray:
    structure = _structure(neighbors)
    if opening:
        mask = ndimage.binary_opening(mask, structure=structure, iterations=opening)
    if closing:
        mask = ndimage.binary_closing(mask, structure=structure, iterations=closing)
    if fill_holes:
        mask = ndimage.binary_fill_holes(mask, structure=structure)
    return mask


def raw_mask(
    probability: np.ndarray, valid: np.ndarray, threshold: float
) -> np.ndarray:
    """Threshold a section and exclude unlabeled pixels."""
    if probability.ndim != 2 or probability.shape != valid.shape:
        raise ValueError("Expected matching 2D probability and valid masks")
    return (probability >= float(threshold)) & (valid > 0)


def clean_semantic(
    probability: np.ndarray, valid: np.ndarray, threshold: float, cleanup: Settings
) -> np.ndarray:
    """Apply the fixed semantic cleanup and reapply the valid mask."""
    neighbors = cleanup["neighbors"]
    mask = _morphology(
        raw_mask(np.asarray(probability, dtype=np.float32), valid, threshold),
        neighbors,
        cleanup["opening"],
        cleanup["closing"],
        cleanup["fill_holes"],
    )
    if cleanup["min_pixels"]:
        labels, _ = ndimage.label(mask, structure=_structure(neighbors))
        areas = np.bincount(labels.ravel())
        mask = (labels > 0) & (areas[labels] >= cleanup["min_pixels"])
    return mask & (valid > 0)


def reference_instances(
    target: np.ndarray, valid: np.ndarray, neighbors: int
) -> np.ndarray:
    """Label connected components in the valid portion of the reference mask."""
    return ndimage.label((target > 0) & (valid > 0), structure=_structure(neighbors))[0]


def filter_instances(labels: np.ndarray, minimum: int) -> np.ndarray:
    """Remove undersized components and keep consecutive positive IDs."""
    if minimum <= 1:
        return labels
    areas = np.bincount(labels.ravel())
    kept = areas >= minimum
    kept[0] = False
    remap = np.cumsum(kept, dtype=np.int32) * kept
    return remap[labels]


def label_instances(
    probability: np.ndarray, valid: np.ndarray, policy: InstancePolicy
) -> np.ndarray:
    """Apply the calibrated morphology and label the surviving components."""
    mask = _morphology(
        raw_mask(probability, valid, policy.threshold),
        policy.morphology_neighbors,
        policy.opening,
        policy.closing,
        policy.fill_holes,
    )
    labels = ndimage.label(
        mask & (valid > 0), structure=_structure(policy.label_neighbors)
    )[0]
    return filter_instances(labels, policy.min_pixels)

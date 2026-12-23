"""Decode benchmark labels and prepare image sections and patches (Sections 3.1–3.2)."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def decode_masks(
    masks: np.ndarray, *, foreground: Sequence[int], ignore: Sequence[int]
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Return binary benchmark targets and a mask of pixels eligible for scoring."""
    if not foreground or set(foreground) & set(ignore) or 0 in (*foreground, *ignore):
        raise ValueError("Foreground, ignored labels and background must be disjoint")
    unknown = np.setdiff1d(np.unique(masks), [0, *foreground, *ignore])
    if unknown.size:
        raise ValueError(f"Unexpected mask values {unknown.tolist()}")
    valid = ~np.isin(masks, ignore)
    target = np.isin(masks, foreground) & valid
    return target.astype(np.uint8), valid.astype(np.uint8)


def normalize_sections(
    images: np.ndarray, *, percentiles: Sequence[float], epsilon: float
) -> NDArray[np.float32]:
    """Apply Equation (1) to a full section or a section-first image stack."""
    images = np.asarray(images)
    if images.ndim not in (2, 3) or not images.size:
        raise ValueError("Expected a nonempty (H, W) or (Z, H, W) array")
    sections = images[None] if images.ndim == 2 else images
    result = np.zeros(sections.shape, dtype=np.float32)
    for z, section in enumerate(sections):
        pixels = section.astype(np.float32, copy=False)
        # The entire image determines the percentiles, including unlabeled borders.
        low, high = np.percentile(pixels.ravel(), percentiles)
        if high > low + epsilon:
            result[z] = np.clip((pixels - low) / (high - low), 0.0, 1.0)
    return result[0] if images.ndim == 2 else result


def pad_patch(
    image: np.ndarray, target: np.ndarray, valid: np.ndarray, patch_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center an undersized crop with reflected images and zero-filled masks."""
    if (
        image.ndim != 3
        or image.shape[:2] != target.shape
        or target.shape != valid.shape
    ):
        raise ValueError("Expected an (H, W, C) image and two aligned (H, W) masks")
    height, width = target.shape
    if min(height, width, patch_size) < 1:
        raise ValueError("Patch dimensions must be positive")
    dy, dx = max(0, patch_size - height), max(0, patch_size - width)
    if not (dy or dx):
        return image, target, valid
    padding = ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2))
    mode = "reflect" if min(height, width) > 1 else "edge"
    return (
        np.pad(image, (*padding, (0, 0)), mode=mode),
        np.pad(target, padding, mode="constant"),
        np.pad(valid, padding, mode="constant"),
    )

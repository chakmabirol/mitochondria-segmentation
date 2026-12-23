"""Construct consecutive-section and repeated-center inputs (Section 3.2, Equations 2–3)."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import tensorflow as tf


def context_indices(center: int, k: int, n_sections: int) -> tuple[int, ...]:
    """Return ordered section indices with replication at the physical stack edges."""
    if k < 0 or n_sections < 1:
        raise ValueError("Expected a nonnegative radius and a nonempty stack")
    if not 0 <= center < n_sections:
        raise IndexError(f"Section {center} is outside the stack")
    return tuple(
        min(max(z, 0), n_sections - 1) for z in range(center - k, center + k + 1)
    )


def context_stack(
    images: np.ndarray,
    center: int,
    k: int,
    *,
    y: slice = slice(None),
    x: slice = slice(None),
) -> np.ndarray:
    """Read normalized sections or aligned crops as a channels-last input."""
    if images.ndim != 3:
        raise ValueError("Expected a normalized (Z, H, W) stack")
    indices = context_indices(center, k, len(images))
    return np.moveaxis(images[list(indices), y, x], 0, -1)


def repeat_center(inputs: "tf.Tensor") -> "tf.Tensor":
    """Repeat the center channel at model entry, after the shared augmentations."""
    import tensorflow as tf

    channels = inputs.shape[-1]
    if channels is None or channels % 2 != 1:
        raise ValueError("The input must have a known, odd channel count")
    center = channels // 2
    return tf.repeat(inputs[..., center : center + 1], repeats=channels, axis=-1)

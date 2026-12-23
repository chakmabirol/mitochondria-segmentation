"""Assemble native-size logits using Gaussian overlap weights (Section 4.2.4)."""

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from mitoseg.config import Settings

if TYPE_CHECKING:
    import tensorflow as tf


class TileModel:
    """Reuse a compiled inference graph for a fixed tile size and channel count."""

    def __init__(self, model: "tf.keras.Model", tile_size: int, channels: int) -> None:
        import tensorflow as tf

        @tf.function(
            input_signature=[
                tf.TensorSpec((None, tile_size, tile_size, channels), tf.float32)
            ]
        )
        def predict(batch: tf.Tensor) -> tf.Tensor:
            return model(batch, training=False)

        self.predict = predict

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        """Predict logits, splitting the batch on device memory exhaustion."""
        import tensorflow as tf

        try:
            return np.asarray(
                self.predict(tf.convert_to_tensor(batch, dtype=tf.float32))
            )
        except tf.errors.ResourceExhaustedError:
            if len(batch) <= 1:
                raise
        midpoint = len(batch) // 2
        warnings.warn(
            "Retrying inference with smaller tile batches", RuntimeWarning, stacklevel=2
        )
        return np.concatenate([self(batch[:midpoint]), self(batch[midpoint:])], axis=0)


def tile_starts(length: int, tile: int, stride: int) -> tuple[int, ...]:
    """Cover the axis and align the last tile with its far edge."""
    if length < 1 or not 1 <= stride <= tile:
        raise ValueError(
            "Expected a positive axis and a stride between 1 and tile size"
        )
    final = max(0, length - tile)
    starts = tuple(range(0, final + 1, stride))
    return starts if starts[-1] == final else (*starts, final)


def gaussian_window(
    tile: int, sigma_divisor: float, minimum_weight: float
) -> np.ndarray:
    """Return the archived separable Gaussian with a peak of one."""
    coordinates = np.arange(tile, dtype=np.float32)
    center = (float(tile) - 1.0) / 2.0
    sigma = max(float(tile) / sigma_divisor, 1.0)
    axis = np.exp(-0.5 * ((coordinates - center) / sigma) ** 2)
    window = np.outer(axis, axis)
    window /= float(window.max())
    return np.maximum(window, minimum_weight).astype(np.float32)


def tiled_logits(
    predict: Callable[[np.ndarray], np.ndarray], image: np.ndarray, settings: Settings
) -> np.ndarray:
    """Blend tile logits in row-major order and crop to the original shape."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or not image.size:
        raise ValueError("Expected a nonempty channels-last section")
    tile, stride, batch_size = (
        settings[k] for k in ("tile_size", "stride", "batch_size")
    )
    if batch_size < 1:
        raise ValueError("Inference batch size must be positive")
    original_h, original_w = image.shape[:2]
    pad_h, pad_w = max(0, tile - original_h), max(0, tile - original_w)
    if pad_h or pad_w:
        image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    height, width = image.shape[:2]
    positions = [
        (y, x)
        for y in tile_starts(height, tile, stride)
        for x in tile_starts(width, tile, stride)
    ]
    window = gaussian_window(
        tile, settings["gaussian_sigma_divisor"], settings["minimum_weight"]
    )
    total = np.zeros((height, width), dtype=np.float32)
    weights = np.zeros_like(total)
    for start in range(0, len(positions), batch_size):
        group = positions[start : start + batch_size]
        batch = np.stack([image[y : y + tile, x : x + tile] for y, x in group])
        logits = np.asarray(predict(batch), dtype=np.float32)
        if logits.shape != (len(group), tile, tile, 1):
            raise ValueError(f"Unexpected tile logits shape {logits.shape}")
        for (y, x), logit in zip(group, logits[..., 0], strict=True):
            total[y : y + tile, x : x + tile] += logit * window
            weights[y : y + tile, x : x + tile] += window
    return (total / weights)[:original_h, :original_w]

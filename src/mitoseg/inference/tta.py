"""Realign and average four flipped logit maps (Section 4.2.4)."""

from collections.abc import Callable

import numpy as np

from mitoseg.config import Settings
from mitoseg.inference.tiling import tiled_logits


def predict_section(
    predict_tiles: Callable[[np.ndarray], np.ndarray],
    image: np.ndarray,
    settings: Settings,
) -> np.ndarray:
    """Tile each orientation, undo the flips and apply sigmoid to the mean logits."""
    match settings["tta"]:
        case "flip4":
            orientations = ((), (0,), (1,), (0, 1))
        case "none":
            orientations = ((),)
        case other:
            raise ValueError(f"Unknown flip mode {other}")
    logits = []
    for axes in orientations:
        transformed = np.flip(image, axis=axes)
        logits.append(
            np.flip(tiled_logits(predict_tiles, transformed, settings), axis=axes)
        )
    mean = np.mean(np.stack(logits), axis=0)
    limit = settings["logit_clip"]
    return 1.0 / (1.0 + np.exp(-np.clip(mean, -limit, limit)))

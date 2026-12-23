"""Contiguous outer folds and isolated inner validation blocks (Section 4.1)."""

from dataclasses import dataclass

import numpy as np

from mitoseg.config import Settings
from mitoseg.reproducibility import inner_seed


@dataclass(frozen=True)
class Fold:
    """Ordered, zero-based section centers for one benchmark fold."""

    index: int
    training: tuple[int, ...]
    inner_validation: tuple[int, ...]
    held_out: tuple[int, ...]
    outer_embargo: tuple[int, ...]
    inner_embargo: tuple[int, ...]


def _partition(
    candidates: np.ndarray, block: np.ndarray, radius: int
) -> tuple[np.ndarray, np.ndarray]:
    # Both windows extend by the embargo radius toward the other center.
    outside = (candidates < block[0]) | (candidates > block[-1])
    separated = (candidates < block[0] - 2 * radius) | (
        candidates > block[-1] + 2 * radius
    )
    return candidates[separated], candidates[outside & ~separated]


def _inner_block(eligible: np.ndarray, settings: Settings, fold: int) -> np.ndarray:
    runs = np.split(eligible, np.flatnonzero(np.diff(eligible) != 1) + 1)
    longest = max(map(len, runs))
    tied = [run for run in runs if len(run) == longest]
    rng = np.random.default_rng(inner_seed(settings, fold))
    run = tied[rng.integers(len(tied))]
    size = max(1, round(len(eligible) * settings["inner_fraction"]))
    # Preserve the original limits for short contiguous runs.
    size = min(size, max(1, longest // 3))
    size = min(size, max(1, longest - 2 * settings["embargo_radius"] - 1))
    start = rng.integers(longest - size + 1)
    return run[start : start + size]


def make_folds(n_sections: int, settings: Settings) -> tuple[Fold, ...]:
    """Split a benchmark training stack using the shared split settings for every k."""
    count = settings["folds"]
    radius = settings["embargo_radius"]
    if (
        not 2 <= count <= n_sections
        or radius < 0
        or not 0 < settings["inner_fraction"] < 0.5
    ):
        raise ValueError(
            "Invalid fold count, embargo radius or inner validation fraction"
        )
    centers = np.arange(n_sections)
    folds = []
    for index, held_out in enumerate(np.array_split(centers, count)):
        eligible, outer_gap = _partition(centers, held_out, radius)
        if not eligible.size:
            raise ValueError(
                f"No centers remain after the outer embargo in fold {index}"
            )
        inner = _inner_block(eligible, settings, index)
        training, inner_gap = _partition(eligible, inner, radius)
        if not training.size:
            raise ValueError(f"No training centers remain in fold {index}")
        folds.append(
            Fold(
                index=index,
                training=tuple(training.tolist()),
                inner_validation=tuple(inner.tolist()),
                held_out=tuple(held_out.tolist()),
                outer_embargo=tuple(outer_gap.tolist()),
                inner_embargo=tuple(inner_gap.tolist()),
            )
        )
    return tuple(folds)

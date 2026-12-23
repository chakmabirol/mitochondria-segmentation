"""Test the matching and pooling rules of Section 4.3.3."""

import numpy as np
import pytest

from mitoseg.metrics.instance import instance_counts, pool_instances


def test_pq_strict_cutoff_aji_assignment_and_pool() -> None:
    """A pair at IoU 0.5 contributes to AJI+ and misses the strict PQ cutoff."""
    target = np.array([[1, 1, 0, 2, 2, 0]])
    prediction = np.array([[1, 0, 0, 2, 2, 3]])
    first = instance_counts(target, prediction, match_iou=0.5)
    assert (first.tp, first.fp, first.fn) == (1, 2, 1)
    assert first.aji_plus == pytest.approx(3 / 5)

    empty = instance_counts(np.zeros_like(target), np.zeros_like(target), match_iou=0.5)
    pooled = pool_instances([first, empty])
    assert pooled["sq"] == 1.0
    assert pooled["rq"] == pooled["pq"] == pytest.approx(1 / 2.5)
    assert pooled["slice_mean_aji_plus"] == pytest.approx(0.8)
    assert pool_instances([empty])["pq"] == 1.0


def test_aji_uses_one_to_one_matches() -> None:
    """Only one predicted piece can match a split ground-truth object."""
    truth = np.array([[1, 1, 1, 1, 1]])
    prediction = np.array([[1, 1, 0, 2, 2]])
    metrics = instance_counts(truth, prediction, match_iou=0.5)
    assert metrics.aji_plus == pytest.approx(2 / 7)

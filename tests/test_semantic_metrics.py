"""Test valid-region pixel counting and pooled reductions (Section 4.3.1)."""

import numpy as np
import pytest

from mitoseg.metrics.semantic import SemanticCounts, pool_semantic, semantic_counts


def test_semantic_pooling() -> None:
    """A pooled score uses summed counts and excludes unlabeled pixels."""
    p = np.array([[1, 1, 0], [1, 0, 0]])
    t = np.array([[1, 0, 1], [0, 0, 1]])
    valid = np.array([[1, 1, 1], [0, 1, 1]])
    first = semantic_counts(p, t, valid)
    assert first == SemanticCounts(1, 1, 2, 1)
    pooled = pool_semantic([first, SemanticCounts(8, 1, 1, 20)])
    assert pooled.dice == pytest.approx(18 / 23)
    assert pooled.iou == pytest.approx(9 / 14)


def test_empty_semantic_masks() -> None:
    """Two empty masks score one after restricting to valid pixels."""
    p = np.array([[0, 1]])
    t = np.array([[0, 0]])
    valid = np.array([[1, 0]])
    counts = semantic_counts(p, t, valid)
    assert counts.dice == counts.iou == 1.0

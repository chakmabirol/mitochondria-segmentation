"""Test semantic cleanup and instance connectivity (Sections 4.2.4 and 4.3)."""

from dataclasses import replace

import numpy as np

from mitoseg.inference.postprocessing import (
    InstancePolicy,
    clean_semantic,
    label_instances,
)


def test_semantic_cleanup_and_valid_region() -> None:
    """Retain a large object with its hole and exclude invalid pixels."""
    probability = np.zeros((48, 48), dtype=np.float32)
    probability[4:33, 4:33] = 0.9
    probability[14:20, 14:20] = 0.0
    probability[39:44, 39:44] = 0.9
    valid = np.ones_like(probability, dtype=bool)
    valid[:, 29:31] = False
    cleanup = {
        "neighbors": 4,
        "opening": 1,
        "closing": 1,
        "min_pixels": 256,
        "fill_holes": False,
    }
    result = clean_semantic(probability, valid, 0.5, cleanup)
    assert result[9, 9]
    assert not result[17, 17] and not result[40, 40]
    assert not result[~valid].any()


def test_diagonal_instances_and_holes() -> None:
    """Join diagonals for 8-neighbor labels and fill holes before filtering."""
    p = np.array([[1, 0], [0, 1]], dtype=np.float32)
    valid = np.ones_like(p)
    policy = InstancePolicy(0.5, 0, 0, 0, True, 8, 4)
    assert label_instances(p, valid, policy).max() == 1
    assert label_instances(p, valid, replace(policy, label_neighbors=4)).max() == 2
    ring = np.ones((7, 7), dtype=np.float32)
    ring[2:5, 2:5] = 0
    assert (
        label_instances(ring, np.ones_like(ring), replace(policy, min_pixels=49)).sum()
        == 49
    )

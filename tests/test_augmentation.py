"""Exercise the shared transformations in Section 3.3 with synthetic patches."""

from pathlib import Path

import numpy as np

from mitoseg.config import load_study
from mitoseg.data.augmentation import augment


def test_repeated_center_and_valid_region() -> None:
    """Force affine and CLAHE and compare both operation orders exactly."""
    study = load_study(Path(__file__).resolve().parents[1] / "configs")
    settings = study.base["augmentation"]
    settings["probabilities"].update(affine=1.0, clahe=1.0)
    seed = study.base["seeds"]["reference"]
    image = np.random.default_rng(seed).random((32, 32, 7), dtype=np.float32)
    masks = np.ones((32, 32, 3), dtype=np.float32)
    masks[..., 1] = 0
    masks[5:27, 4:24, 1] = 1
    masks[13:18, 13:18, 2] = 0

    def repeated(patch: np.ndarray) -> np.ndarray:
        return np.repeat(patch[..., 3:4], 7, axis=-1)

    original, aligned = augment(image, masks, np.random.default_rng(seed), settings)
    after, aligned_repeated = augment(
        repeated(image), masks, np.random.default_rng(seed), settings
    )
    np.testing.assert_array_equal(repeated(original), after)
    np.testing.assert_array_equal(aligned, aligned_repeated)
    target, valid, boundary = np.moveaxis(aligned, -1, 0)
    assert target.any() and boundary.any() and (valid == 0).any()
    assert np.all(target <= valid)
    assert np.all(boundary <= valid)

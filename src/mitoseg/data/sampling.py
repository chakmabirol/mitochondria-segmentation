"""Sample benchmark patches from eligible section centers (Sections 3.2 and 4.2.1)."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from mitoseg.config import Settings
from mitoseg.data.augmentation import augment
from mitoseg.data.context import context_stack
from mitoseg.data.datasets import Volume
from mitoseg.data.preprocessing import pad_patch
from mitoseg.reproducibility import batch_rng


@dataclass(frozen=True)
class _Candidates:
    shape: tuple[int, int]
    components: list[np.ndarray]
    boundary: np.ndarray
    foreground: np.ndarray
    valid: np.ndarray


def _coordinates(mask: np.ndarray, limit: int) -> np.ndarray:
    points = np.argwhere(mask).astype(np.int32)
    step = max(1, (len(points) + limit - 1) // limit)
    return points[::step].copy()


def _candidates(target: np.ndarray, valid: np.ndarray, limits: Settings) -> _Candidates:
    inside = valid > 0.5
    foreground = (target > 0.5) & inside
    padded = np.pad(foreground, 1, mode="edge")
    neighbors = (
        padded[:-2, 1:-1],
        padded[2:, 1:-1],
        padded[1:-1, :-2],
        padded[1:-1, 2:],
    )
    # Preserve the four-neighbor boundary rule used for patch selection.
    edge = (foreground ^ np.logical_and.reduce(neighbors)) & inside
    labels, _ = ndimage.label(foreground)
    components = []
    for label, box in enumerate(ndimage.find_objects(labels), start=1):
        points = _coordinates(labels[box] == label, limits["component"])
        points += (box[0].start, box[1].start)
        components.append(points)
    return _Candidates(
        target.shape,
        components,
        _coordinates(edge, limits["boundary"]),
        _coordinates(foreground, limits["foreground"]),
        _coordinates(inside, limits["valid"]),
    )


def _origin(
    candidates: _Candidates, size: int, p: Settings, rng: np.random.Generator
) -> tuple[int, int]:
    height, width = candidates.shape
    draw = rng.random()
    boundary_end = p["component"] + p["boundary"]
    if candidates.components and draw < p["component"]:
        points = candidates.components[rng.integers(len(candidates.components))]
    elif len(candidates.boundary) and draw < boundary_end:
        points = candidates.boundary
    elif len(candidates.foreground) and draw < boundary_end + p["foreground"]:
        points = candidates.foreground
    else:
        points = candidates.valid

    if len(points):
        y, x = points[rng.integers(len(points))]
    else:
        y, x = rng.integers(height), rng.integers(width)
    # Move the crop inward when its proposed center is near an image edge.
    top = min(max(int(y) - size // 2, 0), height - size)
    left = min(max(int(x) - size // 2, 0), width - size)
    return top, left


class PatchSampler:
    """Cache sampling coordinates only for the supplied training or validation centers."""

    def __init__(
        self, volume: Volume, centers: Sequence[int], config: Settings
    ) -> None:
        self.volume = volume
        self.centers = tuple(centers)
        if (
            not self.centers
            or min(self.centers) < 0
            or max(self.centers) >= len(volume.images)
        ):
            raise ValueError("Expected nonempty section centers within the stack")
        self.k = config["run"]["k"]
        self.size = config["training"]["patch_size"]
        self.batch_size = config["training"]["batch_size"]
        self.probabilities = config["sampling"]["probabilities"]
        self.augmentation = config["augmentation"]
        self.small = min(volume.images.shape[1:]) < self.size
        self.candidates = {}
        for z in self.centers:
            target, valid = volume.target[z], volume.valid[z]
            if self.small:
                _, target, valid = pad_patch(
                    volume.images[z, ..., None], target, valid, self.size
                )
            self.candidates[z] = _candidates(
                target, valid, config["sampling"]["coordinate_limits"]
            )

    def _patch(self, z: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        candidates = self.candidates[z]
        top, left = _origin(candidates, self.size, self.probabilities, rng)
        y, x = slice(top, top + self.size), slice(left, left + self.size)
        target, valid = self.volume.target[z], self.volume.valid[z]
        if self.small:
            stack = context_stack(self.volume.images, z, self.k)
            stack, target, valid = pad_patch(stack, target, valid, self.size)
            image = stack[y, x]
        else:
            image = context_stack(self.volume.images, z, self.k, y=y, x=x)
        masks = np.stack([target[y, x], valid[y, x]], axis=-1)
        return np.ascontiguousarray(image, dtype=np.float32), masks.astype(np.float32)

    def batch(
        self, *, seed: int, epoch: int, batch: int, training: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return channels-last images and packed target and valid masks."""
        rng = batch_rng(seed, epoch if training else 0, batch)
        images, targets = [], []
        for _ in range(self.batch_size):
            z = self.centers[rng.integers(len(self.centers))]
            image, masks = self._patch(z, rng)
            if training:
                image, masks = augment(image, masks, rng, self.augmentation)
            images.append(image)
            targets.append(masks)
        return np.stack(images), np.stack(targets)

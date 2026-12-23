"""Read aligned MitoEM sections and normalize image crops on demand."""

import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from mitoseg.config import Settings, Study
from mitoseg.data.context import context_indices
from mitoseg.data.datasets import _files


class SectionStack:
    """A section-first stack backed by NPY, HDF5 or ordered section images."""

    def __init__(
        self,
        path: Path,
        *,
        labels: bool = False,
        view: tuple[int, int, int],
        offset: tuple[int, int, int] = (0, 0, 0),
        backing_shape: tuple[int, int, int] | None = None,
    ) -> None:
        if not path.exists():
            raise FileNotFoundError(path)
        self.path, self.labels, self.shape, self.offset = path, labels, view, offset
        self.files = _files(path) if path.is_dir() else None
        self.array = None
        if self.files is not None:
            if not self.files:
                raise ValueError(f"No section images in {path}")
            physical = (len(self.files), *self._read_file(0).shape)
        elif path.suffix == ".npy":
            self.array = np.load(path, mmap_mode="r", allow_pickle=False)
            physical = self.array.shape
        elif path.suffix in (".h5", ".hdf5"):
            import h5py

            with h5py.File(path, "r") as source:
                physical = source["main"].shape
        else:
            raise ValueError(
                f"Expected a section directory, NPY or HDF5 stack at {path}"
            )
        self._section_shape = tuple(physical[1:])
        if backing_shape is None:
            backing_shape = view
        if tuple(physical) != backing_shape or any(
            start < 0 or start + length > size
            for start, length, size in zip(offset, view, physical, strict=True)
        ):
            raise ValueError(
                f"Expected backing shape {backing_shape} at {path}, found {physical}"
            )

    def _read_file(self, index: int) -> np.ndarray:
        with Image.open(self.files[index]) as frame:
            if not self.labels and np.asarray(frame).ndim != 2:
                frame = frame.convert("L")
            return np.array(frame)

    def read(
        self, section: int, y: slice = slice(None), x: slice = slice(None)
    ) -> np.ndarray:
        """Read a section or contiguous crop in the declared coordinates."""
        if not 0 <= section < self.shape[0]:
            raise IndexError(section)
        z0, y0, x0 = self.offset
        y1, y2, dy = y.indices(self.shape[1])
        x1, x2, dx = x.indices(self.shape[2])
        if (dy, dx) != (1, 1):
            raise ValueError("MitoEM crops must use a unit step")
        source = (z0 + section, slice(y0 + y1, y0 + y2), slice(x0 + x1, x0 + x2))
        if self.files is not None:
            raw = self._read_file(source[0])
            if raw.ndim != 2 or raw.shape != self._section_shape:
                raise ValueError(f"Inconsistent section dimensions in {self.path}")
            values = raw[source[1:]]
        elif self.array is not None:
            values = np.asarray(self.array[source])
        else:
            import h5py

            with h5py.File(self.path, "r") as handle:
                values = handle["main"][source]
        if self.labels and (
            values.dtype.kind not in "bui"
            or (values.dtype.kind == "i" and np.any(values < 0))
        ):
            raise ValueError(f"Expected nonnegative integer labels in {self.path}")
        return values

    def identity(self) -> Settings:
        """Record ordered file sizes and hashes of three sections without location metadata."""
        paths = self.files if self.files is not None else [self.path]
        sampled = (0, self.shape[0] // 2, self.shape[0] - 1)
        return {
            "shape": list(self.shape),
            "offset": list(self.offset),
            "file_sizes": [path.stat().st_size for path in paths],
            "sample_sha256": {
                str(z): sha256(np.ascontiguousarray(self.read(z))).hexdigest()
                for z in sorted(set(sampled))
            },
        }


class NormalizedSections:
    """Use full-section percentiles for both inference and crop-first sampling."""

    def __init__(self, stack: SectionStack, settings: Settings) -> None:
        self.stack = stack
        self.shape = stack.shape
        self.percentiles = tuple(settings["percentiles"])
        self.epsilon = settings["epsilon"]
        self._bounds = lru_cache(maxsize=self.shape[0])(self._read_bounds)
        self._normalized = lru_cache(maxsize=8)(self._full_section)

    def _limits(self, pixels: np.ndarray) -> tuple[float, float]:
        if not np.isfinite(pixels).all():
            raise ValueError("MitoEM image intensities must be finite")
        low, high = np.percentile(pixels.ravel(), self.percentiles)
        return float(low), float(high)

    def _read_bounds(self, z: int) -> tuple[float, float]:
        return self._limits(self.stack.read(z).astype(np.float32))

    def _scale(self, pixels: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
        low, high = limits
        if high <= low + self.epsilon:
            return np.zeros(pixels.shape, dtype=np.float32)
        return np.clip((pixels.astype(np.float32) - low) / (high - low), 0.0, 1.0)

    def _full_section(self, z: int) -> np.ndarray:
        pixels = self.stack.read(z).astype(np.float32)
        return self._scale(pixels, self._limits(pixels))

    def context(
        self, section: int, k: int, crop: tuple[slice, slice] | None = None
    ) -> np.ndarray:
        """Stack normalized neighboring images with replication at split edges."""
        indices = context_indices(section, k, self.shape[0])
        if crop is None:
            planes = [self._normalized(z) for z in indices]
        else:
            planes = [
                self._scale(self.stack.read(z, *crop), self._bounds(z)) for z in indices
            ]
        return np.stack(planes, axis=-1)


def _input(root: Path, name: str) -> Path:
    choices = [root / f"{name}{ext}" for ext in ("", ".npy", ".h5", ".hdf5")]
    present = [path for path in choices if path.exists()]
    if len(present) != 1:
        raise ValueError(f"Expected one local stack for {root / name}, found {present}")
    return present[0]


def _indices(stack: SectionStack) -> list[int] | None:
    if stack.files is None:
        return None
    start = stack.offset[0]
    files = stack.files[start : start + stack.shape[0]]
    matches = [re.search(r"(\d+)(?!.*\d)", path.stem) for path in files]
    if not all(matches):
        return None
    indices = [int(match.group()) for match in matches]
    if len(set(indices)) != len(indices):
        raise ValueError(f"Duplicate section indices in {stack.path}")
    return indices


def open_mitoem(
    study: Study, dataset: str, split: str, *, padded: Settings | None = None
) -> tuple[SectionStack, SectionStack]:
    """Open matching image and label stacks for the training or validation split."""
    if dataset not in study.experiments["targets"] or split not in (
        "train",
        "validation",
    ):
        raise ValueError(f"Unknown MitoEM split {dataset}/{split}")
    spec = study.datasets[dataset]
    shape = tuple(spec[f"{split}_shape"])
    root = study.paths[dataset]
    labels = SectionStack(_input(root, f"{split}_labels"), labels=True, view=shape)
    if padded is None:
        images = SectionStack(_input(root, f"{split}_images"), view=shape)
        image_ids, label_ids = _indices(images), _indices(labels)
        if image_ids is not None and label_ids is not None and image_ids != label_ids:
            raise ValueError(
                f"Image and label section IDs differ for {dataset}/{split}"
            )
    else:
        source = study.paths["mitoem_h_padded"]
        native_shape = (1000, *shape[1:])
        backing = tuple(
            n + 2 * p for n, p in zip(native_shape, padded["padding_zyx"], strict=True)
        )
        z, y, x = padded["offset_zyx"]
        z += spec["validation_sections"][0] if split == "validation" else 0
        images = SectionStack(
            source, view=shape, offset=(z, y, x), backing_shape=backing
        )
    return images, labels

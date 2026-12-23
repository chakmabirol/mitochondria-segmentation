"""Load and prepare the four benchmark training and test stacks (Sections 3.1–3.2)."""

import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageSequence

from mitoseg.config import Study
from mitoseg.data.preprocessing import decode_masks, normalize_sections


@dataclass(frozen=True)
class Volume:
    """Aligned image, foreground and valid-region stacks in section-first order."""

    images: np.ndarray
    target: np.ndarray
    valid: np.ndarray


def _source(root: Path, name: str) -> Path:
    path = root / name
    if path.exists():
        return path
    # The released folders differ in capitalization across copies.
    matches = [
        p for p in path.parent.iterdir() if p.name.casefold() == path.name.casefold()
    ]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one source matching {path}")
    return matches[0]


def _files(folder: Path) -> list[Path]:
    def key(path: Path) -> tuple:
        parts = re.split(r"(\d+)", path.name.lower())
        return tuple(int(part) if part.isdigit() else part for part in parts)

    extensions = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions),
        key=key,
    )


def _section(frame: Image.Image, *, mask: bool) -> np.ndarray:
    values = np.asarray(frame)
    if values.ndim == 2:
        # Preserve palette indices for masks and images, as in the original reader.
        return values
    if not mask:
        return np.asarray(frame.convert("L"))
    first = values[..., 0]
    if np.all(values == first[..., None]):
        return first
    if frame.mode in {"LA", "RGBA"}:
        if not np.all(values[..., -1] == 255):
            raise ValueError("Non-opaque masks require an explicit label mapping")
        if frame.mode == "LA":
            return first
    if frame.mode in {"RGB", "RGBA", "RGBX"} and np.all(
        values[..., :3] == first[..., None]
    ):
        return first
    raise ValueError("Color-coded masks require an explicit label mapping")


def _stack(source: Path | list[Path], *, mask: bool) -> np.ndarray:
    if isinstance(source, Path):
        with Image.open(source) as stack:
            return np.stack(
                [
                    _section(page.copy(), mask=mask)
                    for page in ImageSequence.Iterator(stack)
                ]
            )
    sections = []
    for path in source:
        with Image.open(path) as frame:
            sections.append(_section(frame, mask=mask))
    return np.stack(sections)


def _read_pair(images: Path, masks: Path, count: int) -> tuple[np.ndarray, np.ndarray]:
    if images.is_file() and masks.is_file():
        return _stack(images, mask=False), _stack(masks, mask=True)
    if not images.is_dir() or not masks.is_dir():
        raise ValueError("Expected two stacks or two section folders")
    inputs, labels = _files(images), _files(masks)
    if len(inputs) != count or len(labels) != count:
        raise ValueError(f"Expected {count} image and mask sections")

    def index(path: Path) -> int | None:
        tokens = re.findall(r"\d+", path.stem)
        return int(tokens[-1]) if tokens else None

    input_ids, label_ids = list(map(index, inputs)), list(map(index, labels))
    if None not in input_ids + label_ids and input_ids != label_ids:
        raise ValueError("Image and mask section indices differ after natural sorting")
    return _stack(inputs, mask=False), _stack(labels, mask=True)


def _archive(study: Study, dataset: str, split: str) -> Path:
    if dataset not in study.experiments["benchmarks"] or split not in ("train", "test"):
        raise ValueError(f"Unknown benchmark split {dataset}/{split}")
    return study.paths["outputs"] / "prepared" / dataset / f"{split}.npz"


def prepare_split(study: Study, dataset: str, split: str) -> Path:
    """Validate one source split and save raw and normalized inputs for local use."""
    path = _archive(study, dataset, split)
    spec = study.datasets[dataset]
    files = spec["files"][split]
    root = study.paths[dataset]
    expected = tuple(spec[f"{split}_shape"])
    images, masks = _read_pair(
        _source(root, files["images"]), _source(root, files["masks"]), expected[0]
    )
    if images.shape != expected or masks.shape != expected:
        raise ValueError(
            f"Expected {expected}, got images {images.shape} and masks {masks.shape}"
        )
    if not np.isfinite(images).all():
        raise ValueError("Non-finite image values")
    target, valid = decode_masks(
        masks, foreground=spec["foreground"], ignore=spec["ignore"]
    )
    normalized = normalize_sections(images, **study.base["normalization"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        np.savez(
            temporary, raw=images, normalized=normalized, target=target, valid=valid
        )
        temporary.replace(path)
    return path


def load_prepared(
    study: Study, dataset: str, split: str, *, native: bool = False
) -> Volume:
    """Load normalized custom-model inputs or raw intensities for native nnU-Net."""
    path = _archive(study, dataset, split)
    with np.load(path, allow_pickle=False) as data:
        return Volume(
            data["raw" if native else "normalized"], data["target"], data["valid"]
        )

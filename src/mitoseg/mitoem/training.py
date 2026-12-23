"""Train the in-domain MitoEM model and score the released validation split."""

from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
import tensorflow as tf

from mitoseg.artifacts import read_json, run_lock, save_json, sha256_file
from mitoseg.calibration.semantic import Section, calibrate_semantic
from mitoseg.config import Settings, Study
from mitoseg.data.augmentation import augment
from mitoseg.inference.postprocessing import clean_semantic, raw_mask
from mitoseg.inference.tiling import TileModel
from mitoseg.inference.tta import predict_section
from mitoseg.metrics.semantic import pool_semantic, semantic_counts
from mitoseg.mitoem.datasets import NormalizedSections, SectionStack, open_mitoem
from mitoseg.reproducibility import mitoem_rng
from mitoseg.training.trainer import (
    Batch,
    build_model,
    experiment_root,
    fit_epochs,
)


class _PatchSampler:
    """Draw the archived uniform and jittered foreground crops."""

    def __init__(
        self,
        images: NormalizedSections,
        labels: SectionStack,
        centers: range,
        config: Settings,
    ) -> None:
        self.images, self.labels = images, labels
        self.centers, self.config = np.array(centers), config
        self.size = config["training"]["patch_size"]
        self.options = config["sampling"]
        if min(images.shape[1:]) < self.size or not len(centers):
            raise ValueError(
                "MitoEM training needs eligible sections and a fitting patch size"
            )
        self.points = lru_cache(maxsize=len(centers))(self._foreground)

    def _foreground(self, z: int) -> np.ndarray:
        step, limit = self.options["grid_step"], self.options["max_points"]
        points = np.argwhere(self.labels.read(z)[::step, ::step] > 0) * step
        if len(points) > limit:
            indices = np.random.default_rng(z).choice(len(points), limit, replace=False)
            points = points[indices]
        return points

    def __call__(self, epoch: int, batch: int) -> Batch:
        train, run = self.config["training"], self.config["run"]
        rng = mitoem_rng(
            run["seed"], epoch * train["steps_per_epoch"] + batch, training=True
        )
        h, w = np.array(self.images.shape[1:]) - self.size
        jit = int(self.size * self.options["jitter_fraction"])
        images, masks = [], []
        for _ in range(train["batch_size"]):
            z = int(rng.choice(self.centers))
            top, left = int(rng.integers(h + 1)), int(rng.integers(w + 1))
            if rng.random() < self.options["foreground_attempt"]:
                points = self.points(z)
                if len(points):
                    y, x = points[rng.integers(len(points))]
                    top = int(
                        np.clip(y - self.size // 2 + rng.integers(-jit, jit + 1), 0, h)
                    )
                    left = int(
                        np.clip(x - self.size // 2 + rng.integers(-jit, jit + 1), 0, w)
                    )
            crop = (slice(top, top + self.size), slice(left, left + self.size))
            image = self.images.context(z, run["k"], crop)
            target = self.labels.read(z, *crop) > 0
            pack = np.stack((target, np.ones_like(target)), axis=-1)
            image, pack = augment(image, pack, rng, self.config["augmentation"])
            images.append(image)
            masks.append(pack)
        return np.stack(images), np.stack(masks)


def section_predictor(
    model: tf.keras.Model, images: NormalizedSections, k: int, inference: Settings
) -> Callable[[int], np.ndarray]:
    """Bind one tiled predictor to a model and its normalized image stack."""
    tiles = TileModel(model, inference["tile_size"], 2 * k + 1)

    def predict(index: int) -> np.ndarray:
        return predict_section(tiles, images.context(index, k), inference)

    return predict


def score_mitoem(
    predict: Callable[[int], np.ndarray],
    labels: SectionStack,
    threshold: float,
    cleanup: Settings,
) -> Settings:
    """Stream semantic section counts and pool them for the validation volume."""
    valid = np.ones(labels.shape[1:], dtype=bool)
    raw_rows, cleaned_rows = [], []
    for z in range(labels.shape[0]):
        probability = predict(z)
        if (
            not np.isfinite(probability).all()
            or probability.min() < 0
            or probability.max() > 1
        ):
            raise ValueError(f"Invalid MitoEM probabilities on section {z}")
        truth = labels.read(z) > 0
        raw_rows.append(
            semantic_counts(raw_mask(probability, valid, threshold), truth, valid)
        )
        cleaned = clean_semantic(probability, valid, threshold, cleanup)
        cleaned_rows.append(semantic_counts(cleaned, truth, valid))
    return {
        "threshold": threshold,
        "section_count": labels.shape[0],
        "semantic": pool_semantic(cleaned_rows).metrics(),
        "raw_semantic": pool_semantic(raw_rows).metrics(),
    }


def _inner_sections(
    predict: Callable[[int], np.ndarray], labels: SectionStack, centers: range
) -> Iterator[Section]:
    valid = np.ones(labels.shape[1:], dtype=bool)
    for center in centers:
        yield predict(center), labels.read(center) > 0, valid


def train_mitoem(study: Study, config: Settings) -> Settings:
    """Fit a MitoEM run and evaluate it once the source thresholds are frozen."""
    if config["run"]["group"] != "mitoem":
        raise ValueError("Expected an in-domain MitoEM configuration")
    root = experiment_root(study, config)
    with run_lock(root / ".fit.lock"):
        return _fit(study, config, root)


def _fit(study: Study, config: Settings, root: Path) -> Settings:
    run = config["run"]
    dataset, k, seed = (run[key] for key in ("dataset", "k", "seed"))
    padded = config["data"].get("padded_input")
    training_images, training_labels = open_mitoem(
        study, dataset, "train", padded=padded
    )
    settings = config["mitoem"]
    fitting = range(*settings["fitting"])
    inner = range(*settings["inner_validation"], settings["inner_step"])
    if fitting.stop + 2 * k > inner.start or (not fitting or not inner):
        raise ValueError(
            "MitoEM fitting and inner-validation contexts must be disjoint"
        )
    contract = {
        "fit_settings": {
            key: config[key]
            for key in (
                "run",
                "normalization",
                "sampling",
                "augmentation",
                "network",
                "loss",
                "training",
                "inference",
                "semantic",
            )
        },
        "fitting_sections": list(fitting),
        "inner_selection_sections": list(inner),
        "training_images": training_images.identity(),
        "training_labels": training_labels.identity(),
    }
    contract_path, training_path = (
        root / "contract.json",
        root / "training_summary.json",
    )
    if contract_path.is_file():
        stored = read_json(contract_path)
        stored["fit_settings"]["training"].pop("validation_steps", None)
        for role in ("training_images", "training_labels"):
            identity = stored[role]
            if "file_manifest_sha256" in identity:
                # Legacy records sampled the same sections but tied sizes to file times.
                portable = contract[role]
                matching_samples = all(
                    identity[key] == portable[key]
                    for key in ("shape", "offset", "sample_sha256")
                )
                if matching_samples:
                    stored[role] = portable
        if stored != contract:
            raise ValueError(f"MitoEM training inputs or settings differ for {root}")
        if read_json(contract_path) != contract:
            save_json(contract_path, contract)
    else:
        save_json(contract_path, contract)

    model = build_model(config, seed)
    inference = config["inference"]
    if training_path.is_file():
        trained = read_json(training_path)
        weights = root / trained["selected_checkpoint"]
        if sha256_file(weights) != trained["selected_checkpoint_sha256"]:
            raise ValueError(f"Selected MitoEM checkpoint differs from {training_path}")
        model.load_weights(weights)
    else:
        images = NormalizedSections(training_images, config["normalization"])
        sampler = _PatchSampler(images, training_labels, fitting, config)
        validation_options = inference | {"tta": config["training"]["checkpoint_tta"]}
        select = section_predictor(model, images, k, validation_options)

        def validate() -> tuple[float, float]:
            curve = calibrate_semantic(
                _inner_sections(select, training_labels, inner), config["semantic"]
            )
            return curve.threshold, float(curve.mean_ious.max())

        selected, history = fit_epochs(model, sampler, validate, config, root)
        predict_inner = section_predictor(model, images, k, inference)
        calibration = calibrate_semantic(
            _inner_sections(predict_inner, training_labels, inner), config["semantic"]
        )
        trained = {
            "dataset": dataset,
            "seed": seed,
            "k": k,
            "parameters": model.count_params(),
            "completed_epochs": len(history),
            "inner_calibration_sections": list(inner),
            "inner_calibration_threshold": calibration.threshold,
            "selected_epoch": selected.epoch,
            "selection_threshold": selected.threshold,
            "selection_mean_section_iou": selected.score,
            "selected_checkpoint": str(selected.path.relative_to(root)),
            "selected_checkpoint_sha256": sha256_file(selected.path),
        }
        save_json(training_path, trained)

    validation_images, validation_labels = open_mitoem(
        study, dataset, "validation", padded=padded
    )
    threshold = trained["inner_calibration_threshold"]
    validation = NormalizedSections(validation_images, config["normalization"])
    predict = section_predictor(model, validation, k, inference)
    score = score_mitoem(
        predict, validation_labels, threshold, config["semantic"]["cleanup"]
    )
    result = {"training": trained, "validation": score}
    save_json(root / "validation_summary.json", result)
    return result

"""Train and score custom benchmark folds using selected EMA checkpoints."""

from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil
import tensorflow as tf

from mitoseg.analysis.cost import recorded_epoch_seconds
from mitoseg.artifacts import read_json, run_lock, save_json, sha256_file
from mitoseg.calibration.instance import calibrate_instances, score_instances
from mitoseg.calibration.routes import Evaluation, calibration_route
from mitoseg.calibration.semantic import Section, calibrate_semantic
from mitoseg.config import Settings, Study
from mitoseg.data.context import context_stack
from mitoseg.data.datasets import Volume
from mitoseg.data.sampling import PatchSampler
from mitoseg.data.splits import Fold
from mitoseg.inference.postprocessing import InstancePolicy, clean_semantic, raw_mask
from mitoseg.inference.tiling import TileModel
from mitoseg.inference.tta import predict_section
from mitoseg.metrics.instance import InstanceCounts, pool_instances
from mitoseg.metrics.semantic import SemanticCounts, pool_semantic, semantic_counts
from mitoseg.models.deeplabv3 import build_deeplabv3
from mitoseg.models.residual_unet import build_residual_unet
from mitoseg.models.unet import build_unet
from mitoseg.models.unet_plus_plus import build_unet_plus_plus
from mitoseg.reproducibility import fold_seed, reset_model
from mitoseg.training.checkpointing import Checkpoints, Selection
from mitoseg.training.ema import ExponentialMovingAverage
from mitoseg.training.losses import make_loss
from mitoseg.training.schedule import make_optimizer

Batch = tuple[np.ndarray, np.ndarray]
SampleBatch = Callable[[int, int], Batch]

_BUILDERS = {
    "residual_unet": build_residual_unet,
    "unet": build_unet,
    "unet_plus_plus": build_unet_plus_plus,
    "deeplabv3": build_deeplabv3,
}


def experiment_root(study: Study, config: Settings) -> Path:
    """Name outputs by experiment, dataset and training seed."""
    run = config["run"]
    return (
        study.paths["outputs"]
        / run["group"]
        / run["dataset"]
        / run["experiment"]
        / f"seed_{run['seed']}"
    )


def fold_root(study: Study, config: Settings, fold: int) -> Path:
    """Locate the output directory for one zero-based fold."""
    return experiment_root(study, config) / f"fold_{fold:02d}"


def build_model(config: Settings, seed: int) -> tf.keras.Model:
    """Reset model initialization and use the configured custom architecture."""
    run = config["run"]
    if run["model"] not in _BUILDERS:
        raise ValueError(f"{run['model']} requires its own training entry point")
    reset_model(seed)
    size = config["training"]["patch_size"]
    return _BUILDERS[run["model"]]((size, size, 2 * run["k"] + 1), config)


class _MemorySamples:
    """Sample process RSS during training and read TensorFlow's allocator peak."""

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.process = psutil.Process()
        self.end = Event()
        self.peak = self.process.memory_info().rss
        self.gpu = "GPU:0" if tf.config.list_logical_devices("GPU") else None
        self.worker = Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.end.wait(self.interval):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self) -> "_MemorySamples":
        if self.gpu is not None:
            tf.config.experimental.reset_memory_stats(self.gpu)
        self.worker.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.end.set()
        self.worker.join()

    def snapshot(self) -> dict[str, int | None]:
        gpu_peak = (
            tf.config.experimental.get_memory_info(self.gpu)["peak"]
            if self.gpu is not None
            else None
        )
        return {
            "peak_ram_bytes": max(self.peak, self.process.memory_info().rss),
            "tensorflow_peak_gpu_vram_bytes": gpu_peak,
        }


def _epoch_batches(
    sample: SampleBatch, epoch: int, steps: int, config: Settings
) -> tf.data.Dataset:
    """Use deterministic batch IDs while cropping and prefetching patches."""
    training = config["training"]
    batch_size, patch = training["batch_size"], training["patch_size"]
    channels = 2 * config["run"]["k"] + 1

    def from_id(batch_id: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        images, masks = tf.numpy_function(
            lambda index: sample(epoch, int(index)),
            [batch_id],
            [tf.float32, tf.float32],
            stateful=False,
        )
        images.set_shape((batch_size, patch, patch, channels))
        masks.set_shape((batch_size, patch, patch, 2))
        return images, masks

    return (
        tf.data.Dataset.range(steps)
        .map(from_id, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
        .prefetch(tf.data.AUTOTUNE)
    )


def fit_epochs(
    model: tf.keras.Model,
    sample: SampleBatch,
    full_validation: Callable[[], tuple[float, float]],
    config: Settings,
    root: Path,
) -> tuple[Selection, list[Settings]]:
    """Fit and resume complete epochs, selecting exclusively on EMA predictions."""
    training = config["training"]
    optimizer = make_optimizer(training)
    loss = make_loss(config["loss"])
    ema = ExponentialMovingAverage(model, training["ema_decay"])
    checkpoints = Checkpoints(root, model, optimizer, ema, training)
    # Keras keeps dropout seed counters outside model.weights.
    counters = {
        f"counter_{i}": value.value
        for i, value in enumerate(model.non_trainable_variables)
        if value.name == "seed_generator_state"
    }
    checkpoints.recovery.random_counters = tf.train.Checkpoint(**counters)

    @tf.function
    def train_step(images: tf.Tensor, masks: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            value = loss(masks, model(images, training=True))
            tf.debugging.assert_all_finite(value, "Non-finite training loss")
        variables = model.trainable_variables
        gradients = tape.gradient(value, variables)
        optimizer.apply_gradients(zip(gradients, variables, strict=True))
        ema.update(model)
        return value

    def epoch_path(epoch: int) -> Path:
        return root / "epochs" / f"epoch_{epoch:04d}.json"

    start = checkpoints.restore()
    history = [read_json(epoch_path(epoch)) for epoch in range(1, start + 1)]
    if start < training["epochs"] and not checkpoints.stopped_early:
        with _MemorySamples(config["memory_sample_seconds"]) as memory:
            for epoch in range(start + 1, training["epochs"] + 1):
                clock = perf_counter()
                batches = _epoch_batches(
                    sample, epoch - 1, training["steps_per_epoch"], config
                )
                losses = [
                    float(train_step(images, masks).numpy())
                    for images, masks in batches
                ]
                row = {"epoch": epoch, "loss": float(np.mean(losses))}
                if checkpoints.should_check(epoch):
                    with ema.applied(model):
                        threshold, score = full_validation()
                    checkpoints.record_validation(epoch, score, threshold)
                    row.update(checkpoint_score=score, checkpoint_threshold=threshold)
                row.update(epoch_seconds=perf_counter() - clock, **memory.snapshot())
                save_json(epoch_path(epoch), row)
                checkpoints.finish_epoch(epoch)
                history.append(row)
                if checkpoints.stopped_early:
                    break
    selected = checkpoints.selected()
    model.load_weights(selected.path)
    return selected, history


def predict_volume(
    model: tf.keras.Model,
    volume: Volume,
    centers: Sequence[int],
    config: Settings,
    inference: Settings,
) -> np.ndarray:
    """Predict the listed sections in order, with context from their physical stack."""
    result = np.empty((len(centers), *volume.images.shape[1:]), dtype=np.float32)
    tile_model = TileModel(model, inference["tile_size"], 2 * config["run"]["k"] + 1)
    for index, center in enumerate(centers):
        image = context_stack(volume.images, center, config["run"]["k"])
        result[index] = predict_section(tile_model, image, inference)
    return result


def aligned_sections(
    probabilities: np.ndarray, volume: Volume, centers: Sequence[int]
) -> list[Section]:
    """Pair probabilities in their saved order with target and validity sections."""
    if probabilities.shape != (len(centers), *volume.target.shape[1:]):
        raise ValueError("Probability stack and requested sections do not align")
    return [
        (probability, volume.target[center], volume.valid[center])
        for probability, center in zip(probabilities, centers, strict=True)
    ]


def summarize_sections(rows: Sequence[Settings]) -> Settings:
    """Pool per-section semantic and instance counts across disjoint sections."""
    semantic = pool_semantic(SemanticCounts(**row["semantic"]) for row in rows)
    result: Settings = {"semantic": semantic.metrics(), "section_count": len(rows)}
    if rows and "instance" in rows[0]:
        result["instance"] = pool_instances(
            [InstanceCounts(**row["instance"]) for row in rows]
        )
    return result


def score_sections(
    sections: Sequence[Section],
    threshold: float,
    config: Settings,
    policy: InstancePolicy | None = None,
    *,
    raw: bool = False,
) -> Settings:
    """Score semantic masks and, when selected on development data, instance masks."""
    if not sections:
        raise ValueError("Expected at least one aligned scoring section")
    counts = []
    for probability, target, valid in sections:
        mask = (
            raw_mask(probability, valid, threshold)
            if raw
            else clean_semantic(
                probability, valid, threshold, config["semantic"]["cleanup"]
            )
        )
        counts.append({"semantic": asdict(semantic_counts(mask, target, valid))})
    if policy is not None:
        instances, _ = score_instances(
            sections, policy, config["instance"]["match_iou"]
        )
        for row, counts_for_section in zip(counts, instances, strict=True):
            row["instance"] = asdict(counts_for_section)
    result = summarize_sections(counts)
    result.update(threshold=threshold, sections=counts)
    if policy is not None:
        result["instance_policy"] = asdict(policy)
    return result


def _contract(config: Settings, fold: Fold, train_digest: str) -> Settings:
    return {
        "fit": {
            key: config[key]
            for key in (
                "seeds",
                "splits",
                "sampling",
                "augmentation",
                "network",
                "loss",
                "training",
                "inference",
                "semantic",
                "instance",
            )
        },
        "run": config["run"] | {"folds": [fold.index]},
        "sections": {
            key: list(value) for key, value in asdict(fold).items() if key != "index"
        },
        "prepared_train_sha256": train_digest,
    }


def _read_contract(path: Path) -> Settings:
    saved = read_json(path)
    saved["fit"]["seeds"].pop("validation_offset", None)
    saved["fit"]["training"].pop("validation_steps", None)
    return saved


def load_fold_result(
    root: Path, config: Settings, fold: Fold, train_digest: str
) -> Settings:
    """Require a complete result from the same inputs and fold before reusing it."""
    if _read_contract(root / "contract.json") != _contract(config, fold, train_digest):
        raise ValueError(f"Training inputs or settings differ for {root}")
    return read_json(root / "fold_summary.json")


def train_fold(
    volume: Volume, fold: Fold, config: Settings, root: Path, train_digest: str
) -> Settings:
    """Train a benchmark fold, then evaluate its selected model on held-out sections."""
    with run_lock(root / ".fit.lock"):
        return _train_fold(volume, fold, config, root, train_digest)


def _train_fold(
    volume: Volume, fold: Fold, config: Settings, root: Path, train_digest: str
) -> Settings:
    contract_path = root / "contract.json"
    contract = _contract(config, fold, train_digest)
    if contract_path.is_file():
        if _read_contract(contract_path) != contract:
            raise ValueError(f"Training inputs or settings differ for {root}")
        result_path = root / "fold_summary.json"
        if result_path.is_file():
            result = read_json(result_path)
            if not (root / result["selected_checkpoint"]).is_file():
                raise FileNotFoundError(root / result["selected_checkpoint"])
            if (root / result["held_out_probabilities"]).is_file():
                return result
    else:
        save_json(contract_path, contract)

    run = config["run"]
    seed = fold_seed(run["seed"], fold.index, config["seeds"]["fold_multiplier"])
    model = build_model(config, seed)
    sampler = PatchSampler(volume, fold.training, config)
    checkpoint_inference = config["inference"] | {
        "tta": config["training"]["checkpoint_tta"]
    }
    # Reuse the same traced predictor for each checkpoint validation.
    predictor = TileModel(model, checkpoint_inference["tile_size"], 2 * run["k"] + 1)

    def sample(epoch: int, batch: int) -> Batch:
        return sampler.batch(seed=seed, epoch=epoch, batch=batch, training=True)

    def validate() -> tuple[float, float]:
        probabilities = [
            predict_section(
                predictor,
                context_stack(volume.images, center, run["k"]),
                checkpoint_inference,
            )
            for center in fold.inner_validation
        ]
        sections = aligned_sections(
            np.asarray(probabilities), volume, fold.inner_validation
        )
        calibration = calibrate_semantic(sections, config["semantic"])
        # Preserve the archived direct, inclusive comparison for checkpoint scoring.
        pooled = pool_semantic(
            semantic_counts(raw_mask(p, valid, calibration.threshold), target, valid)
            for p, target, valid in sections
        )
        return calibration.threshold, pooled.iou

    selection, history = fit_epochs(model, sample, validate, config, root)
    inference = config["inference"]
    inner = aligned_sections(
        predict_volume(model, volume, fold.inner_validation, config, inference),
        volume,
        fold.inner_validation,
    )
    threshold = calibrate_semantic(inner, config["semantic"]).threshold
    evaluation = (
        Evaluation.BENCHMARK_CV if run["group"] == "benchmark" else Evaluation.ABLATION
    )
    route = calibration_route(evaluation)
    policy = None
    if route.instance is not None:
        policy = calibrate_instances(inner, config["instance"]).policy

    start = perf_counter()
    probabilities = predict_volume(model, volume, fold.held_out, config, inference)
    inference_seconds = perf_counter() - start
    scores = score_sections(
        aligned_sections(probabilities, volume, fold.held_out),
        threshold,
        config,
        policy,
    )
    scores.update(semantic_calibration=route.semantic)
    if route.instance is not None:
        scores["instance_calibration"] = route.instance
    destination = root / "held_out_probabilities.npy"
    with TemporaryDirectory(dir=root) as staging:
        temporary = Path(staging) / destination.name
        np.save(temporary, probabilities, allow_pickle=False)
        temporary.replace(destination)

    total = model.count_params()
    trainable = sum(int(np.prod(weight.shape)) for weight in model.trainable_weights)
    resources = {
        key: max((row[key] for row in history if row[key] is not None), default=None)
        for key in ("peak_ram_bytes", "tensorflow_peak_gpu_vram_bytes")
    }
    result = {
        "dataset": run["dataset"],
        "architecture": run["model"],
        "experiment": run["experiment"],
        "seed": run["seed"],
        "derived_fold_seed": seed,
        "fold": fold.index,
        "held_out_sections": list(fold.held_out),
        "held_out_probabilities": destination.name,
        "held_out_probability_sha256": sha256_file(destination),
        "selected_checkpoint": str(selection.path.relative_to(root)),
        "selected_checkpoint_sha256": sha256_file(selection.path),
        "selected_epoch": selection.epoch,
        "checkpoint_score": selection.score,
        "checkpoint_threshold": selection.threshold,
        "completed_epochs": len(history),
        "score": scores,
        "complexity": {"trainable_parameters": trainable, "total_parameters": total},
        "timing": {
            "total_recorded_epoch_seconds": recorded_epoch_seconds(
                row["epoch_seconds"] for row in history
            ),
            "outer_validation_inference_seconds": inference_seconds,
        },
        "resources": resources,
    }
    save_json(root / "fold_summary.json", result)
    return result

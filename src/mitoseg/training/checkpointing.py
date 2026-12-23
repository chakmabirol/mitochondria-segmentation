"""Select EMA weights and resume at epoch boundaries (Sections 3.6 and 4.2)."""

import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import tensorflow as tf

from mitoseg.config import Settings
from mitoseg.training.ema import ExponentialMovingAverage


@dataclass(frozen=True)
class Selection:
    """The retained checkpoint, its inner-validation score and threshold."""

    epoch: int
    score: float
    threshold: float
    path: Path


class _State(tf.Module):
    def __init__(self, score_dtype: tf.DType) -> None:
        super().__init__(name="selection_state")
        self.completed_epochs = tf.Variable(0, dtype=tf.int64, trainable=False)
        self.best_epoch = tf.Variable(0, dtype=tf.int64, trainable=False)
        self.comparison_score = tf.Variable(
            -math.inf, dtype=score_dtype, trainable=False
        )
        self.best_score = tf.Variable(-math.inf, dtype=tf.float64, trainable=False)
        self.best_threshold = tf.Variable(0.0, dtype=tf.float64, trainable=False)
        self.early_best = tf.Variable(-math.inf, dtype=tf.float32, trainable=False)
        self.wait = tf.Variable(0, dtype=tf.int64, trainable=False)


class Checkpoints:
    """Store the selected EMA weights separately from recoverable training state."""

    def __init__(
        self,
        root: Path,
        model: tf.keras.Model,
        optimizer: tf.keras.optimizers.Optimizer,
        ema: ExponentialMovingAverage,
        training: Settings,
    ) -> None:
        self.root = root
        self.model = model
        self.ema = ema
        self.training = training
        # Benchmark selection stored its best IoU in float32. MitoEM used a Python float.
        precision = (
            tf.float64
            if training["checkpoint_score"] == "mean_section_iou"
            else tf.float32
        )
        self.state = _State(precision)
        optimizer.build(model.trainable_variables)
        self.recovery = tf.train.Checkpoint(
            model=model, optimizer=optimizer, ema=ema, state=self.state
        )
        self.manager = tf.train.CheckpointManager(
            self.recovery, str(root / "recovery"), max_to_keep=2
        )

    @property
    def completed_epochs(self) -> int:
        """Return the number of fully recorded epochs."""
        return int(self.state.completed_epochs.numpy())

    @property
    def stopped_early(self) -> bool:
        """Return whether the benchmark exhausted its full-validation patience."""
        early = self.training["early_stopping"]
        return early is not None and int(self.state.wait.numpy()) >= early["patience"]

    def should_check(self, epoch: int) -> bool:
        """Return whether to score the one-based epoch on the inner block."""
        checks = self.training["checkpoint_checks"]
        first, interval, last = (
            checks[key] for key in ("first_epochs", "interval", "last_epochs")
        )
        total = self.training["epochs"]
        early = self.training["early_stopping"]
        could_stop = (
            early is not None and int(self.state.wait.numpy()) + 1 >= early["patience"]
        )
        return bool(
            epoch == total
            or epoch <= first
            or epoch > total - last
            or (epoch > first and (epoch - first) % interval == 0)
            or could_stop
        )

    def _weights_path(self, epoch: int) -> Path:
        return self.root / "selected" / f"epoch_{epoch:04d}.weights.h5"

    def restore(self) -> int:
        """Restore model, optimizer, EMA and selection state from the latest epoch."""
        latest = self.manager.latest_checkpoint
        if latest:
            self.recovery.restore(latest).assert_consumed()
            if int(self.state.best_epoch.numpy()):
                self.selected()
        return self.completed_epochs

    def record_validation(self, epoch: int, score: float, threshold: float) -> bool:
        """Retain a higher inner score and advance patience only on a finite check."""
        if not math.isfinite(score) or not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "Checkpoint selection requires a finite score and valid threshold"
            )
        improved = score > float(self.state.comparison_score.numpy())
        if improved:
            path = self._weights_path(epoch)
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as staging:
                temporary = Path(staging) / path.name
                with self.ema.applied(self.model):
                    self.model.save_weights(temporary)
                temporary.replace(path)
            self.state.comparison_score.assign(score)
            self.state.best_score.assign(score)
            self.state.best_threshold.assign(threshold)
            self.state.best_epoch.assign(epoch)

        early = self.training["early_stopping"]
        if early is not None:
            best = float(self.state.early_best.numpy())
            if score > best + early["min_delta"]:
                self.state.early_best.assign(score)
                self.state.wait.assign(0)
            else:
                self.state.wait.assign_add(1)
        return improved

    def finish_epoch(self, epoch: int) -> None:
        """Save recovery state after training and any scheduled validation."""
        self.state.completed_epochs.assign(epoch)
        self.manager.save(checkpoint_number=epoch)

    def selected(self) -> Selection:
        """Return the retained weights and their calibration, requiring the saved file."""
        epoch = int(self.state.best_epoch.numpy())
        if epoch < 1:
            raise RuntimeError(
                "No EMA checkpoint has been selected on inner validation"
            )
        path = self._weights_path(epoch)
        if not path.is_file():
            raise FileNotFoundError(path)
        return Selection(
            epoch=epoch,
            score=float(self.state.best_score.numpy()),
            threshold=float(self.state.best_threshold.numpy()),
            path=path,
        )

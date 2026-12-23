"""Implement Equations (9)–(10) and the Adam configuration in Table 3."""

import math

import tensorflow as tf

from mitoseg.config import Settings


@tf.keras.utils.register_keras_serializable(package="mitoseg")
class WarmupCosineSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Use a linear warm-up and cosine decay indexed by zero-based optimizer steps."""

    def __init__(
        self, peak: float, minimum: float, warmup_steps: int, total_steps: int
    ) -> None:
        if not 0 < minimum <= peak or not 1 <= warmup_steps < total_steps:
            raise ValueError(
                "Expected positive learning rates and a warm-up shorter than training"
            )
        self.peak = float(peak)
        self.minimum = float(minimum)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)

    def __call__(self, step: tf.Tensor | int) -> tf.Tensor:
        """Return the learning rate used by this optimizer update."""
        step = tf.cast(step, tf.float32)
        warmup = tf.cast(self.warmup_steps, tf.float32)
        total = tf.cast(self.total_steps, tf.float32)
        warm_rate = self.peak * (step + 1.0) / warmup
        progress = tf.clip_by_value(
            (step - warmup) / tf.maximum(total - warmup, 1.0), 0.0, 1.0
        )
        decay = self.minimum + 0.5 * (self.peak - self.minimum) * (
            1.0 + tf.cos(math.pi * progress)
        )
        return tf.where(step < warmup, warm_rate, decay)

    def get_config(self) -> dict[str, float | int]:
        """Return settings needed to reconstruct the schedule."""
        return {
            "peak": self.peak,
            "minimum": self.minimum,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
        }


def make_optimizer(training: Settings) -> tf.keras.optimizers.Adam:
    """Construct Adam with the original per-gradient norm limit."""
    steps = training["steps_per_epoch"]
    learning_rate = WarmupCosineSchedule(
        peak=training["peak_lr"],
        minimum=training["minimum_lr"],
        warmup_steps=training["warmup_epochs"] * steps,
        total_steps=training["epochs"] * steps,
    )
    return tf.keras.optimizers.Adam(
        learning_rate=learning_rate, clipnorm=training["adam"]["clipnorm"]
    )

"""Track the trainable-weight exponential moving average in Equations (7)–(8)."""

from collections.abc import Iterator
from contextlib import contextmanager

import tensorflow as tf

from mitoseg.config import Settings


class ExponentialMovingAverage(tf.Module):
    """Initialize from model weights and update after each optimizer step."""

    def __init__(self, model: tf.keras.Model, decay: float) -> None:
        super().__init__(name="ema")
        if not model.trainable_weights or not 0.0 <= decay < 1.0:
            raise ValueError("EMA needs a built model and a decay in [0, 1)")
        self.decay = tf.constant(decay, dtype=tf.float32)
        self.shadow = [
            tf.Variable(
                tf.convert_to_tensor(weight), trainable=False, name=f"shadow_{index}"
            )
            for index, weight in enumerate(model.trainable_weights)
        ]

    def _weights(self, model: tf.keras.Model) -> list[tf.Variable]:
        weights = model.trainable_weights
        if len(weights) != len(self.shadow):
            raise ValueError("Trainable weight count differs from the EMA state")
        return weights

    @tf.function(reduce_retracing=True)
    def _update(self, weights: tuple[tf.Tensor, ...]) -> None:
        for shadow, value in zip(self.shadow, weights, strict=True):
            decay = tf.cast(self.decay, shadow.dtype)
            shadow.assign(decay * shadow + (1.0 - decay) * tf.cast(value, shadow.dtype))

    def update(self, model: tf.keras.Model) -> None:
        """Update the shadow weights using the model after one training batch."""
        weights = tuple(tf.convert_to_tensor(weight) for weight in self._weights(model))
        self._update(weights)

    @contextmanager
    def applied(self, model: tf.keras.Model) -> Iterator[None]:
        """Temporarily install EMA weights for selection, evaluation or export."""
        weights = self._weights(model)
        originals = [tf.identity(weight) for weight in weights]
        try:
            for weight, shadow in zip(weights, self.shadow, strict=True):
                weight.assign(tf.cast(shadow, weight.dtype))
            yield
        finally:
            for weight, original in zip(weights, originals, strict=True):
                weight.assign(original)


class EMAUpdate(tf.keras.callbacks.Callback):
    """Update the moving average after each batch in Keras model.fit."""

    def __init__(self, ema: ExponentialMovingAverage) -> None:
        super().__init__()
        self.ema = ema

    def on_train_batch_end(self, batch: int, logs: Settings | None = None) -> None:
        """Read weights after the optimizer update."""
        self.ema.update(self.model)

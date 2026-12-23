"""Implement the archived BCE, Dice and Tversky reductions in Section 3.5.

BCE averages over all valid pixels in the batch. Dice and Tversky each
average over patches with valid pixels. A wholly invalid batch has zero loss.
"""

from collections.abc import Callable

import tensorflow as tf

from mitoseg.config import Settings


def make_loss(settings: Settings) -> Callable[[tf.Tensor, tf.Tensor], tf.Tensor]:
    """Build the configured loss for logits and packed target and valid masks."""
    weights = settings["weights"]
    smooth = float(settings["smoothing"])
    alpha_fp, beta_fn = float(settings["tversky_fp"]), float(settings["tversky_fn"])
    if not weights or weights.keys() - {"bce", "dice", "tversky"}:
        raise ValueError("Expected weights for BCE, Dice or Tversky")

    def loss(masks: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
        axes = (1, 2, 3)
        valid = tf.cast(masks[..., 1:2] > 0.5, tf.float32)
        target = tf.cast(masks[..., :1], tf.float32) * valid
        logits = tf.cast(logits, tf.float32)
        total = tf.constant(0.0, tf.float32)

        if weights.get("bce"):
            pixel = tf.nn.sigmoid_cross_entropy_with_logits(
                labels=target, logits=logits
            )
            bce = tf.math.divide_no_nan(
                tf.reduce_sum(pixel * valid), tf.reduce_sum(valid)
            )
            total += weights["bce"] * bce

        if weights.get("dice") or weights.get("tversky"):
            probability = tf.math.sigmoid(logits) * valid
            intersection = tf.reduce_sum(target * probability, axis=axes)
            eligible = tf.cast(tf.reduce_sum(valid, axis=axes) > 0, tf.float32)
            patch_count = tf.reduce_sum(eligible)

            if weights.get("dice"):
                denominator = tf.reduce_sum(target + probability, axis=axes)
                dice = (2.0 * intersection + smooth) / (denominator + smooth)
                mean = tf.math.divide_no_nan(
                    tf.reduce_sum((1.0 - dice) * eligible), patch_count
                )
                total += weights["dice"] * mean

            if weights.get("tversky"):
                fp = tf.reduce_sum((1.0 - target) * probability * valid, axis=axes)
                fn = tf.reduce_sum(target * (1.0 - probability) * valid, axis=axes)
                denominator = intersection + alpha_fp * fp + beta_fn * fn + smooth
                tversky = (intersection + smooth) / denominator
                mean = tf.math.divide_no_nan(
                    tf.reduce_sum((1.0 - tversky) * eligible), patch_count
                )
                total += weights["tversky"] * mean

        return total

    return loss

"""Build the plain U-Net comparison in Section 3.7."""

import tensorflow as tf

from mitoseg.config import Settings
from mitoseg.models.blocks import conv_block, layers, semantic_logits, upsample


def build_unet(
    input_shape: tuple[int | None, int | None, int], config: Settings
) -> tf.keras.Model:
    """Use shared widths and one skip per level with plain convolution blocks."""
    network = config["network"]
    widths, norm = network["widths"], network["group_norm"]
    inputs = layers.Input(input_shape, name="image")
    value = inputs
    skips = []
    for level, width in enumerate(widths[:-1], 1):
        value = conv_block(value, width, norm, f"enc{level}", residual=False)
        skips.append(value)
        value = layers.MaxPool2D(name=f"pool{level}")(value)

    value = conv_block(value, widths[-1], norm, "bridge", residual=False)
    for i in reversed(range(len(skips))):
        skip, width, name = skips[i], widths[i], f"dec{i + 1}"
        value = upsample(value, skip, width, name)
        value = layers.Concatenate(name=f"{name}_concat")([value, skip])
        value = conv_block(value, width, norm, f"{name}_block", residual=False)
    return tf.keras.Model(inputs, semantic_logits(value, inputs, "unet"), name="unet")

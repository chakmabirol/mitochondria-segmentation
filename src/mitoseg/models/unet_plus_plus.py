"""Build the single-output U-Net++ comparison in Section 3.7."""

import tensorflow as tf

from mitoseg.config import Settings
from mitoseg.models.blocks import conv_block, layers, semantic_logits, upsample


def build_unet_plus_plus(
    input_shape: tuple[int | None, int | None, int], config: Settings
) -> tf.keras.Model:
    """Connect each decoder node to all earlier nodes at the same resolution."""
    network = config["network"]
    widths, norm = network["widths"], network["group_norm"]
    inputs = layers.Input(input_shape, name="image")
    nodes = {}
    value = inputs
    for level, width in enumerate(widths):
        if level:
            value = layers.MaxPool2D()(value)
        value = conv_block(value, width, norm, f"x{level}0", residual=False)
        nodes[level, 0] = value

    for column in range(1, len(widths)):
        for level in range(len(widths) - column):
            width, name = widths[level], f"x{level}{column}"
            skips = [nodes[level, previous] for previous in range(column)]
            deeper = nodes[level + 1, column - 1]
            up = upsample(deeper, skips[0], width, name)
            merged = layers.Concatenate(name=f"{name}_concat")([*skips, up])
            nodes[level, column] = conv_block(merged, width, norm, name, residual=False)

    logits = semantic_logits(nodes[0, len(widths) - 1], inputs, "unetpp")
    return tf.keras.Model(inputs, logits, name="unet_plus_plus")

"""Build the Residual U-Net and its optional modules (Sections 3.4 and 3.8)."""

import tensorflow as tf

from mitoseg.config import Settings
from mitoseg.data.context import repeat_center
from mitoseg.models.blocks import conv_block, layers, semantic_logits, upsample
from mitoseg.models.modules import SelectiveKernelAttention, aspp, attention_gate


@tf.keras.utils.register_keras_serializable(package="mitoseg")
class RepeatCenterChannels(layers.Layer):
    """Repeat the augmented central section at the entrance to the backbone."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """Copy the middle channel across the original channel dimension."""
        return repeat_center(inputs)


def build_residual_unet(
    input_shape: tuple[int | None, int | None, int], config: Settings
) -> tf.keras.Model:
    """Build a single-logit Residual U-Net from the resolved experiment settings."""
    run = config["run"]
    channels = 2 * run["k"] + 1
    if input_shape[-1] != channels:
        raise ValueError(f"Expected {channels} input channels for k = {run['k']}")
    network = config["network"]
    widths = network["widths"]
    norm = network["group_norm"]
    modules = set(run["modules"])
    if modules - {"sk", "aspp", "ag"}:
        raise ValueError("Unknown Residual U-Net module")
    inputs = layers.Input(input_shape, name="image")
    value = inputs
    skips = []
    for level, width in enumerate(widths[:-1], 1):
        value = conv_block(value, width, norm, f"enc{level}", residual=True)
        if "sk" in modules and level <= network["sk"]["stages"]:
            value = SelectiveKernelAttention(
                width,
                network["sk"]["kernels"],
                network["sk"]["reduction"],
                name=f"sk{level}",
            )(value)
        skips.append(value)
        value = layers.MaxPool2D(2, name=f"pool{level}")(value)

    value = conv_block(value, widths[-1], norm, "bridge", residual=True)
    if "aspp" in modules:
        value = aspp(value, widths[-1], network["aspp"])
    for i in reversed(range(len(skips))):
        skip, width, name = skips[i], widths[i], f"dec{i + 1}"
        value = upsample(value, skip, width, name)
        if "ag" in modules:
            skip = attention_gate(
                skip, value, network["ag"]["widths"][i], norm, f"{name}_attention"
            )
        value = layers.Concatenate(name=f"{name}_concat")([value, skip])
        value = conv_block(value, width, norm, f"{name}_block", residual=True)

    backbone = tf.keras.Model(
        inputs, semantic_logits(value, inputs, "resunet"), name="residual_unet"
    )
    if not run["repeated_center"]:
        return backbone
    repeated_input = layers.Input(input_shape, name="image")
    repeated = RepeatCenterChannels(name="repeat_center_channels")(repeated_input)
    logits = layers.Activation("linear", name="mask_logits")(backbone(repeated))
    return tf.keras.Model(repeated_input, logits, name="residual_center_repeat")

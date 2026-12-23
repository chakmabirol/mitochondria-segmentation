"""Build the DeepLabV3 comparison with a ResNet-50-style encoder (Section 3.7)."""

import tensorflow as tf

from mitoseg.config import Settings
from mitoseg.models.blocks import GroupNorm, ResizeLike, layers, semantic_logits


def _bottleneck(
    inputs: tf.Tensor,
    width: int,
    norm: Settings,
    name: str,
    *,
    stride: int,
    dilation: int,
) -> tf.Tensor:
    output_width = width * 4
    value = layers.Conv2D(
        width, 1, strides=stride, use_bias=False, name=f"{name}_conv1"
    )(inputs)
    value = layers.Activation("relu")(GroupNorm(**norm, name=f"{name}_norm1")(value))
    value = layers.Conv2D(
        width,
        3,
        padding="same",
        dilation_rate=dilation,
        use_bias=False,
        name=f"{name}_conv2",
    )(value)
    value = layers.Activation("relu")(GroupNorm(**norm, name=f"{name}_norm2")(value))
    value = layers.Conv2D(output_width, 1, use_bias=False, name=f"{name}_conv3")(value)
    value = GroupNorm(**norm, name=f"{name}_norm3")(value)
    shortcut = inputs
    if stride != 1 or inputs.shape[-1] != output_width:
        shortcut = layers.Conv2D(
            output_width, 1, strides=stride, use_bias=False, name=f"{name}_skip"
        )(shortcut)
        shortcut = GroupNorm(**norm, name=f"{name}_skip_norm")(shortcut)
    return layers.Activation("relu", name=f"{name}_out")(
        layers.Add()([value, shortcut])
    )


def _aspp(
    inputs: tf.Tensor, width: int, norm: Settings, options: Settings
) -> tf.Tensor:
    branches = []
    for i, (kernel, rate) in enumerate(
        [(1, 1), *((3, rate) for rate in options["rates"])]
    ):
        branch = layers.Conv2D(
            width,
            kernel,
            padding="same",
            dilation_rate=rate,
            use_bias=False,
            name=f"aspp_rate{rate}",
        )(inputs)
        branch = GroupNorm(**norm, name=f"aspp_norm{i}")(branch)
        branches.append(layers.Activation("relu")(branch))
    pooled = layers.GlobalAveragePooling2D(keepdims=True, name="aspp_pool")(inputs)
    pooled = layers.Conv2D(width, 1, use_bias=False, name="aspp_pool_conv")(pooled)
    pooled = GroupNorm(**norm, name="aspp_pool_norm")(pooled)
    pooled = layers.Activation("relu")(pooled)
    pooled = ResizeLike(name="aspp_pool_resize")([pooled, inputs])
    fused = layers.Concatenate(name="aspp_concat")([*branches, pooled])
    fused = layers.Conv2D(width, 1, use_bias=False, name="aspp_projection")(fused)
    fused = GroupNorm(**norm, name="aspp_projection_norm")(fused)
    fused = layers.Activation("relu")(fused)
    return layers.Dropout(options["dropout"], name="aspp_dropout")(fused)


def build_deeplabv3(
    input_shape: tuple[int | None, int | None, int], config: Settings
) -> tf.keras.Model:
    """Apply a 32-channel stem, four bottleneck stages and a five-branch ASPP head."""
    network = config["network"]
    widths, norm, options = (
        network["widths"],
        network["group_norm"],
        network["deeplabv3"],
    )
    inputs = layers.Input(input_shape, name="image")
    value = layers.Conv2D(
        widths[0], 7, strides=2, padding="same", use_bias=False, name="stem_conv"
    )(inputs)
    value = GroupNorm(**norm, name="stem_norm")(value)
    value = layers.Activation("relu")(value)
    value = layers.MaxPool2D(3, strides=2, padding="same")(value)

    strides, dilations = (1, 2, 2, 1), (1, 1, 1, 2)
    stages = zip(options["blocks"], widths[:-1], strides, dilations, strict=True)
    for stage, (blocks, width, stride, dilation) in enumerate(stages, 2):
        for block in range(blocks):
            value = _bottleneck(
                value,
                width,
                norm,
                f"res{stage}_{block + 1}",
                stride=stride if block == 0 else 1,
                dilation=dilation,
            )

    value = _aspp(value, widths[3], norm, options)
    logits = semantic_logits(value, inputs, "deeplabv3")
    return tf.keras.Model(inputs, logits, name="deeplabv3_resnet50")

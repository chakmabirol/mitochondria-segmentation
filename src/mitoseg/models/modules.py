"""Selective kernels, ASPP and attention gates from Section 3.8 and Figure 5."""

from collections.abc import Sequence
from typing import Any

import tensorflow as tf

from mitoseg.config import Settings
from mitoseg.models.blocks import GroupNorm, ResizeLike, layers


@tf.keras.utils.register_keras_serializable(package="mitoseg")
class SelectiveKernelAttention(layers.Layer):
    """Mix two convolution branches with a learned weight per branch and channel."""

    def __init__(
        self, filters: int, kernels: Sequence[int], reduction: int, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.filters = filters
        self.kernels = tuple(kernels)
        self.reduction = reduction

    def build(self, input_shape: tuple[int | None, ...]) -> None:
        """Create the two convolutions and the channel weighting layers."""
        self.conv_3 = layers.Conv2D(
            self.filters,
            self.kernels[0],
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
        )
        self.conv_5 = layers.Conv2D(
            self.filters,
            self.kernels[1],
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
        )
        self.pool = layers.GlobalAveragePooling2D()
        self.dense_1 = layers.Dense(
            self.filters // self.reduction, activation="relu", dtype="float32"
        )
        self.dense_2 = layers.Dense(self.filters * 2, dtype="float32")
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """Softmax over branches independently for each feature channel."""
        branch_3, branch_5 = self.conv_3(inputs), self.conv_5(inputs)
        descriptor = self.pool(branch_3 + branch_5)
        weights = self.dense_2(self.dense_1(descriptor))
        weights = tf.nn.softmax(tf.reshape(weights, (-1, 2, self.filters)), axis=1)
        w3 = tf.reshape(weights[:, 0, :], (-1, 1, 1, self.filters))
        w5 = tf.reshape(weights[:, 1, :], (-1, 1, 1, self.filters))
        return branch_3 * tf.cast(w3, inputs.dtype) + branch_5 * tf.cast(
            w5, inputs.dtype
        )

    def get_config(self) -> dict[str, Any]:
        """Serialize the branch widths, kernel sizes and reduction ratio."""
        return {
            **super().get_config(),
            "filters": self.filters,
            "kernels": self.kernels,
            "reduction": self.reduction,
        }


def aspp(inputs: tf.Tensor, filters: int, options: Settings) -> tf.Tensor:
    """Combine pointwise, dilated and global-pooling branches at the bottleneck."""
    width = options["filters"]
    conv = {"padding": "same", "use_bias": False, "kernel_initializer": "he_normal"}
    branches = [layers.Conv2D(width, 1, name="aspp_rate1", **conv)(inputs)]
    for rate in options["rates"]:
        branches.append(
            layers.Conv2D(
                width, 3, dilation_rate=rate, name=f"aspp_dilated_{rate}", **conv
            )(inputs)
        )
    pooled = layers.GlobalAveragePooling2D(name="aspp_global_pool")(inputs)
    pooled = layers.Reshape((1, 1, int(inputs.shape[-1])), name="aspp_global_reshape")(
        pooled
    )
    pooled = layers.Conv2D(width, 1, name="aspp_global_conv", **conv)(pooled)
    pooled = ResizeLike(name="aspp_global_resize")([pooled, inputs])
    fused = layers.Concatenate(name="aspp_concatenate")([*branches, pooled])
    return layers.Conv2D(filters, 1, name="aspp_fuse", **conv)(fused)


def attention_gate(
    skip: tf.Tensor, decoder: tf.Tensor, width: int, norm: Settings, name: str
) -> tf.Tensor:
    """Scale the skip tensor by a learned sigmoid map before concatenation."""
    theta = layers.Conv2D(
        width, 1, padding="same", use_bias=False, name=f"{name}_theta"
    )(skip)
    phi = layers.Conv2D(width, 1, padding="same", use_bias=False, name=f"{name}_phi")(
        decoder
    )
    gate = layers.Add(name=f"{name}_add")([theta, phi])
    gate = GroupNorm(**norm, name=f"{name}_norm")(gate)
    gate = layers.Activation("relu", name=f"{name}_relu")(gate)
    gate = layers.Conv2D(1, 1, padding="same", name=f"{name}_score")(gate)
    gate = layers.Activation("sigmoid", name=f"{name}_sigmoid")(gate)
    return layers.Multiply(name=f"{name}_multiply")([skip, gate])

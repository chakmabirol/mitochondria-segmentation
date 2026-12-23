"""Convolution, Group Normalization and resizing for Sections 3.4 and 3.7."""

from typing import Any

import tensorflow as tf

from mitoseg.config import Settings

layers = tf.keras.layers


@tf.keras.utils.register_keras_serializable(package="mitoseg")
class GroupNorm(layers.Layer):
    """Normalize each feature group independently within each image."""

    def __init__(self, groups: int, epsilon: float, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.groups = groups
        self.epsilon = epsilon

    def build(self, input_shape: tuple[int | None, ...]) -> None:
        """Create one scale and offset per channel."""
        self.channels = int(input_shape[-1])
        self.effective_groups = max(
            g
            for g in range(1, min(self.channels, self.groups) + 1)
            if self.channels % g == 0
        )
        self.gamma = self.add_weight(
            name="gamma", shape=(self.channels,), initializer="ones"
        )
        self.beta = self.add_weight(
            name="beta", shape=(self.channels,), initializer="zeros"
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """Compute group moments over spatial positions and channels."""
        values = tf.cast(inputs, tf.float32)
        shape = tf.shape(values)
        values = tf.reshape(
            values,
            [
                shape[0],
                shape[1],
                shape[2],
                self.effective_groups,
                self.channels // self.effective_groups,
            ],
        )
        mean, variance = tf.nn.moments(values, axes=(1, 2, 4), keepdims=True)
        values = (values - mean) * tf.math.rsqrt(variance + self.epsilon)
        values = tf.reshape(values, shape)
        return tf.cast(values * self.gamma + self.beta, inputs.dtype)

    def get_config(self) -> dict[str, Any]:
        """Serialize the group count and numerical tolerance."""
        return {**super().get_config(), "groups": self.groups, "epsilon": self.epsilon}


@tf.keras.utils.register_keras_serializable(package="mitoseg")
class ResizeLike(layers.Layer):
    """Bilinearly match the spatial dimensions of a reference tensor."""

    def call(self, inputs: list[tf.Tensor]) -> tf.Tensor:
        """Use the original TensorFlow bilinear interpolation."""
        value, reference = inputs
        return tf.image.resize(value, tf.shape(reference)[1:3], method="bilinear")


def conv_block(
    inputs: tf.Tensor, filters: int, norm: Settings, name: str, *, residual: bool
) -> tf.Tensor:
    """Apply two Conv–GroupNorm–Swish layers with the optional residual shortcut."""
    value = inputs
    for i in (1, 2):
        value = layers.Conv2D(
            filters,
            3,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
            name=f"{name}_conv{i}",
        )(value)
        value = GroupNorm(**norm, name=f"{name}_norm{i}")(value)
        value = layers.Activation("swish", name=f"{name}_act{i}")(value)
    if residual:
        shortcut = inputs
        if inputs.shape[-1] != filters:
            shortcut = layers.Conv2D(
                filters,
                1,
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
                name=f"{name}_projection",
            )(shortcut)
            shortcut = GroupNorm(**norm, name=f"{name}_projection_norm")(shortcut)
        value = layers.Add(name=f"{name}_add")([value, shortcut])
        value = layers.Activation("swish", name=f"{name}_residual_out")(value)
    return value


def upsample(value: tf.Tensor, skip: tf.Tensor, filters: int, name: str) -> tf.Tensor:
    """Resize to the skip dimensions and apply a 2 × 2 convolution."""
    value = ResizeLike(name=f"{name}_resize")([value, skip])
    return layers.Conv2D(
        filters, 2, padding="same", use_bias=False, name=f"{name}_upconv"
    )(value)


def semantic_logits(features: tf.Tensor, image: tf.Tensor, name: str) -> tf.Tensor:
    """Return a single float32 logit per input pixel."""
    features = ResizeLike(name=f"{name}_native_resize")([features, image])
    return layers.Conv2D(1, 1, padding="same", dtype="float32", name="mask_logits")(
        features
    )

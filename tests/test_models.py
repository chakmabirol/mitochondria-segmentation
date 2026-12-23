"""Check the Residual U-Net parameter counts and output shape from Section 3.4."""

from pathlib import Path

import pytest

from mitoseg.config import load_study
from mitoseg.reproducibility import reset_model

STUDY = load_study(Path(__file__).resolve().parents[1] / "configs")


@pytest.mark.parametrize(
    ("experiment", "channels", "count"),
    [
        ("k0", 1, 8_113_121),
        ("k3", 7, 8_115_041),
        ("repeated_center", 7, 8_115_041),
        ("sk", 7, 8_854_717),
        ("aspp", 7, 10_343_265),
        ("ag", 7, 8_202_805),
        ("sk_aspp", 7, 11_082_941),
        ("sk_ag", 7, 8_942_481),
        ("aspp_ag", 7, 10_431_029),
        ("sk_aspp_ag", 7, 11_170_705),
    ],
)
def test_residual_unet_count_and_shape(
    experiment: str, channels: int, count: int
) -> None:
    """Check the active graph, including its one-logit output on odd-sized inputs."""
    import tensorflow as tf

    from mitoseg.models.residual_unet import build_residual_unet

    cfg = STUDY.resolve(experiment, "lucchi")
    reset_model(cfg["run"]["seed"])
    model = build_residual_unet((None, None, channels), cfg)
    assert model.count_params() == count
    logits = model(tf.zeros((1, 33, 47, channels)), training=False)
    assert logits.shape == (1, 33, 47, 1)
    assert logits.dtype == tf.float32


@pytest.mark.parametrize(
    ("experiment", "count", "dropout"),
    [
        ("unet", 7_763_713, None),
        ("unet_plus_plus", 9_046_145, None),
        ("deeplabv3", 13_832_097, 0.1),
    ],
)
def test_comparison_model(experiment: str, count: int, dropout: float | None) -> None:
    """Verify the seven-section counts, dropout and single-output shapes."""
    import tensorflow as tf

    from mitoseg.models.deeplabv3 import build_deeplabv3
    from mitoseg.models.unet import build_unet
    from mitoseg.models.unet_plus_plus import build_unet_plus_plus

    builders = {
        "unet": build_unet,
        "unet_plus_plus": build_unet_plus_plus,
        "deeplabv3": build_deeplabv3,
    }
    cfg = STUDY.resolve(experiment, "lucchi")
    reset_model(cfg["run"]["seed"])
    model = builders[experiment]((None, None, 7), cfg)
    assert model.count_params() == count
    rates = [
        layer.rate
        for layer in model.layers
        if isinstance(layer, tf.keras.layers.Dropout)
    ]
    assert rates == ([] if dropout is None else [dropout])
    logits = model(tf.zeros((1, 33, 47, 7)), training=False)
    assert logits.shape == (1, 33, 47, 1)
    assert logits.dtype == tf.float32

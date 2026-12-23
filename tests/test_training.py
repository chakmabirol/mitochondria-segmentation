"""Check the schedule, EMA and epoch recovery in Sections 3.6 and 4.2."""

from pathlib import Path

import numpy as np
import pytest

from mitoseg.config import load_study

STUDY = load_study(Path(__file__).resolve().parents[1] / "configs")


def test_warmup_cosine_and_clipnorm() -> None:
    """Check the full scheduled step sequence against Equations (9)–(10)."""
    import tensorflow as tf

    from mitoseg.training.schedule import WarmupCosineSchedule, make_optimizer

    training = STUDY.base["training"]
    w = 5 * 250
    total = 100 * 250
    steps = np.arange(total + 2)
    fraction = np.clip((steps - w) / (total - w), 0.0, 1.0)
    values = np.where(
        steps < w,
        0.0002 * (steps + 1) / w,
        1e-6 + 0.5 * (0.0002 - 1e-6) * (1 + np.cos(np.pi * fraction)),
    )
    schedule = WarmupCosineSchedule(
        training["peak_lr"],
        training["minimum_lr"],
        training["warmup_epochs"] * training["steps_per_epoch"],
        training["epochs"] * training["steps_per_epoch"],
    )
    np.testing.assert_allclose(
        schedule(tf.constant(steps)), values, atol=3e-11, rtol=3e-6
    )
    optimizer = make_optimizer(training)
    assert optimizer.clipnorm == 1.0
    assert optimizer.global_clipnorm is None
    assert float(optimizer.learning_rate.numpy()) == float(schedule(0).numpy())
    restored = tf.keras.optimizers.schedules.deserialize(
        tf.keras.optimizers.schedules.serialize(schedule)
    )
    np.testing.assert_array_equal(schedule(steps), restored(steps))


def test_ema_after_batch_and_restore_on_error() -> None:
    """Check initialization, batch updates and scoped EMA evaluation."""
    import tensorflow as tf

    from mitoseg.training.ema import EMAUpdate, ExponentialMovingAverage

    model = tf.keras.Sequential(
        [
            tf.keras.Input((1,)),
            tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones"),
        ]
    )
    decay = STUDY.base["training"]["ema_decay"]
    assert decay == 0.999
    ema = ExponentialMovingAverage(model, decay)
    callback = EMAUpdate(ema)
    callback.set_model(model)
    weight = model.trainable_weights[0]
    expected = np.float32(1.0)
    factor = np.float32(decay)
    np.testing.assert_array_equal(ema.shadow[0], weight)
    for value in (3.0, 0.0, -1.0):
        weight.assign([[value]])
        callback.on_train_batch_end(0)
        expected = factor * expected + (np.float32(1) - factor) * np.float32(value)
        np.testing.assert_allclose(ema.shadow[0], [[expected]], rtol=1e-7)

    with pytest.raises(RuntimeError, match="interrupted"), ema.applied(model):
        np.testing.assert_array_equal(weight, ema.shadow[0])
        raise RuntimeError("interrupted")
    np.testing.assert_array_equal(weight, [[-1.0]])


def test_checkpoint_selection_and_epoch_recovery(tmp_path: Path) -> None:
    """Restore optimizer state, EMA, selected threshold and early-stopping patience."""
    import tensorflow as tf

    from mitoseg.training.checkpointing import Checkpoints
    from mitoseg.training.ema import ExponentialMovingAverage
    from mitoseg.training.schedule import make_optimizer

    training = STUDY.base["training"].copy()

    def setup() -> tuple[
        tf.keras.Model, tf.keras.optimizers.Adam, ExponentialMovingAverage, Checkpoints
    ]:
        model = tf.keras.Sequential(
            [
                tf.keras.Input((1,)),
                tf.keras.layers.Dense(1, kernel_initializer="ones"),
            ]
        )
        optimizer = make_optimizer(training)
        ema = ExponentialMovingAverage(model, training["ema_decay"])
        return (
            model,
            optimizer,
            ema,
            Checkpoints(tmp_path, model, optimizer, ema, training),
        )

    def step(model: tf.keras.Model, optimizer: tf.keras.optimizers.Optimizer) -> None:
        with tf.GradientTape() as tape:
            value = tf.reduce_sum(tf.square(model(tf.constant([[2.0]]))))
        optimizer.apply_gradients(
            zip(tape.gradient(value, model.trainable_weights), model.trainable_weights)
        )

    model, opt, ema, checkpoints = setup()
    assert [e for e in range(1, 101) if checkpoints.should_check(e)] == [
        *range(1, 11),
        *range(20, 91, 10),
        *range(91, 101),
    ]
    step(model, opt)
    ema.update(model)
    assert checkpoints.record_validation(1, 0.8, 0.13)
    assert not checkpoints.record_validation(2, 0.79, 0.5)
    checkpoints.finish_epoch(2)

    selected = checkpoints.selected()
    assert (selected.epoch, selected.score, selected.threshold) == (1, 0.8, 0.13)
    selected_model = tf.keras.models.clone_model(model)
    selected_model.load_weights(selected.path)
    for saved, average in zip(
        selected_model.trainable_weights, ema.shadow, strict=True
    ):
        np.testing.assert_array_equal(saved, average)

    fresh, new_opt, new_ema, recovery = setup()
    assert recovery.restore() == 2
    assert recovery.selected() == selected
    assert int(recovery.state.wait.numpy()) == 1
    step(model, opt)
    ema.update(model)
    step(fresh, new_opt)
    new_ema.update(fresh)
    for first, second in zip(
        [*model.weights, *opt.variables, *ema.shadow],
        [*fresh.weights, *new_opt.variables, *new_ema.shadow],
        strict=True,
    ):
        np.testing.assert_array_equal(first, second)

    recovery.state.wait.assign(training["early_stopping"]["patience"] - 1)
    assert recovery.should_check(23)
    assert not recovery.record_validation(23, 0.7, 0.5)
    assert recovery.stopped_early

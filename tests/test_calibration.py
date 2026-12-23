"""Test calibration sources and tie rules (Sections 4.3.2–4.3.3)."""

from pathlib import Path

import numpy as np
import pytest

from mitoseg.calibration.instance import calibrate_instances, candidates
from mitoseg.calibration.routes import CalibrationSource, Evaluation, calibration_route
from mitoseg.calibration.semantic import calibrate_semantic, select_threshold
from mitoseg.config import load_study
from mitoseg.inference.ensemble import average_probabilities
from mitoseg.inference.tta import predict_section

STUDY = load_study(Path(__file__).resolve().parents[1] / "configs")


def test_semantic_objective_and_ties() -> None:
    """An empty section contributes zero and equidistant ties use the lower threshold."""
    cfg = STUDY.base["semantic"]
    probability = np.array([[0.67, 0.58]], dtype=np.float32)
    target = np.array([[1, 0]])
    valid = np.ones_like(target)
    sections = [
        (probability, target, valid),
        (np.zeros_like(probability), np.zeros_like(target), valid),
    ]
    result = calibrate_semantic(sections, cfg)
    assert len(result.thresholds) == 161
    assert result.threshold == 0.58
    assert result.pooled_iou == 1.0
    assert result.mean_ious.max() == pytest.approx(0.5)
    assert select_threshold(np.array([0.235, 0.765]), np.ones(2), 0.5) == 0


def test_instance_grid() -> None:
    """The search has 192 candidates and favors smaller minimum size on ties."""
    cfg = STUDY.base["instance"]
    assert len(candidates(cfg)) == 192
    mask = np.zeros((32, 32), dtype=np.float32)
    mask[5:25, 5:25] = 1
    result = calibrate_instances([(mask, mask, np.ones_like(mask))], cfg)
    assert result.objective == 1.0
    assert (result.policy.threshold, result.policy.min_pixels) == (0.4, 0)
    assert result.policy.fill_holes


@pytest.mark.parametrize(
    ("evaluation", "semantic", "instance"),
    [
        ("benchmark_cv", "inner_validation", "inner_validation"),
        ("ablation", "inner_validation", None),
        ("custom_test_fold", "held_out_fold", "held_out_fold"),
        ("nnunet_test_fold", "inner_validation", "inner_validation"),
        ("benchmark_ensemble", "pooled_out_of_fold", "pooled_out_of_fold"),
        ("transfer_fold", "inner_validation", None),
        ("transfer_ensemble", "pooled_out_of_fold", None),
        ("mitoem_in_domain", "inner_validation", None),
    ],
)
def test_routes(evaluation: str, semantic: str, instance: str | None) -> None:
    """Check the development calibration set for every evaluation route."""
    route = calibration_route(Evaluation(evaluation))
    assert route.semantic == CalibrationSource(semantic)
    assert route.instance == (None if instance is None else CalibrationSource(instance))


def test_flip_logits_and_probability_ensemble() -> None:
    """Average aligned logits before sigmoid and average fold probabilities separately."""
    image = np.arange(45, dtype=np.float32).reshape(5, 9, 1) / 45
    settings = STUDY.base["inference"] | {"tile_size": 6, "stride": 3, "batch_size": 2}

    def predict(batch: np.ndarray) -> np.ndarray:
        bias = np.linspace(-2.0, 4.0, batch.shape[2], dtype=np.float32)
        return batch + bias[None, None, :, None]

    p = predict_section(predict, image, settings)
    assert p.shape == (5, 9)
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-(image[..., 0] + 1.0))), atol=2e-7)
    averaged = average_probabilities([p, p / 3, p / 3, p / 3, p / 3], expected_folds=5)
    np.testing.assert_allclose(averaged, p * (7 / 15), atol=1e-7)

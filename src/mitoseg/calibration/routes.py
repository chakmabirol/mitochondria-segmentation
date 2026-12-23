"""Map each reported evaluation to its calibration data (Section 4.3)."""

from dataclasses import dataclass
from enum import StrEnum


class CalibrationSource(StrEnum):
    """Development data supplying probabilities, labels and valid masks."""

    INNER = "inner_validation"
    HELD_OUT = "held_out_fold"
    OOF = "pooled_out_of_fold"


class Evaluation(StrEnum):
    """Evaluation routes used by the manuscript."""

    BENCHMARK_CV = "benchmark_cv"
    ABLATION = "ablation"
    CUSTOM_TEST_FOLD = "custom_test_fold"
    NNUNET_TEST_FOLD = "nnunet_test_fold"
    BENCHMARK_ENSEMBLE = "benchmark_ensemble"
    TRANSFER_FOLD = "transfer_fold"
    TRANSFER_ENSEMBLE = "transfer_ensemble"
    MITOEM_IN_DOMAIN = "mitoem_in_domain"


@dataclass(frozen=True)
class CalibrationRoute:
    """Semantic and instance calibration sources for one evaluation."""

    semantic: CalibrationSource
    instance: CalibrationSource | None


def calibration_route(evaluation: Evaluation) -> CalibrationRoute:
    """Identify the development split for selecting each scoring rule."""
    inner, outer, pooled = (
        CalibrationSource.INNER,
        CalibrationSource.HELD_OUT,
        CalibrationSource.OOF,
    )
    match evaluation:
        case Evaluation.BENCHMARK_CV | Evaluation.NNUNET_TEST_FOLD:
            return CalibrationRoute(inner, inner)
        case Evaluation.CUSTOM_TEST_FOLD:
            return CalibrationRoute(outer, outer)
        case Evaluation.BENCHMARK_ENSEMBLE:
            return CalibrationRoute(pooled, pooled)
        case (
            Evaluation.ABLATION | Evaluation.TRANSFER_FOLD | Evaluation.MITOEM_IN_DOMAIN
        ):
            return CalibrationRoute(inner, None)
        case Evaluation.TRANSFER_ENSEMBLE:
            return CalibrationRoute(pooled, None)
        case other:
            raise ValueError(f"Unknown evaluation route {other}")

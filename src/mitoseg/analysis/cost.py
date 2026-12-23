"""Reduce benchmark fold timing and memory records to the Table 9 units."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import fsum, isfinite


@dataclass(frozen=True)
class BenchmarkCost:
    """Five-fold cost measures with unrounded values."""

    total_parameters: int
    trainable_parameters: int
    fp32_weights_mib: float
    mean_training_minutes: float
    total_inference_seconds: float
    peak_process_rss_gib: float | None
    peak_tensorflow_vram_gib: float | None


def recorded_epoch_seconds(history: Iterable[float]) -> float:
    """Sum all recorded epoch durations, including validation and resumed epochs."""
    values = tuple(float(value) for value in history)
    if not values or any(not isfinite(value) or value < 0 for value in values):
        raise ValueError("Expected finite, nonnegative epoch durations")
    return fsum(values)


def _peak_gib(values: Iterable[int | float | None]) -> float | None:
    measured = [value for value in values if value is not None]
    if not measured:
        return None
    if any(not isfinite(value) or value < 0 for value in measured):
        raise ValueError("Expected finite, nonnegative memory measurements")
    return max(measured) / (1024**3)


def summarize_cost(
    folds: Mapping[int, dict], *, expected_folds: int = 5
) -> BenchmarkCost:
    """Summarize one dataset and architecture from matching fold summary records."""
    if expected_folds < 1 or set(folds) != set(range(expected_folds)):
        raise ValueError("Expected a complete set of distinct benchmark fold IDs")
    configurations = {(row["dataset"], row["architecture"]) for row in folds.values()}
    if len(configurations) != 1:
        raise ValueError("Cost records must use a single dataset and architecture")
    parameter_counts = set()
    epoch_times, inference_times, rss, vram = [], [], [], []
    for fold, row in sorted(folds.items()):
        if row["fold"] != fold:
            raise ValueError(f"Cost record fold differs from its key {fold}")
        complexity = row["complexity"]
        parameter_counts.add(
            (complexity["total_parameters"], complexity["trainable_parameters"])
        )
        timing = row["timing"]
        epoch_times.append(timing["total_recorded_epoch_seconds"])
        inference_times.append(timing["outer_validation_inference_seconds"])
        resources = row["resources"]
        rss.append(resources.get("peak_ram_bytes"))
        vram.append(resources.get("tensorflow_peak_gpu_vram_bytes"))
    if len(parameter_counts) != 1:
        raise ValueError("Parameter counts must agree across folds")
    total, trainable = parameter_counts.pop()
    return BenchmarkCost(
        total,
        trainable,
        4 * total / (1024**2),
        recorded_epoch_seconds(epoch_times) / (60 * expected_folds),
        recorded_epoch_seconds(inference_times),
        _peak_gib(rss),
        _peak_gib(vram),
    )

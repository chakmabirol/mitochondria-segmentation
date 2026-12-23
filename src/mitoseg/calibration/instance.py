"""Calibrate instance masks by pooled PQ and slice-mean AJI+ (Equation 15)."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product

from mitoseg.calibration.semantic import Section, threshold_grid
from mitoseg.config import Settings
from mitoseg.inference.postprocessing import (
    InstancePolicy,
    filter_instances,
    label_instances,
    reference_instances,
)
from mitoseg.metrics.instance import InstanceCounts, instance_counts, pool_instances


@dataclass(frozen=True)
class InstanceCalibration:
    """The selected policy and its development metrics."""

    policy: InstancePolicy
    objective: float
    metrics: dict[str, int | float]


def candidates(settings: Settings) -> tuple[InstancePolicy, ...]:
    """Enumerate the manuscript grid in the original order."""
    return tuple(
        InstancePolicy(
            float(threshold),
            minimum,
            opening,
            closing,
            settings["fill_holes"],
            settings["label_neighbors"],
            settings["morphology_neighbors"],
        )
        for threshold, minimum, opening, closing in product(
            threshold_grid(settings["thresholds"]),
            settings["min_pixels"],
            settings["opening"],
            settings["closing"],
        )
    )


def score_instances(
    sections: Sequence[Section], policy: InstancePolicy, match_iou: float
) -> tuple[list[InstanceCounts], dict[str, int | float]]:
    """Score aligned sections using a previously selected policy."""
    rows = [
        instance_counts(
            reference_instances(target, valid, policy.label_neighbors),
            label_instances(probability, valid, policy),
            match_iou=match_iou,
        )
        for probability, target, valid in sections
    ]
    return rows, pool_instances(rows)


def instance_objective(metrics: dict[str, int | float], weights: Settings) -> float:
    """Combine pooled PQ and slice-mean AJI+ with the fixed calibration weights."""
    return weights["pq"] * float(metrics["pq"]) + weights["aji_plus"] * float(
        metrics["slice_mean_aji_plus"]
    )


def select_instance(grid: Sequence[InstanceCalibration]) -> InstanceCalibration:
    """Prefer higher objective, then smaller minimum size, then original grid order."""
    if not grid:
        raise ValueError("Expected a nonempty instance calibration grid")
    return min(grid, key=lambda row: (-row.objective, row.policy.min_pixels))


def calibrate_instances(
    sections: Sequence[Section], settings: Settings
) -> InstanceCalibration:
    """Search every candidate, reusing unfiltered labels across size cutoffs."""
    if not sections:
        raise ValueError("Instance calibration needs at least one development section")
    references = [
        reference_instances(target, valid, settings["label_neighbors"])
        for _, target, valid in sections
    ]
    grid = candidates(settings)
    groups: dict[InstancePolicy, list[InstancePolicy]] = {}
    for policy in grid:
        groups.setdefault(replace(policy, min_pixels=0), []).append(policy)

    results = {}
    for unfiltered, members in groups.items():
        counts: list[list[InstanceCounts]] = [[] for _ in members]
        for (probability, _, valid), reference in zip(
            sections, references, strict=True
        ):
            labels = label_instances(probability, valid, unfiltered)
            for policy, rows in zip(members, counts, strict=True):
                prediction = filter_instances(labels, policy.min_pixels)
                rows.append(
                    instance_counts(
                        reference, prediction, match_iou=settings["match_iou"]
                    )
                )
        for policy, rows in zip(members, counts, strict=True):
            metrics = pool_instances(rows)
            value = instance_objective(metrics, settings["objective"])
            results[policy] = InstanceCalibration(policy, value, metrics)
    return select_instance([results[policy] for policy in grid])

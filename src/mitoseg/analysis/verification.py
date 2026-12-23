"""Verify archived reference metrics and benchmark partitions without retraining."""

import csv
from collections import Counter
from dataclasses import dataclass
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import mean

from mitoseg.analysis.statistics import summarize_scores
from mitoseg.config import Study
from mitoseg.data.splits import make_folds
from mitoseg.metrics.semantic import SemanticCounts


@dataclass(frozen=True)
class VerificationReport:
    """The number of checked records and the observed validation errors."""

    observations: int
    provenance: int
    manifest_rows: int
    literature_rows: int
    table_values: dict[str, int]
    errors: tuple[str, ...]


def _read(results: Path, name: str) -> list[dict[str, str]]:
    with (results / name).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Expected records in {name}")
    return rows


def _unique(
    rows: list[dict[str, str]], key: str, file: str
) -> dict[str, dict[str, str]]:
    index = {}
    for row in rows:
        identifier = row[key]
        if not identifier or identifier in index:
            raise ValueError(f"Missing or duplicate {key} in {file}: {identifier!r}")
        index[identifier] = row
    return index


def _fraction(value: float) -> bool:
    return isfinite(value) and 0 <= value <= 1


def _check_observation(row: dict[str, str]) -> None:
    decimals = ("dice", "iou", "raw_dice", "raw_iou", "pq", "sq", "rq", "aji_plus")
    if any(row[m] and not _fraction(float(row[m])) for m in decimals):
        raise ValueError("Expected fractional overlap and instance scores")
    pixels = [row[f"pixel_{m}"] for m in ("tp", "fp", "fn", "tn")]
    if any(pixels):
        counts = SemanticCounts(*(int(value) for value in pixels))
        if min(counts.tp, counts.fp, counts.fn, counts.tn) < 0:
            raise ValueError("Pixel counts must be nonnegative")
        for metric in ("dice", "iou"):
            if not isclose(
                getattr(counts, metric), float(row[metric]), abs_tol=2e-12, rel_tol=0
            ):
                raise ValueError(f"{metric} differs from its pixel counts")
    if all(row[m] for m in ("pq", "sq", "rq")):
        if not isclose(
            float(row["sq"]) * float(row["rq"]),
            float(row["pq"]),
            abs_tol=2e-12,
            rel_tol=0,
        ):
            raise ValueError("PQ differs from the product of SQ and RQ")


def _calculate(operation: str, values: list[float]) -> float:
    if not values or not all(map(isfinite, values)):
        raise ValueError("Operations require finite, nonempty operands")
    match operation:
        case "value" if len(values) == 1:
            return values[0]
        case "mean":
            return mean(values)
        case "sample_sd":
            return summarize_scores(values).sample_sd
        case "range":
            return summarize_scores(values).range
        case "difference" if len(values) == 2:
            return values[0] - values[1]
        case "paired_mean_difference":
            return mean(a - b for a, b in zip(values[::2], values[1::2], strict=True))
        case "sum":
            return fsum(values)
        case "maximum":
            return max(values)
    raise ValueError(f"Invalid operation or operands: {operation}")


def _results_row(row: dict[str, str], observations: dict[str, dict[str, str]]) -> float:
    values = []
    for operand in row["operands"].split():
        identifier, field = operand.split(".")
        values.append(float(observations[identifier][field]))
    scale = float(row["scale"])
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite positive display scale")
    value = scale * _calculate(row["operation"], values)
    if not isclose(value, float(row["value"]), abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError(
            f"Recomputed {value:.12g} differs from reference {row['value']}"
        )
    if round(value, int(row["display_decimals"])) != float(row["manuscript_value"]):
        raise ValueError(
            f"Recomputed {value:.12g} differs from displayed {row['manuscript_value']}"
        )
    return value


def _partition_rows(study: Study) -> set[tuple[str, int, int, str]]:
    expected = set()
    for dataset in study.experiments["benchmarks"]:
        for fold in make_folds(
            study.datasets[dataset]["train_shape"][0], study.base["splits"]
        ):
            for role in (
                "training",
                "inner_validation",
                "held_out",
                "outer_embargo",
                "inner_embargo",
            ):
                expected.update(
                    (dataset, fold.index, z, role) for z in getattr(fold, role)
                )
    return expected


def verify_reference(results: Path, study: Study) -> VerificationReport:
    """Check identities, count-derived scores, arithmetic and saved partitions."""
    observations = _unique(
        _read(results, "reference_fold_metrics.csv"), "record_id", "observations"
    )
    provenance = _unique(
        _read(results, "run_provenance.csv"), "record_id", "provenance"
    )
    summaries = _unique(
        _read(results, "reference_summary_metrics.csv"), "result_id", "summaries"
    )
    manifest = _read(results, "fold_manifests.csv")
    literature = _read(results, "literature_comparisons.csv")
    errors = []
    if observations.keys() != provenance.keys():
        errors.append("Observation and provenance IDs differ")
    for identifier, row in observations.items():
        try:
            _check_observation(row)
            source = provenance[identifier]
            keys = (
                "dataset",
                "experiment",
                "seed",
                "evaluation",
                "fold",
                "target_dataset",
            )
            if any(source[key] != row[key] for key in keys):
                raise ValueError(
                    "Observation and provenance describe different experiments"
                )
            if not source["archive"] or not source["archive_member"]:
                raise ValueError("Missing archive locator")
        except (KeyError, ValueError) as error:
            errors.append(f"{identifier} {error}")

    checked = Counter()
    for identifier, row in summaries.items():
        try:
            _results_row(row, observations)
        except (KeyError, ValueError) as error:
            errors.append(f"{identifier} Table {row.get('table')} {error}")
        else:
            checked[row["table"]] += 1

    actual = {
        (r["dataset"], int(r["fold"]), int(r["section"]), r["role"]) for r in manifest
    }
    expected = _partition_rows(study)
    if len(actual) != len(manifest) or actual != expected:
        errors.append(
            f"Fold manifest differs from the configured split "
            f"({len(expected - actual)} missing, {len(actual - expected)} unexpected, "
            f"{len(manifest) - len(actual)} duplicate rows)"
        )

    for row in literature:
        if row["study"] == "This study":
            identifier = (
                row["notes"].removeprefix("Reference observation ").removesuffix(".")
            )
            try:
                evidence = observations[identifier]
                for metric, field in (
                    ("dice", "dice_or_f1_percent"),
                    ("iou", "iou_percent"),
                    ("pq", "pq_percent"),
                ):
                    display = row[field]
                    if display and round(
                        100 * float(evidence[metric]), len(display.partition(".")[2])
                    ) != float(display):
                        raise ValueError(
                            f"{metric} differs from the linked observation"
                        )
            except (KeyError, ValueError) as error:
                errors.append(f"Table 14 row {row['manuscript_row']} {error}")
        elif not row["doi_or_url"]:
            errors.append(
                f"Table 14 row {row['manuscript_row']} has no literature link"
            )
    return VerificationReport(
        len(observations),
        len(provenance),
        len(manifest),
        len(literature),
        dict(checked),
        tuple(errors),
    )

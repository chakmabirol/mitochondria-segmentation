"""Summarize matched fold and seed scores at their original precision."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import mean, stdev

from scipy.stats import t


@dataclass(frozen=True)
class ScoreSummary:
    """Arithmetic mean, sample standard deviation and range in input units."""

    count: int
    mean: float
    sample_sd: float
    range: float


@dataclass(frozen=True)
class PairedDifference:
    """Equal-fold differences, direction counts and a descriptive t interval."""

    differences_pp: dict[int, float]
    mean_pp: float
    sample_sd_pp: float
    higher: int
    lower: int
    tied: int
    interval_pp: tuple[float, float]


def summarize_scores(scores: Iterable[float]) -> ScoreSummary:
    """Summarize at least two finite scores without rounding intermediate values."""
    values = tuple(float(score) for score in scores)
    if len(values) < 2 or not all(map(isfinite, values)):
        raise ValueError("Sample summaries require at least two finite scores")
    return ScoreSummary(
        len(values), mean(values), stdev(values), max(values) - min(values)
    )


def difference_pp(score: float, baseline: float) -> float:
    """Subtract fractional scores before converting the difference to points."""
    return 100.0 * (score - baseline)


def paired_fold_difference(
    scores: Mapping[int, float],
    baselines: Mapping[int, float],
    confidence: float = 0.95,
) -> PairedDifference:
    """Use one difference per matched fold and a descriptive Student t interval."""
    if scores.keys() != baselines.keys():
        raise ValueError("Paired scores must have identical fold IDs")
    if not 0.0 < confidence < 1.0:
        raise ValueError("Confidence must be between zero and one")
    changes = {
        fold: difference_pp(scores[fold], baselines[fold]) for fold in sorted(scores)
    }
    summary = summarize_scores(changes.values())
    half_width = (
        float(t.ppf((1.0 + confidence) / 2.0, df=summary.count - 1))
        * summary.sample_sd
        / sqrt(summary.count)
    )
    return PairedDifference(
        changes,
        summary.mean,
        summary.sample_sd,
        sum(value > 0 for value in changes.values()),
        sum(value < 0 for value in changes.values()),
        sum(value == 0 for value in changes.values()),
        (summary.mean - half_width, summary.mean + half_width),
    )

"""Check the benchmark partitions and the three-section embargo in Section 4.1."""

from itertools import combinations
from pathlib import Path

import pytest

from mitoseg.config import load_study
from mitoseg.data.context import context_indices
from mitoseg.data.splits import Fold, make_folds

STUDY = load_study(Path(__file__).resolve().parents[1] / "configs")
SPLITS = STUDY.base["splits"]


@pytest.fixture(params=STUDY.experiments["benchmarks"])
def benchmark(request: pytest.FixtureRequest) -> tuple[int, tuple[Fold, ...]]:
    """Build the folds from each training stack in Table 2."""
    size = STUDY.datasets[request.param]["train_shape"][0]
    return size, make_folds(size, SPLITS)


def test_five_contiguous_folds(benchmark: tuple[int, tuple[Fold, ...]]) -> None:
    """Every center must be held out once in stack order."""
    size, folds = benchmark
    assert len(folds) == 5
    assert [z for fold in folds for z in fold.held_out] == list(range(size))
    assert all(len(fold.held_out) == size // 5 for fold in folds)
    for fold in folds:
        groups = (
            fold.training,
            fold.inner_validation,
            fold.held_out,
            fold.outer_embargo,
            fold.inner_embargo,
        )
        assert sorted(z for group in groups for z in group) == list(range(size))


def test_embargo(benchmark: tuple[int, tuple[Fold, ...]]) -> None:
    """Omit six eligible centers per available side and prevent raw image overlap."""
    size, folds = benchmark
    radius = SPLITS["embargo_radius"]
    assert radius == 3
    for fold in folds:
        remaining = set(range(size))
        for block, omitted in (
            (fold.held_out, fold.outer_embargo),
            (fold.inner_validation, fold.inner_embargo),
        ):
            remaining.difference_update(block)
            expected = {z for z in remaining if min(abs(z - b) for b in block) <= 6}
            assert set(omitted) == expected
            remaining.difference_update(omitted)
        assert sorted(remaining) == list(fold.training)
        groups = (fold.training, fold.inner_validation, fold.held_out)
        support = [
            {i for z in group for i in context_indices(z, radius, size)}
            for group in groups
        ]
        assert all(a.isdisjoint(b) for a, b in combinations(support, 2))


def test_inner_validation(benchmark: tuple[int, tuple[Fold, ...]]) -> None:
    """Check the rounded 10% block and the original seeded start positions."""
    size, folds = benchmark
    starts = {165: (101, 120, 127, 3, 110), 85: (54, 63, 67, 1, 55)}
    for fold in folds:
        eligible = size - len(fold.held_out) - len(fold.outer_embargo)
        start = starts[size][fold.index]
        assert fold.inner_validation == tuple(
            range(start, start + round(eligible * 0.10))
        )
    assert make_folds(size, SPLITS) == folds


def test_splits_shared_across_inputs_and_seeds() -> None:
    """Varying context or training seed must leave inner and outer blocks fixed."""
    for dataset in STUDY.experiments["sources"]:
        size = STUDY.datasets[dataset]["train_shape"][0]
        expected = make_folds(size, SPLITS)
        for name in ("k0", "k1", "k2", "k3", "repeated_center"):
            cfg = STUDY.resolve(name, dataset)
            assert make_folds(size, cfg["splits"]) == expected
        for seed in STUDY.base["seeds"]["additional"]:
            cfg = STUDY.resolve("k3", dataset, seed=seed)
            assert make_folds(size, cfg["splits"]) == expected

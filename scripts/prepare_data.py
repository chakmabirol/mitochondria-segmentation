"""Prepare a benchmark split and record training folds (Sections 3.1–3.2 and 4.1)."""

import argparse
import csv
from pathlib import Path

from mitoseg.config import CONFIGS, load_study
from mitoseg.data.datasets import prepare_split
from mitoseg.data.splits import Fold, make_folds


def _write_folds(path: Path, dataset: str, folds: tuple[Fold, ...]) -> None:
    roles = (
        "training",
        "inner_validation",
        "held_out",
        "outer_embargo",
        "inner_embargo",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "fold", "section", "role"))
        for fold in folds:
            rows = [(z, role) for role in roles for z in getattr(fold, role)]
            for z, role in sorted(rows):
                writer.writerow((dataset, fold.index, z, role))


def main() -> None:
    """Prepare only the requested split. Test sections never enter the fold manifest."""
    study = load_study(CONFIGS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", required=True, choices=study.experiments["benchmarks"]
    )
    parser.add_argument("--split", choices=("train", "test"), default="train")
    args = parser.parse_args()
    archive = prepare_split(study, args.dataset, args.split)
    print(f"Prepared {args.dataset}/{archive.name}")
    if args.split == "train":
        count = study.datasets[args.dataset]["train_shape"][0]
        folds = make_folds(count, study.base["splits"])
        manifest = archive.with_name("folds.csv")
        _write_folds(manifest, args.dataset, folds)
        print(f"Saved {len(folds)} folds in {args.dataset}/{manifest.name}")


if __name__ == "__main__":
    main()

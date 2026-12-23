"""Train the custom benchmark models on the manuscript's nested folds."""

import argparse

from mitoseg.artifacts import save_json, sha256_file
from mitoseg.config import CONFIGS, Settings, Study, load_study
from mitoseg.data.datasets import Volume, load_prepared
from mitoseg.reproducibility import configure_tensorflow


def train_cv(
    study: Study,
    config: Settings,
    volume: Volume | None = None,
    train_digest: str | None = None,
) -> dict[int, Settings]:
    """Run the selected folds and pool cross-validation counts for a complete run."""
    from mitoseg.data.splits import make_folds
    from mitoseg.training.trainer import (
        experiment_root,
        fold_root,
        summarize_sections,
        train_fold,
    )

    run = config["run"]
    if run["group"] not in ("benchmark", "ablation") or run["model"] == "nnunet":
        raise ValueError("Expected a custom benchmark or ablation configuration")
    dataset = run["dataset"]
    if volume is None:
        volume = load_prepared(study, dataset, "train")
    if train_digest is None:
        train_digest = sha256_file(
            study.paths["outputs"] / "prepared" / dataset / "train.npz"
        )
    all_folds = make_folds(len(volume.images), config["splits"])
    results = {}
    for index in run["folds"]:
        result = train_fold(
            volume,
            all_folds[index],
            config,
            fold_root(study, config, index),
            train_digest,
        )
        results[index] = result
        print(
            f"{dataset}/{run['experiment']} seed {run['seed']} fold {index}: "
            f"Dice {result['score']['semantic']['dice']:.6f}",
            flush=True,
        )

    if set(results) == set(range(len(all_folds))):
        root = experiment_root(study, config)
        summary = summarize_sections(
            [row for fold in results.values() for row in fold["score"]["sections"]]
        )
        save_json(root / "cross_validation.json", summary)
    return results


def main() -> None:
    """Configure TensorFlow before importing any training code."""
    study = load_study(CONFIGS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", required=True, choices=study.experiments["benchmarks"]
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=[name for name in study.experiments["benchmark"] if name != "nnunet"],
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fold", type=int)
    args = parser.parse_args()
    try:
        config = study.resolve(
            args.experiment, args.dataset, fold=args.fold, seed=args.seed
        )
    except ValueError as error:
        parser.error(str(error))
    configure_tensorflow(config["run"]["seed"], config["seeds"]["cublas_workspace"])
    train_cv(study, config)


if __name__ == "__main__":
    main()

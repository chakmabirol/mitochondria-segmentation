"""Run the three-seed, five-fold Residual U-Net comparisons on Lucchi and Kasthuri."""

import argparse
from dataclasses import asdict

from evaluate_test import evaluate_test
from mitoseg.analysis.statistics import summarize_scores
from mitoseg.artifacts import save_json, sha256_file
from mitoseg.config import CONFIGS, Study, load_study
from mitoseg.data.datasets import load_prepared
from mitoseg.reproducibility import configure_tensorflow
from train_cv import train_cv


def _metrics(score: dict) -> dict[str, float]:
    return {
        "dice": score["semantic"]["dice"],
        "iou": score["semantic"]["iou"],
        "pq": score["instance"]["pq"],
        "aji_plus": score["instance"]["slice_mean_aji_plus"],
    }


def run_seeds(study: Study, datasets: list[str]) -> None:
    """Evaluate each seed on the same five held-out folds and on the official test."""
    seed_cfg = study.base["seeds"]
    seeds = [seed_cfg["reference"], *seed_cfg["additional"]]
    for dataset in datasets:
        development = load_prepared(study, dataset, "train")
        test = load_prepared(study, dataset, "test")
        digest = sha256_file(
            study.paths["outputs"] / "prepared" / dataset / "train.npz"
        )
        summaries = {"cross_validation": {}, "official_test": {}}
        fold_zero = {"cross_validation": {}, "official_test": {}}
        for seed in seeds:
            config = study.resolve("k3", dataset, seed=seed)
            fits = train_cv(study, config, development, digest)
            testing = evaluate_test(
                study,
                config,
                development=development,
                test=test,
                train_digest=digest,
                ensemble=False,
            )
            split_scores = {
                "cross_validation": {
                    index: fit["score"] for index, fit in fits.items()
                },
                "official_test": testing["folds"],
            }
            for split, scores in split_scores.items():
                rows = {index: _metrics(score) for index, score in scores.items()}
                fold_zero[split][seed] = rows[0]
                summaries[split][seed] = {
                    name: asdict(summarize_scores(row[name] for row in rows.values()))
                    for name in rows[0]
                }
        fold_zero_summary = {
            split: {
                name: asdict(summarize_scores(values[name] for values in rows.values()))
                for name in rows[seeds[0]]
            }
            for split, rows in fold_zero.items()
        }
        save_json(
            study.paths["outputs"] / "seeds" / dataset / "summary.json",
            {
                "score_unit": "fraction",
                "by_seed": summaries,
                "fold_zero": fold_zero,
                "fold_zero_summary": fold_zero_summary,
            },
        )


def main() -> None:
    """Run both source benchmarks by default."""
    study = load_study(CONFIGS)
    parser = argparse.ArgumentParser(description=__doc__)
    sources = study.experiments["sources"]
    parser.add_argument("--dataset", choices=sources)
    args = parser.parse_args()
    seeds = study.base["seeds"]
    configure_tensorflow(seeds["reference"], seeds["cublas_workspace"])
    run_seeds(study, [args.dataset] if args.dataset else sources)


if __name__ == "__main__":
    main()

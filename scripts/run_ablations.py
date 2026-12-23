"""Run the 18 reported fold-zero augmentations, losses and module variants."""

import argparse

from mitoseg.analysis.statistics import difference_pp
from mitoseg.artifacts import save_json, sha256_file
from mitoseg.config import CONFIGS, Study, load_study
from mitoseg.data.datasets import load_prepared
from mitoseg.reproducibility import configure_tensorflow
from train_cv import train_cv


def run_ablations(study: Study, datasets: list[str], variants: list[str]) -> None:
    """Compare cleaned held-out Dice and IoU with the matched reference fold."""
    from mitoseg.training.trainer import experiment_root

    index = study.experiments["ablation_fold"]
    for dataset in datasets:
        volume = load_prepared(study, dataset, "train")
        digest = sha256_file(
            study.paths["outputs"] / "prepared" / dataset / "train.npz"
        )
        reference = study.resolve("k3", dataset, fold=index)
        result = train_cv(study, reference, volume, digest)
        baseline = result[index]["score"]["semantic"]
        for variant in variants:
            config = study.resolve(variant, dataset, fold=index)
            result = train_cv(study, config, volume, digest)
            semantic = result[index]["score"]["semantic"]
            comparison = {
                "fold": index,
                "seed": config["run"]["seed"],
                "reference": reference["run"]["experiment"],
                "variant": variant,
            }
            for metric in ("dice", "iou"):
                comparison[metric] = semantic[metric]
                comparison[f"reference_{metric}"] = baseline[metric]
                comparison[f"delta_{metric}_pp"] = difference_pp(
                    semantic[metric], baseline[metric]
                )
            save_json(experiment_root(study, config) / "comparison.json", comparison)


def main() -> None:
    """Run every approved variant unless one or more variants are specified."""
    study = load_study(CONFIGS)
    parser = argparse.ArgumentParser(description=__doc__)
    sources = study.experiments["sources"]
    variants = list(study.experiments["ablation"])
    parser.add_argument("--dataset", choices=sources)
    parser.add_argument("--variant", choices=variants, action="append")
    args = parser.parse_args()
    seeds = study.base["seeds"]
    configure_tensorflow(seeds["reference"], seeds["cublas_workspace"])
    run_ablations(
        study, [args.dataset] if args.dataset else sources, args.variant or variants
    )


if __name__ == "__main__":
    main()

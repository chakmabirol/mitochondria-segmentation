"""Run the native nnU-Net 2D reference on a benchmark dataset."""

import argparse

from mitoseg.config import CONFIGS, load_study
from mitoseg.nnunet.adapter import run_nnunet


def main() -> None:
    """Use the separately configured PyTorch interpreter for the native fold jobs."""
    study = load_study(CONFIGS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", required=True, choices=study.experiments["benchmarks"]
    )
    parser.add_argument("--fold", type=int)
    parser.add_argument("--stage", default="both", choices=("cv", "test", "both"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    try:
        config = study.resolve("nnunet", args.dataset, fold=args.fold)
    except ValueError as error:
        parser.error(str(error))
    result = run_nnunet(study, config, stage=args.stage, device=args.device)
    for index, score in result["folds"].items():
        print(
            f"{args.dataset} nnU-Net fold {index}: CV Dice {score['semantic']['dice']:.6f}"
        )
    if args.stage != "cv" and "ensemble" in result["official_test"]:
        score = result["official_test"]["ensemble"]["semantic"]
        print(f"{args.dataset} nnU-Net test ensemble Dice {score['dice']:.6f}")


if __name__ == "__main__":
    main()

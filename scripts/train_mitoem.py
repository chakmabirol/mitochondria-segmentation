"""Train and evaluate the single- or seven-section in-domain MitoEM model."""

import argparse

from mitoseg.config import CONFIGS, load_study
from mitoseg.reproducibility import configure_tensorflow


def main() -> None:
    """Use one archived dataset, context setting and training seed."""
    study = load_study(CONFIGS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", required=True, choices=study.experiments["targets"]
    )
    parser.add_argument(
        "--experiment", required=True, choices=study.experiments["mitoem"]
    )
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        config = study.resolve(args.experiment, args.dataset, seed=args.seed)
    except ValueError as error:
        parser.error(str(error))
    configure_tensorflow(config["run"]["seed"], config["seeds"]["cublas_workspace"])

    from mitoseg.mitoem.training import train_mitoem

    result = train_mitoem(study, config)
    score = result["validation"]["semantic"]
    print(f"{args.dataset} validation Dice {score['dice']:.6f}, IoU {score['iou']:.6f}")


if __name__ == "__main__":
    main()

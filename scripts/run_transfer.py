"""Evaluate a frozen Lucchi or Kasthuri model family on MitoEM."""

import argparse
from pathlib import Path

from mitoseg.config import CONFIGS, load_study
from mitoseg.reproducibility import configure_tensorflow


def main() -> None:
    """Select a benchmark output or supply a complete frozen source run."""
    study = load_study(CONFIGS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=study.experiments["sources"])
    parser.add_argument("--target", required=True, choices=study.experiments["targets"])
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--experiment", choices=study.experiments["transfer"])
    selection.add_argument("--source-run", type=Path)
    args = parser.parse_args()
    seed = study.base["seeds"]["reference"]
    configure_tensorflow(seed, study.base["seeds"]["cublas_workspace"])

    from mitoseg.mitoem.transfer import run_transfer
    from mitoseg.training.trainer import experiment_root

    source_root = args.source_run
    if source_root is None:
        transfer = study.resolve(args.experiment, args.source, seed=seed)
        benchmark = f"k{transfer['run']['k']}"
        source_root = experiment_root(
            study, study.resolve(benchmark, args.source, seed=seed)
        )
    result = run_transfer(study, args.source, args.target, source_root)
    score = result["ensemble"]["semantic"]
    print(
        f"{args.source} to {args.target}, k={result['source_plan']['source_k']}, "
        f"ensemble Dice {score['dice']:.6f}, IoU {score['iou']:.6f}"
    )


if __name__ == "__main__":
    main()

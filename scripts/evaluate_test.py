"""Score custom benchmark fold models and the official-test ensemble."""

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from mitoseg.artifacts import save_json, sha256_file
from mitoseg.config import CONFIGS, Settings, Study, load_study
from mitoseg.data.datasets import Volume, load_prepared
from mitoseg.reproducibility import configure_tensorflow


def evaluate_test(
    study: Study,
    config: Settings,
    *,
    development: Volume | None = None,
    test: Volume | None = None,
    train_digest: str | None = None,
    ensemble: bool = True,
) -> dict:
    """Calibrate custom fold models on their held-out folds before scoring test data."""
    from mitoseg.calibration.instance import InstanceCalibration, calibrate_instances
    from mitoseg.calibration.routes import Evaluation, calibration_route
    from mitoseg.calibration.semantic import SemanticCalibration, calibrate_semantic
    from mitoseg.data.splits import make_folds
    from mitoseg.inference.ensemble import average_probabilities
    from mitoseg.training.trainer import (
        aligned_sections,
        build_model,
        experiment_root,
        fold_root,
        load_fold_result,
        predict_volume,
        score_sections,
    )

    run = config["run"]
    if run["group"] != "benchmark" or run["model"] == "nnunet":
        raise ValueError("Expected a custom benchmark experiment")
    dataset = run["dataset"]
    if development is None:
        development = load_prepared(study, dataset, "train")
    if train_digest is None:
        train_digest = sha256_file(
            study.paths["outputs"] / "prepared" / dataset / "train.npz"
        )
    folds = make_folds(len(development.images), config["splits"])
    selected = run["folds"]
    if ensemble and set(selected) != set(range(len(folds))):
        raise ValueError("The test ensemble requires all benchmark folds")

    fold_rules: dict[int, tuple[SemanticCalibration, InstanceCalibration]] = {}
    fold_models: dict[int, tuple[Path, Settings]] = {}
    oof_sections = {}
    for index in selected:
        fold = folds[index]
        folder = fold_root(study, config, index)
        trained = load_fold_result(folder, config, fold, train_digest)
        if tuple(trained["held_out_sections"]) != fold.held_out:
            raise ValueError(f"Unexpected held-out section order in {folder}")
        artifact = folder / trained["held_out_probabilities"]
        if sha256_file(artifact) != trained["held_out_probability_sha256"]:
            raise ValueError(
                f"Held-out probabilities differ from their saved record in {folder}"
            )
        probabilities = np.load(artifact, mmap_mode="r", allow_pickle=False)
        sections = aligned_sections(probabilities, development, fold.held_out)
        fold_rules[index] = (
            calibrate_semantic(sections, config["semantic"]),
            calibrate_instances(sections, config["instance"]),
        )
        fold_models[index] = (folder, trained)
        if ensemble:
            oof_sections.update(zip(fold.held_out, sections, strict=True))

    if ensemble:
        if set(oof_sections) != set(range(len(development.images))):
            raise ValueError(
                "Pooled calibration requires exactly one prediction per section"
            )
        pooled_oof = [oof_sections[index] for index in sorted(oof_sections)]
        ensemble_semantic = calibrate_semantic(pooled_oof, config["semantic"])
        ensemble_instance = calibrate_instances(pooled_oof, config["instance"])

    if test is None:
        test = load_prepared(study, dataset, "test")
    centers = tuple(range(len(test.images)))
    inference = config["inference"] | {
        "batch_size": config["inference"]["test_batch_size"]
    }
    results: dict = {"folds": {}}
    fold_route = calibration_route(Evaluation.CUSTOM_TEST_FOLD)

    def test_probabilities() -> Iterator[np.ndarray]:
        for index in selected:
            folder, trained = fold_models[index]
            weights = folder / trained["selected_checkpoint"]
            if sha256_file(weights) != trained["selected_checkpoint_sha256"]:
                raise ValueError(
                    f"Selected weights differ from their saved record in {folder}"
                )
            model = build_model(config, trained["derived_fold_seed"])
            model.load_weights(weights)
            probabilities = predict_volume(model, test, centers, config, inference)
            semantic, instance = fold_rules[index]
            score = score_sections(
                aligned_sections(probabilities, test, centers),
                semantic.threshold,
                config,
                instance.policy,
            )
            score.update(
                semantic_calibration=fold_route.semantic,
                instance_calibration=fold_route.instance,
            )
            results["folds"][index] = score
            save_json(folder / "official_test.json", score)
            print(
                f"{dataset}/{run['experiment']} test fold {index}: "
                f"Dice {score['semantic']['dice']:.6f}",
                flush=True,
            )
            yield probabilities

    if ensemble:
        probabilities = average_probabilities(
            test_probabilities(), expected_folds=len(folds)
        )
        score = score_sections(
            aligned_sections(probabilities, test, centers),
            ensemble_semantic.threshold,
            config,
            ensemble_instance.policy,
        )
        route = calibration_route(Evaluation.BENCHMARK_ENSEMBLE)
        score.update(
            semantic_calibration=route.semantic, instance_calibration=route.instance
        )
        results["ensemble"] = score
        save_json(experiment_root(study, config) / "official_test_ensemble.json", score)
        print(
            f"{dataset}/{run['experiment']} test ensemble: Dice {score['semantic']['dice']:.6f}"
        )
    else:
        for _ in test_probabilities():
            pass
    return results


def main() -> None:
    """Select one fold or the full benchmark ensemble."""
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
    parser.add_argument("--fold-models-only", action="store_true")
    args = parser.parse_args()
    try:
        config = study.resolve(
            args.experiment, args.dataset, fold=args.fold, seed=args.seed
        )
    except ValueError as error:
        parser.error(str(error))
    configure_tensorflow(config["run"]["seed"], config["seeds"]["cublas_workspace"])
    ensemble = (
        args.fold is None
        and not args.fold_models_only
        and config["run"]["seed"] == config["seeds"]["reference"]
    )
    evaluate_test(study, config, ensemble=ensemble)


if __name__ == "__main__":
    main()

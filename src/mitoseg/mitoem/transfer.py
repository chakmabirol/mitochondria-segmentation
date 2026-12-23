"""Apply five frozen benchmark models to one MitoEM validation volume."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mitoseg.analysis.statistics import summarize_scores
from mitoseg.artifacts import read_json, save_json, sha256_file
from mitoseg.calibration.semantic import calibrate_semantic, threshold_grid
from mitoseg.config import Settings, Study
from mitoseg.data.datasets import load_prepared
from mitoseg.data.splits import make_folds
from mitoseg.mitoem.datasets import NormalizedSections, open_mitoem
from mitoseg.mitoem.training import score_mitoem, section_predictor
from mitoseg.training.trainer import (
    aligned_sections,
    build_model,
)


def _source_plan(
    study: Study, source: str, source_root: Path
) -> tuple[Settings, list[Settings], float]:
    """Verify the source fold identities and select the ensemble threshold on OOF data."""
    volume = load_prepared(study, source, "train")
    path = study.paths["outputs"] / "prepared" / source / "train.npz"
    digest = sha256_file(path)
    folds = make_folds(len(volume.images), study.base["splits"])
    reference = study.base["seeds"]["reference"]
    settings = None
    sources, oof = [], {}
    for fold in folds:
        folder = source_root / f"fold_{fold.index:02d}"
        contract = read_json(folder / "contract.json")
        trained = read_json(folder / "fold_summary.json")
        run = {
            name: value for name, value in contract["run"].items() if name != "folds"
        }
        if (
            run.get("dataset") != source
            or run.get("model") != "residual_unet"
            or run.get("k") not in (0, 3)
            or run.get("seed") != reference
            or run.get("repeated_center")
            or run.get("modules")
        ):
            raise ValueError(f"Unsupported frozen source model in {folder}")
        if (
            contract["prepared_train_sha256"] != digest
            or trained["fold"] != fold.index
            or tuple(trained["held_out_sections"]) != fold.held_out
            or tuple(contract["sections"]["inner_validation"]) != fold.inner_validation
        ):
            raise ValueError(f"Source data or partitions differ for {folder}")
        fit = contract["fit"] | {"run": run}
        fit["seeds"].pop("validation_offset", None)
        fit["training"].pop("validation_steps", None)
        if settings is None:
            settings = fit
        elif fit != settings:
            raise ValueError(
                "The five frozen folds must share model and evaluation settings"
            )
        weights = folder / trained["selected_checkpoint"]
        prediction_path = folder / trained["held_out_probabilities"]
        if (
            sha256_file(weights) != trained["selected_checkpoint_sha256"]
            or sha256_file(prediction_path) != trained["held_out_probability_sha256"]
        ):
            raise ValueError(f"Frozen source artifacts differ for {folder}")
        probability = np.load(prediction_path, mmap_mode="r", allow_pickle=False)
        sections = aligned_sections(probability, volume, fold.held_out)
        oof.update(zip(fold.held_out, sections, strict=True))

        selection = trained["score"]
        threshold = selection["threshold"]
        if selection.get(
            "semantic_calibration"
        ) != "inner_validation" or threshold not in threshold_grid(
            fit["semantic"]["thresholds"]
        ):
            raise ValueError(f"Missing frozen inner-validation threshold for {folder}")
        sources.append(
            {
                "fold": fold.index,
                "seed": trained["derived_fold_seed"],
                "weights": str(weights.resolve()),
                "weights_sha256": trained["selected_checkpoint_sha256"],
                "oof_sha256": trained["held_out_probability_sha256"],
                "threshold": threshold,
            }
        )
    if settings is None or set(oof) != set(range(len(volume.images))):
        raise ValueError("Transfer requires a complete five-fold source OOF stack")
    pooled = calibrate_semantic(
        (oof[z] for z in range(len(volume.images))), settings["semantic"]
    )
    return settings, sources, pooled.threshold


def run_transfer(study: Study, source: str, target: str, source_root: Path) -> Settings:
    """Calibrate on source data, then score individual folds and their ensemble."""
    if (
        source not in study.experiments["sources"]
        or target not in study.experiments["targets"]
    ):
        raise ValueError(f"Unsupported transfer pair {source} to {target}")
    config, folds, threshold = _source_plan(study, source, source_root)
    normalization = study.base["normalization"]
    # Source fits use the manuscript's fixed per-section normalization.
    if normalization != {"percentiles": [1, 99], "epsilon": 1.0e-6}:
        raise ValueError(
            "Transfer requires the archived 1st and 99th percentile normalization"
        )
    k = config["run"]["k"]
    inference = config["inference"] | {"stride": study.base["mitoem"]["stride"]}
    cleanup = config["semantic"]["cleanup"]
    request = {
        "source_dataset": source,
        "target_dataset": target,
        "source_k": k,
        "source_folds": folds,
        "ensemble_threshold": threshold,
        "ensemble_calibration": "pooled_out_of_fold",
        "fold_calibration": "inner_validation",
        "normalization": normalization,
        "inference": inference,
        "semantic_cleanup": cleanup,
    }
    identity = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
    output = study.paths["outputs"] / "transfer" / source / target / f"k{k}" / identity
    save_json(output / "frozen_source_plan.json", request)

    target_images, labels = open_mitoem(study, target, "validation")
    images = NormalizedSections(target_images, normalization)
    fold_scores = {}
    with TemporaryDirectory(dir=output) as temporary:
        accumulator = np.lib.format.open_memmap(
            Path(temporary) / "probability_sum.npy",
            mode="w+",
            dtype=np.float32,
            shape=images.shape,
        )
        # The first fold writes each section. Later folds add to that section.
        for index, fold in enumerate(folds):
            model = build_model(config, fold["seed"])
            weights = Path(fold["weights"])
            if sha256_file(weights) != fold["weights_sha256"]:
                raise ValueError(
                    f"Source checkpoint changed after calibration: {weights}"
                )
            model.load_weights(weights)
            predict = section_predictor(model, images, k, inference)

            def contribute(
                z: int, predict=predict, accumulator=accumulator, first=index == 0
            ) -> np.ndarray:
                probability = predict(z)
                if first:
                    accumulator[z] = probability
                else:
                    accumulator[z] += probability
                return probability

            fold_scores[fold["fold"]] = score_mitoem(
                contribute, labels, fold["threshold"], cleanup
            )
            del contribute, predict, model
        ensemble = score_mitoem(
            lambda z, accumulator=accumulator: accumulator[z] / np.float32(len(folds)),
            labels,
            threshold,
            cleanup,
        )
        del accumulator
    result = {
        "source_plan": request,
        "target_images": target_images.identity(),
        "target_labels": labels.identity(),
        "folds": fold_scores,
        "ensemble": ensemble,
        "fold_model_dice": vars(
            summarize_scores(
                value["semantic"]["dice"] for value in fold_scores.values()
            )
        ),
    }
    save_json(output / "transfer_summary.json", result)
    return result

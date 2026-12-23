"""Prepare benchmark folds, call the native worker, and score exported probabilities."""

import os
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from mitoseg.artifacts import read_json, run_lock, save_json, sha256_file
from mitoseg.calibration.instance import calibrate_instances, score_instances
from mitoseg.calibration.routes import Evaluation, calibration_route
from mitoseg.calibration.semantic import Section, calibrate_semantic
from mitoseg.config import Settings, Study
from mitoseg.data.datasets import Volume, load_prepared
from mitoseg.data.splits import Fold, make_folds
from mitoseg.inference.ensemble import average_probabilities
from mitoseg.inference.postprocessing import InstancePolicy, clean_semantic
from mitoseg.metrics.instance import InstanceCounts, pool_instances
from mitoseg.metrics.semantic import SemanticCounts, pool_semantic, semantic_counts


def _case_id(z: int) -> str:
    return f"section_{z:04d}"


def _export(
    volume: Volume, centers: Sequence[int], images: Path, *, labels: bool
) -> None:
    images.mkdir(parents=True, exist_ok=True)
    masks = images.parent / "labelsTr"
    if labels:
        masks.mkdir(exist_ok=True)
    for z in centers:
        case = _case_id(z)
        Image.fromarray(volume.images[z].astype(np.float32)).save(
            images / f"{case}_0000.tif"
        )
        if labels:
            target = (volume.target[z] > 0).astype(np.uint8)
            target[volume.valid[z] == 0] = 2
            Image.fromarray(target).save(masks / f"{case}.tif")


def _dataset_json(n: int) -> Settings:
    return {
        "channel_names": {"0": "EM"},
        "labels": {"background": 0, "mitochondrion": 1, "ignore": 2},
        "numTraining": n,
        "file_ending": ".tif",
        "overwrite_image_reader_writer": "NaturalImage2DIO",
    }


def _call(
    python: Path, request: Settings, action: str, **overrides: object
) -> Settings:
    root = Path(request["root"])
    env = os.environ | {"PYTHONHASHSEED": str(request["seed"])}
    with TemporaryDirectory(dir=root) as temporary:
        path = Path(temporary)
        args = path / "request.json"
        result = path / "result.json"
        save_json(args, request | {"action": action} | overrides)
        log = root / f"{action}.log"
        with log.open("a", encoding="utf-8") as output:
            status = subprocess.run(
                [str(python), "-m", "mitoseg.nnunet.worker", str(args), str(result)],
                stdout=output,
                stderr=subprocess.STDOUT,
                env=env,
                check=False,
            )
        if status.returncode:
            raise RuntimeError(f"Native nnU-Net {action} failed in {root}. See {log}.")
        return read_json(result)


def _prepare(
    python: Path, request: Settings, fold: Fold, volume: Volume, masked: bool
) -> None:
    root = Path(request["root"])
    name = request["dataset_name"]
    prep = root / "nnUNet_preprocessed" / name
    plan = prep / "nnUNetPlans.json"
    native_split = prep / "splits_final.json"
    split = [
        {
            "train": [_case_id(z) for z in fold.training],
            "val": [_case_id(z) for z in fold.inner_validation],
        }
    ]
    marker = root / "prepared.json"
    if marker.is_file():
        if (
            sha256_file(plan) != read_json(marker)["plans_sha256"]
            or read_json(native_split) != split
        ):
            raise ValueError(f"Saved native plans or partitions differ for {root}")
        return

    planning = root / "planning_raw" / name
    fitting = root / "nnUNet_raw" / name
    all_inner = (*fold.training, *fold.inner_validation)
    _export(volume, fold.training, planning / "imagesTr", labels=True)
    save_json(planning / "dataset.json", _dataset_json(len(fold.training)))
    _export(volume, all_inner, fitting / "imagesTr", labels=True)
    save_json(fitting / "dataset.json", _dataset_json(len(all_inner)))
    _call(python, request, "plan")
    plan_options = read_json(plan)["configurations"]["2d"]
    if plan_options["use_mask_for_norm"] != [masked]:
        raise ValueError(
            f"Native plan normalization differs from the manuscript for {root}"
        )
    save_json(native_split, split)
    _call(python, request, "preprocess")
    save_json(marker, {"plans_sha256": sha256_file(plan)})


def _predict(
    python: Path,
    request: Settings,
    trained: Settings,
    volume: Volume,
    centers: Sequence[int],
) -> np.ndarray:
    root = Path(request["root"])
    weights = Path(trained["selected_checkpoint"])
    if sha256_file(weights) != trained["selected_checkpoint_sha256"]:
        raise ValueError(f"Saved checkpoint hash differs for {weights}")
    with TemporaryDirectory(dir=root) as temporary:
        inputs, outputs = Path(temporary) / "inputs", Path(temporary) / "predictions"
        outputs.mkdir()
        _export(volume, centers, inputs, labels=False)
        _call(
            python,
            request,
            "predict",
            model_folder=trained["model_folder"],
            checkpoint_name=weights.name,
            input_folder=str(inputs),
            prediction_folder=str(outputs),
        )
        result = np.empty((len(centers), *volume.target.shape[1:]), dtype=np.float32)
        for j, z in enumerate(centers):
            with np.load(outputs / f"{_case_id(z)}.npz", allow_pickle=False) as archive:
                values = archive["probabilities"]
                if values.shape != (2, 1, *volume.target.shape[1:]):
                    raise ValueError(
                        f"Unexpected native probability shape {values.shape}"
                    )
                result[j] = values[1, 0]
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
        raise FloatingPointError("Expected finite foreground probabilities in [0, 1]")
    return result


def _sections(
    volume: Volume, centers: Sequence[int], probability: np.ndarray
) -> list[Section]:
    if probability.shape != (len(centers), *volume.target.shape[1:]):
        raise ValueError(
            "Native probabilities must align with the exported section IDs"
        )
    return [
        (p, volume.target[z], volume.valid[z])
        for p, z in zip(probability, centers, strict=True)
    ]


def _reduce(rows: Sequence[Settings]) -> Settings:
    semantic = pool_semantic(SemanticCounts(**row["semantic"]) for row in rows)
    return {
        "semantic": semantic.metrics(),
        "instance": pool_instances([InstanceCounts(**row["instance"]) for row in rows]),
        "section_count": len(rows),
    }


def _score(
    sections: list[Section],
    threshold: float,
    policy: InstancePolicy,
    config: Settings,
    evaluation: Evaluation,
) -> Settings:
    instances, _ = score_instances(sections, policy, config["instance"]["match_iou"])
    cleanup = config["semantic"]["cleanup"]
    rows = []
    for (probability, target, valid), instance in zip(sections, instances, strict=True):
        mask = clean_semantic(probability, valid, threshold, cleanup)
        rows.append(
            {
                "semantic": asdict(semantic_counts(mask, target, valid)),
                "instance": asdict(instance),
            }
        )
    route = calibration_route(evaluation)
    return _reduce(rows) | {
        "threshold": threshold,
        "policy": asdict(policy),
        "semantic_calibration": route.semantic,
        "instance_calibration": route.instance,
        "sections": rows,
    }


def _fit_fold(
    python: Path, request: Settings, fold: Fold, development: Volume, config: Settings
) -> Settings:
    root = Path(request["root"])
    marker = root / "fold_summary.json"
    if marker.is_file():
        saved = read_json(marker)
        weights = Path(saved["selected_checkpoint"])
        probabilities = root / "held_out_probabilities.npy"
        if (
            sha256_file(weights) != saved["selected_checkpoint_sha256"]
            or sha256_file(probabilities) != saved["held_out_probability_sha256"]
        ):
            raise ValueError(
                f"Saved checkpoint or held-out predictions differ for {root}"
            )
        return saved
    masked = config["run"]["dataset"] in ("kasthuri", "kasthuri_pp") and fold.index == 2
    _prepare(python, request, fold, development, masked)
    trained = _call(python, request, "train")
    weights = Path(trained["selected_checkpoint"])
    trained["selected_checkpoint_sha256"] = sha256_file(weights)
    inner_prob = _predict(python, request, trained, development, fold.inner_validation)
    inner = _sections(development, fold.inner_validation, inner_prob)
    threshold = calibrate_semantic(inner, config["semantic"]).threshold
    policy = calibrate_instances(inner, config["instance"]).policy
    outer_prob = _predict(python, request, trained, development, fold.held_out)
    outer = _sections(development, fold.held_out, outer_prob)
    score = _score(outer, threshold, policy, config, Evaluation.BENCHMARK_CV)
    archive = root / "held_out_probabilities.npy"
    with TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / archive.name
        np.save(staged, outer_prob, allow_pickle=False)
        staged.replace(archive)
    trained.update(
        fold=fold.index,
        held_out_sections=list(fold.held_out),
        score=score,
        held_out_probability_sha256=sha256_file(archive),
    )
    save_json(marker, trained)
    return trained


def run_nnunet(
    study: Study, config: Settings, *, stage: str = "both", device: str = "cuda"
) -> Settings:
    """Run or reuse native 2D folds and evaluate the requested benchmark split."""
    if config["run"]["model"] != "nnunet" or stage not in ("cv", "test", "both"):
        raise ValueError(
            "Expected a native nnU-Net configuration and a valid evaluation stage"
        )
    dataset = config["run"]["dataset"]
    python = study.paths["nnunet_python"]
    if not python.is_file():
        raise FileNotFoundError(
            f"Configure nnunet_python in configs/paths.yaml: {python}"
        )
    root = study.paths["outputs"] / "nnunet" / dataset
    with run_lock(root / ".run.lock"):
        return _run(study, config, python, root, stage, device)


def _run(
    study: Study, config: Settings, python: Path, root: Path, stage: str, device: str
) -> Settings:
    run = config["run"]
    dataset = run["dataset"]
    prepared = study.paths["outputs"] / "prepared" / dataset / "train.npz"
    digest = sha256_file(prepared)
    development = load_prepared(study, dataset, "train", native=True)
    folds = make_folds(len(development.images), config["splits"])
    recipes = config["nnunet"]
    name = f"Dataset{recipes['dataset_id']:03d}_{dataset}"

    jobs, results = {}, {}
    for index in run["folds"]:
        fold = folds[index]
        folder = root / f"fold_{index:02d}"
        folder.mkdir(exist_ok=True)
        request = recipes | {
            "root": str(folder.resolve()),
            "dataset_name": name,
            "device": device,
            "seed": run["seed"],
        }
        settings_path = folder / "contract.json"
        settings = {
            "dataset": dataset,
            "seed": run["seed"],
            "prepared_train_sha256": digest,
            "native": recipes,
            "fit_device": device,
            "sections": {k: list(v) for k, v in asdict(fold).items() if k != "index"},
            "semantic": config["semantic"],
            "instance": config["instance"],
        }
        if settings_path.is_file():
            saved = read_json(settings_path)
            if stage == "test":
                # Prediction can use another device while retaining the frozen fit.
                settings["fit_device"] = saved["fit_device"]
            if saved != settings:
                raise ValueError(f"Native inputs or settings differ for {folder}")
        elif stage == "test":
            raise FileNotFoundError(
                f"Train the native fold before scoring it: {folder}"
            )
        else:
            save_json(settings_path, settings)

        if stage == "test":
            trained = read_json(folder / "fold_summary.json")
        else:
            trained = _fit_fold(python, request, fold, development, config)
        jobs[index] = (request, trained)
        results[index] = trained["score"]

    complete = set(jobs) == set(range(len(folds)))
    report: Settings = {"folds": results}
    if complete:
        report["pooled"] = _reduce(
            [row for rows in results.values() for row in rows["sections"]]
        )
        if stage != "test":
            save_json(root / "cross_validation.json", report["pooled"])
    if stage in ("test", "both"):
        report["official_test"] = _official_test(
            study, config, python, root, jobs, folds, development, complete
        )
    return report


def _official_test(
    study: Study,
    config: Settings,
    python: Path,
    root: Path,
    jobs: dict[int, tuple[Settings, Settings]],
    folds: Sequence[Fold],
    development: Volume,
    complete: bool,
) -> Settings:
    if complete:
        oof = {}
        for index, (request, trained) in jobs.items():
            fold = folds[index]
            archive = Path(request["root"]) / "held_out_probabilities.npy"
            if (
                tuple(trained["held_out_sections"]) != fold.held_out
                or sha256_file(archive) != trained["held_out_probability_sha256"]
            ):
                raise ValueError(
                    f"Saved native held-out predictions differ for fold {index}"
                )
            probability = np.load(archive, mmap_mode="r", allow_pickle=False)
            oof.update(
                zip(
                    fold.held_out,
                    _sections(development, fold.held_out, probability),
                    strict=True,
                )
            )
        sections = [oof[z] for z in range(len(development.images))]
        semantic = calibrate_semantic(sections, config["semantic"])
        instance = calibrate_instances(sections, config["instance"])

    test = load_prepared(study, config["run"]["dataset"], "test", native=True)
    centers = range(len(test.images))
    scores: Settings = {"folds": {}}

    def predictions() -> Iterator[np.ndarray]:
        for index, (request, trained) in jobs.items():
            probability = _predict(python, request, trained, test, centers)
            cv = trained["score"]
            score = _score(
                _sections(test, centers, probability),
                cv["threshold"],
                InstancePolicy(**cv["policy"]),
                config,
                Evaluation.NNUNET_TEST_FOLD,
            )
            scores["folds"][index] = score
            save_json(Path(request["root"]) / "official_test.json", score)
            yield probability

    if complete:
        ensemble = average_probabilities(predictions(), expected_folds=len(folds))
        score = _score(
            _sections(test, centers, ensemble),
            semantic.threshold,
            instance.policy,
            config,
            Evaluation.BENCHMARK_ENSEMBLE,
        )
        scores["ensemble"] = score
        save_json(root / "official_test_ensemble.json", score)
    else:
        for _ in predictions():
            pass
    return scores

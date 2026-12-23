"""Run native nnU-Net 2D in the configured PyTorch interpreter."""

import argparse
import os
import shutil
from importlib.metadata import version
from pathlib import Path

from mitoseg.artifacts import read_json, save_json
from mitoseg.config import Settings
from mitoseg.reproducibility import configure_nnunet


def _plan(request: Settings) -> Settings:
    from nnunetv2.experiment_planning.plan_and_preprocess_api import (
        extract_fingerprint_dataset,
        plan_experiment_dataset,
    )

    dataset_id = request["dataset_id"]
    extract_fingerprint_dataset(
        dataset_id,
        num_processes=request["preprocess_processes"],
        check_dataset_integrity=True,
        clean=True,
        verbose=False,
    )
    plan_experiment_dataset(
        dataset_id, gpu_memory_target_in_gb=request["gpu_memory_target_gb"]
    )
    plans = (
        Path(os.environ["nnUNet_preprocessed"])
        / request["dataset_name"]
        / "nnUNetPlans.json"
    )
    return {"plans": str(plans)}


def _preprocess(request: Settings) -> Settings:
    from nnunetv2.experiment_planning.plan_and_preprocess_api import preprocess_dataset

    name = request["dataset_name"]
    raw = Path(os.environ["nnUNet_raw"]) / name
    preprocessed = Path(os.environ["nnUNet_preprocessed"]) / name
    shutil.copyfile(raw / "dataset.json", preprocessed / "dataset.json")
    preprocess_dataset(
        request["dataset_id"],
        configurations=["2d"],
        num_processes=[request["preprocess_processes"]],
        verbose=False,
    )
    return {}


def _train(request: Settings) -> Settings:
    import torch
    from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint

    trainer = get_trainer_from_args(
        str(request["dataset_id"]),
        "2d",
        0,
        device=torch.device(request["device"]),
        continue_training=True,
    )
    trainer.num_epochs = request["epochs"]
    trainer.num_iterations_per_epoch = request["iterations_per_epoch"]
    trainer.num_val_iterations_per_epoch = request["validation_iterations"]
    if trainer.initial_lr != 0.01:
        raise ValueError("Expected the native 0.01 initial learning rate")
    folder = Path(trainer.output_folder)
    weights = folder / f"{request['checkpoint']}.pth"
    if weights.exists():
        maybe_load_checkpoint(trainer, continue_training=True, validation_only=False)
    else:
        candidates = (folder / "checkpoint_latest.pth", folder / "checkpoint_best.pth")
        if any(path.exists() for path in candidates):
            maybe_load_checkpoint(
                trainer, continue_training=True, validation_only=False
            )
    if trainer.current_epoch < trainer.num_epochs:
        trainer.run_training()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    return {
        "model_folder": str(folder.parent.resolve()),
        "selected_checkpoint": str(weights.resolve()),
        "completed_epochs": trainer.num_epochs,
        "patch_size": list(trainer.configuration_manager.patch_size),
        "batch_size": trainer.configuration_manager.batch_size,
        "use_mask_for_norm": list(trainer.configuration_manager.use_mask_for_norm),
    }


def _predict(request: Settings) -> Settings:
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    device = torch.device(request["device"])
    predictor = nnUNetPredictor(
        tile_step_size=request["tile_step"],
        use_gaussian=True,
        use_mirroring=request["mirroring"],
        perform_everything_on_device=device.type == "cuda",
        device=device,
        verbose=False,
        verbose_preprocessing=False,
    )
    predictor.initialize_from_trained_model_folder(
        request["model_folder"],
        use_folds=(0,),
        checkpoint_name=request["checkpoint_name"],
    )
    predictor.predict_from_files_sequential(
        request["input_folder"],
        request["prediction_folder"],
        save_probabilities=True,
        overwrite=True,
    )
    return {}


def execute(request: Settings) -> Settings:
    """Set native paths before importing PyTorch or nnU-Net."""
    root = Path(request["root"])
    raw = "planning_raw" if request["action"] == "plan" else "nnUNet_raw"
    for name, directory in (
        ("nnUNet_raw", raw),
        ("nnUNet_preprocessed", "nnUNet_preprocessed"),
        ("nnUNet_results", "nnUNet_results"),
    ):
        path = root / directory
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["MPLBACKEND"] = "Agg"
    nnunet_version, torch_version = version("nnunetv2"), version("torch")
    if nnunet_version != "2.8.1" or torch_version.split("+")[0] != "2.15.0":
        raise RuntimeError(
            f"Expected nnU-Net 2.8.1 and PyTorch 2.15.0, found {nnunet_version} and {torch_version}"
        )
    action = request["action"]
    workers = request["workers"] if action == "train" else max(1, request["workers"])
    configure_nnunet(
        request["seed"], workers=workers, cpu_threads=request["cpu_threads"]
    )

    import torch

    if action in ("train", "predict") and request["device"].startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "The configured PyTorch interpreter has no available CUDA device"
            )
    handlers = {
        "plan": _plan,
        "preprocess": _preprocess,
        "train": _train,
        "predict": _predict,
    }
    return handlers[action](request) | {
        "nnunetv2": nnunet_version,
        "torch": torch_version,
    }


def main() -> None:
    """Execute the adapter's file-based request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    result = execute(read_json(args.request))
    save_json(args.result, result)


if __name__ == "__main__":
    main()

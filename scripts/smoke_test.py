"""Exercise MitoEM and transfer on synthetic sections, with optional native nnU-Net."""

import argparse
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mitoseg.config import Study, load_study
from mitoseg.mitoem.datasets import NormalizedSections, open_mitoem
from mitoseg.reproducibility import configure_tensorflow
from train_cv import train_cv


def _targets(study: Study, directory: Path, rng: np.random.Generator) -> None:
    study.paths["mitoem_r"] = directory / "mitoem_r"
    study.paths["mitoem_r"].mkdir()
    study.datasets["mitoem_r"].update(
        train_shape=[15, 24, 24], validation_shape=[3, 24, 24]
    )
    for split, count in (("train", 15), ("validation", 3)):
        image = rng.integers(0, 256, (count, 24, 24), dtype=np.uint8)
        target = (image > 130).astype(np.uint16) * 500
        root = study.paths["mitoem_r"]
        np.save(root / f"{split}_images.npy", image, allow_pickle=False)
        np.save(root / f"{split}_labels.npy", target, allow_pickle=False)

    original, labels = open_mitoem(study, "mitoem_r", "validation")
    volume = NormalizedSections(original, study.base["normalization"])
    y, x = slice(1, 12), slice(3, 18)
    np.testing.assert_array_equal(
        volume.context(0, 3, (y, x)), volume.context(0, 3)[y, x]
    )
    np.testing.assert_array_equal(
        labels.read(0, y, x) > 0, original.read(0, y, x) > 130
    )
    relocated = directory / "relocated"
    shutil.copytree(study.paths["mitoem_r"], relocated)
    for path in relocated.iterdir():
        os.utime(path, (1_000_000_000, 1_000_000_000))
    study.paths["mitoem_r"] = relocated
    copied, copied_labels = open_mitoem(study, "mitoem_r", "validation")
    assert copied.identity() == original.identity()
    assert copied_labels.identity() == labels.identity()


def _prepared(study: Study, rng: np.random.Generator, size: int) -> None:
    directory = study.paths["outputs"] / "prepared" / "lucchi"
    directory.mkdir(parents=True)
    for split, n in (("train", 45), ("test", 3)):
        raw = rng.integers(1, 256, (n, size, size), dtype=np.uint8)
        normalized = raw.astype(np.float32) / 255
        if size == 64:
            target = np.zeros_like(raw)
            for z in range(n):
                target[z, 14 + z % 4 : 41, 16:41] = 1
        else:
            target = normalized > 0.65
        np.savez(
            directory / f"{split}.npz",
            raw=raw,
            normalized=normalized,
            target=target,
            valid=np.ones_like(target),
        )


def _custom(directory: Path, rng: np.random.Generator) -> None:
    study = load_study()
    study.paths["outputs"] = directory / "outputs"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
    seed = study.base["seeds"]["reference"]
    configure_tensorflow(seed, study.base["seeds"]["cublas_workspace"])

    from mitoseg.mitoem.training import train_mitoem
    from mitoseg.mitoem.transfer import run_transfer
    from mitoseg.training.trainer import experiment_root

    study.base["training"].update(
        epochs=2, warmup_epochs=1, steps_per_epoch=1, batch_size=2, patch_size=16
    )
    study.base["mitoem"]["training"].update(epochs=2, steps_per_epoch=1)
    study.base["mitoem"].update(
        fitting=[0, 6], inner_validation=[12, 15], inner_step=2, stride=8
    )
    study.base["network"].update(
        widths=[4, 4, 8, 8, 16], group_norm={"groups": 4, "epsilon": 1e-5}
    )
    study.base["inference"].update(tile_size=16, stride=8, batch_size=2)
    study.base["instance"].update(
        thresholds={"start": 0.4, "stop": 0.55, "step": 0.05},
        min_pixels=[0, 8],
        opening=[0],
        closing=[0],
    )
    study.base["semantic"]["cleanup"]["min_pixels"] = 8

    _targets(study, directory, rng)
    config = study.resolve("mitoem_k3", "mitoem_r")
    result = train_mitoem(study, config)
    assert result["training"]["inner_calibration_sections"] == [12, 14]
    assert result["training"]["completed_epochs"] == 2
    assert result["validation"]["section_count"] == 3
    target = study.paths["mitoem_r"]
    copy = directory / "contract_relocation"
    shutil.copytree(target, copy)
    study.paths["mitoem_r"] = copy
    assert train_mitoem(study, config) == result
    print(
        "MitoEM crop alignment, training, and checkpoint reuse after relocation passed."
    )

    _prepared(study, rng, 16)
    config = study.resolve("k0", "lucchi")
    fitted = train_cv(study, config)
    source = experiment_root(study, config)
    result = run_transfer(study, "lucchi", "mitoem_r", source)
    assert set(fitted) == set(result["folds"]) == set(range(5))
    assert result["ensemble"]["section_count"] == 3
    assert result["source_plan"]["source_k"] == 0
    for fold in result["source_plan"]["source_folds"]:
        assert fold["threshold"] == fitted[fold["fold"]]["score"]["threshold"]
    assert "raw_semantic" in result["ensemble"]
    print("Five-fold frozen-source transfer and its probability ensemble passed.")


def _native(directory: Path, rng: np.random.Generator, python: Path | None) -> None:
    from mitoseg.nnunet.adapter import run_nnunet

    study = load_study()
    study.paths["outputs"] = directory / "native_outputs"
    if python is not None:
        study.paths["nnunet_python"] = python.absolute()
    study.base["nnunet"].update(
        epochs=1,
        iterations_per_epoch=1,
        validation_iterations=1,
        cpu_threads=2,
        workers=0,
        preprocess_processes=1,
    )
    study.base["instance"].update(
        thresholds={"start": 0.4, "stop": 0.5, "step": 0.1},
        min_pixels=[0, 8],
        opening=[0],
        closing=[0],
    )
    study.base["semantic"]["cleanup"]["min_pixels"] = 8
    _prepared(study, rng, 64)
    config = study.resolve("nnunet", "lucchi", fold=0)
    results = run_nnunet(study, config, device="cpu")
    cv, test = results["folds"][0], results["official_test"]["folds"][0]
    assert cv["section_count"] == 9 and test["section_count"] == 3
    assert cv["threshold"] == test["threshold"]
    assert cv["policy"] == test["policy"]
    assert test["semantic_calibration"] == "inner_validation"
    print("Native CPU nnU-Net fold and frozen test calibration passed.")


def main() -> None:
    """Use small synthetic stacks and remove the temporary outputs on exit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nnunet", action="store_true", help="also run one native CPU fold"
    )
    parser.add_argument(
        "--nnunet-python", type=Path, help="alternate native Python interpreter"
    )
    args = parser.parse_args()
    rng = np.random.default_rng(318)
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        _custom(directory, rng)
        if args.nnunet or args.nnunet_python is not None:
            _native(directory, rng, args.nnunet_python)


if __name__ == "__main__":
    main()

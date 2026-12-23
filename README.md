# Effect of Neighboring Sections on Mitochondrial Segmentation in Volume Electron Microscopy

This repository reproduces the numerical comparisons in the manuscript. The study varies the context radius and compares seven consecutive sections with seven copies of the central section. It also evaluates architecture, training seed, ablations, and source-only transfer to MitoEM.

## Software and hardware

The custom models used Python 3.12.3, TensorFlow 2.20.0, and Keras 3.11.3 on an NVIDIA GeForce RTX 4070 SUPER with 12 GB of VRAM, an AMD Ryzen 7 7700, and 32 GB of system memory. Native nnU-Net 2D used a separate environment with nnU-Net 2.8.1 and PyTorch 2.15.0. The archived GPU build was `2.15.0+cu134`.

| Evidence for the custom environment | Package versions |
| --- | --- |
| Saved training fold summaries, `hardware_software.packages` | NumPy 2.2.6, SciPy 1.16.1, pandas 2.3.2, Pillow 11.3.0, opencv-python-headless 4.12.0.88, scikit-image 0.25.2 |
| Separate saved environment report | tifffile 2025.10.16, h5py 3.14.0, psutil 7.0.0 |

The fold summaries do not establish the last three versions for each training run. PyYAML 6.0.3 was selected for the repository configuration loader. The requirements files specify direct dependencies and do not freeze every transitive dependency.

## Check the benchmark splits

From the repository root in a Python 3.12 environment, run

```bash
python -m pip install -r requirements.txt
python -m pip install -e ".[test]"
python -m pytest -q tests/test_splits.py
```

These CPU tests use the training stack dimensions in `configs/datasets.yaml`. They require no images or weights. Five contiguous held-out blocks cover each training stack. The three-section embargo on both windows excludes six centers along each available boundary. Inner validation uses about 10% of the remaining centers.

The inner split seed stays fixed across training seeds.

## Input and loss conventions

Patch sampling uses 4-neighbor connectivity for components and boundaries, while benchmark instance scoring labels components with 8-neighbor connectivity.

For the repeated-center control, the model repeats the central channel after the shared augmentations. The full reference objective weights BCE, Dice, and Tversky by 1.0, 1.0, and 0.35. Each term present in an alternative loss has weight 1.0. The Tversky index uses 0.60 for false positives and 0.40 for false negatives.

BCE averages over all valid pixels in the batch. Dice and Tversky each average over patches with valid pixels. A batch without valid pixels has zero loss.

See [MitoEM-H input layouts](docs/reproduction.md#mitoem-h-input-layouts) for the padded release and the checks performed against the split arrays.

For in-domain MitoEM training, every fifth section of the inner block (340, 345, …, 395) contributed to checkpoint selection and threshold calibration. Checkpoint selection used EMA weights without flip averaging. Final calibration used four-flip averaging.

## Data and weights

This release does not include datasets or trained weights. The original Kasthuri mask source and the MitoEM annotation release are both marked `[UNRESOLVED]` pending confirmation.

## Run and verify

Use the [dataset guide](docs/datasets.md) to stage the input volumes and the [reproduction guide](docs/reproduction.md) to select the commands for each manuscript table. The reference CSVs include archived measurements, calculation operands, and archive provenance.

| Tables | Repository entry points |
| --- | --- |
| 2–3 | Dataset and experiment settings in `configs/` |
| 4–9 | `train_cv.py`, `evaluate_test.py`, and `run_nnunet.py` |
| 10 | `train_mitoem.py` and `run_transfer.py` |
| 11–13 | `run_seeds.py` and `run_ablations.py` |
| 14 | `results/literature_comparisons.csv` |

```bash
python scripts/verify_results.py
python -m pytest -q
python scripts/smoke_test.py
```

The reference verifier checks manuscript values at the displayed precision. The smoke test uses synthetic images and covers MitoEM crop alignment, in-domain checkpoint reuse after moving the inputs, and frozen-source transfer. Add `--nnunet` for a native CPU fold in the separate environment.

## License and citation

The proposed MIT license is pending supervisor confirmation. The copyright holder and authorship metadata are placeholders in [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).

# Reproduction notes

## Benchmark preparation

Copy `configs/paths.example.yaml` to `configs/paths.yaml` and set the dataset roots. The `files` entries in `configs/datasets.yaml` give the relative stack names or section folders. Run each split separately from the repository root.

```bash
python scripts/prepare_data.py --dataset lucchi --split train
python scripts/prepare_data.py --dataset lucchi --split test
```

Replace `lucchi` with `lucchi_pp`, `kasthuri`, or `kasthuri_pp` as needed. The default output directory is `outputs/prepared/<dataset>/`. Each local archive contains raw images, normalized images, targets, and valid-region masks. Only training preparation writes `folds.csv`.

Crops shift inward near image edges to fit the section. The smallest benchmark side is 768 pixels, so the padding path in `pad_patch` is unused with 256 × 256 patches.

Archived training times in Table 9 included the per-epoch patch-diagnostic steps, so new timings will be shorter. The archived timings are retained as reference values.

## MitoEM-H input layouts

The single-section reference at seed 1337 read the padded image release with zero offsets. It used rows and columns 0–4095, sections 0–399 for training and inner validation, and sections 400–499 for evaluation. The labels were unpadded. The other reported MitoEM-H runs used split arrays. Image and label checksums matched at three sampled training sections and three sampled validation sections. Full-volume identity was not verified.

## Numerical results

Keep the custom TensorFlow environment and the native PyTorch environment separate. In the native environment, install `requirements-nnunet.txt` and set `nnunet_python` to its interpreter in `configs/paths.yaml`. Run the commands from the repository root.

### Custom models

For each experiment and dataset listed below, run both commands. A complete run trains or reuses all five folds. Use `--fold` for an individual fold.

```bash
python scripts/train_cv.py --dataset lucchi --experiment k3
python scripts/evaluate_test.py --dataset lucchi --experiment k3
```

Use `k0`, `k3`, and `repeated_center` on all four benchmarks. Use `k1` and `k2` on Lucchi and Kasthuri. For the architecture comparison, use `k3` for Residual U-Net and `unet`, `unet_plus_plus`, and `deeplabv3` for the other custom models.

### Native nnU-Net

Prepare both splits with `prepare_data.py` and run the reference on each benchmark.

```bash
python scripts/run_nnunet.py --dataset lucchi --stage both
```

Use `--stage cv` to fit and score development folds, or `--stage test` to evaluate saved fits. Native validation and test folds retain their inner-validation rules. The test ensemble selects its rules on pooled out-of-fold probabilities.

### MitoEM, seeds, and ablations

```bash
python scripts/run_transfer.py --source lucchi --target mitoem_r --experiment transfer_k0
python scripts/train_mitoem.py --dataset mitoem_r --experiment mitoem_k3 --seed 1337
python scripts/run_seeds.py
python scripts/run_ablations.py
```

For transfer, first finish the five `k0` or `k3` source folds. Run both experiments for each combination of Lucchi or Kasthuri and MitoEM-R or MitoEM-H. The frozen source model supplies the radius. The command writes source thresholds before opening the target validation stacks. Use `--source-run` to point to a specific complete source output directory.

For the in-domain reference, run `mitoem_k0` and `mitoem_k3` on each MitoEM dataset with seeds 1337, 2027, and 3407. The fit uses 350 training steps per epoch at batch size two and retains scheduled full-section EMA selection. The archived 16-step patch diagnostics are omitted. New input identities record ordered file sizes and hashes of three sampled sections, independent of file location and modification time. Older input identities can be upgraded after the stored shape, offset, and sampled hashes agree.

The seed and ablation commands default to both source datasets. Use `--dataset lucchi` or `--dataset kasthuri` to select one. The ablation command accepts optional `--variant` selections.

### Manuscript mapping

| Tables | Commands and result records |
| --- | --- |
| 1 | Related work comparison. The cited studies supply the observations. |
| 2 | Dataset shapes, spacing, and splits in [datasets.md](datasets.md). |
| 3 | Shared settings in `configs/base.yaml`. The archived patch diagnostics account for the reported custom validation steps. |
| 4–5 | Custom `k0`, `k3`, and `repeated_center` cross-validation and official-test commands. |
| 6 | Custom `k1` and `k2` commands on Lucchi and Kasthuri, compared with `k0`. |
| 7–8 | Custom seven-section architecture commands and the separate `run_nnunet.py` command. |
| 9 | The architecture runs write fold timings, counts, and memory observations to `fold_summary.json`. `mitoseg.analysis.cost.summarize_cost` aggregates the five folds. The reference values retain archived timing and memory measurements. |
| 10 | `run_transfer.py` writes `transfer_summary.json`. `train_mitoem.py` writes `validation_summary.json`. |
| 11–12 | `run_seeds.py` writes the seed summaries and fold-zero ranges. |
| 13 | `run_ablations.py` writes one comparison record per configuration. |
| 14 | `results/literature_comparisons.csv` records the cited comparisons and connects the study rows to its reference observations. |

The underlying observations in `reference_fold_metrics.csv` include individual folds and explicitly labeled pooled, ensemble, and whole-volume evaluations. Overlap and instance metrics in this file are fractions. `reference_summary_metrics.csv` stores the calculation operands, unrounded result in the indicated units, and the manuscript display value. `run_provenance.csv` distinguishes training and evaluation identities when both are known, including the two Lucchi single-section out-of-fold records. Legacy archive directory labels are abbreviated in locators where needed. `fold_manifests.csv` lists zero-based section roles for each benchmark fold.

Run the offline verifier using the saved CSVs and the current split settings.

```bash
python scripts/verify_results.py
python scripts/smoke_test.py
python scripts/smoke_test.py --nnunet
```

The numeric verifier checks saved evidence and calculations. The smoke commands exercise the workflow on synthetic sections. Full-volume runs require the staged datasets, and the reported original weights are unavailable.

# Datasets

Use the train and evaluation splits specified in Table 2. Copy `configs/paths.example.yaml` to `configs/paths.yaml` and point each dataset key to the local input directory. Paths relative to the repository resolve from its root. Obtain the images and labels from the data providers and use their distribution terms.

| Configuration key | Image source | Train sections | Evaluation sections | Section size (Y × X) | Spacing (X × Y × Z, nm) |
| --- | --- | ---: | ---: | --- | --- |
| `lucchi` | [EPFL electron microscopy dataset](https://www.epfl.ch/labs/cvlab/data/data-em/) | 165 | 165 test | 768 × 1024 | 5 × 5 × 5 |
| `lucchi_pp` | [Casser et al. Connectomics release](https://sites.google.com/view/connectomics/) | 165 | 165 test | 768 × 1024 | 5 × 5 × 5 |
| `kasthuri` | [Kasthuri et al. neocortex reconstruction](https://doi.org/10.1016/j.cell.2015.06.054) | 85 | 75 test | 1613 × 1463 train, 1553 × 1334 test | 3 × 3 × 30 |
| `kasthuri_pp` | [Casser et al. Connectomics release](https://sites.google.com/view/connectomics/) | 85 | 75 test | 1613 × 1463 train, 1553 × 1334 test | 3 × 3 × 30 |
| `mitoem_r` and `mitoem_h` | [MitoEM Grand Challenge](https://mitoem.grand-challenge.org/) | 400 each | 100 released validation each | 4096 × 4096 | 8 × 8 × 30 |

The exact release of the original Kasthuri benchmark masks is **[UNRESOLVED]**. The Kasthuri reconstruction link identifies the underlying acquisition. Supply the benchmark subvolumes and their matching masks.

The exact MitoEM annotation release is **[UNRESOLVED]**. The study downloaded the dataset from the Grand Challenge site. Use aligned image and annotation sections from the declared split. Data availability and challenge submission access follow the providers' terms.

## Lucchi and Kasthuri benchmarks

Use the exact file or folder names listed in `configs/datasets.yaml`.

- Lucchi uses four multipage TIFFs. The training inputs are `training.tif` and `training_groundtruth.tif`. The test inputs are `testing.tif` and `testing_groundtruth.tif`.
- Lucchi++, Kasthuri, and Kasthuri++ use `Train_In`, `Train_Out`, `Test_In`, and `Test_Out` folders. Use matching image and mask section indices.
- Mask values 1 and 255 represent foreground and 0 represents background. Both Kasthuri configurations treat label 2 as an unlabeled border. Patch sampling, loss, and semantic and instance scoring use the valid-region mask.
- Prepare both splits with `scripts/prepare_data.py`. The prepared training archive supplies the same five folds to the custom models and nnU-Net 2D. The native worker reads raw sections, plans on inner fitting cases only, and uses the inner validation cases for native validation and calibration.

## MitoEM semantic experiments

Under the configured rat or human root, supply one image stack and one label stack per split. The names below are local aliases for the supplied data.

| Use | Images | Labels |
| --- | --- | --- |
| In-domain training and calibration | `train_images` | `train_labels` |
| In-domain evaluation and source-only transfer | `validation_images` | `validation_labels` |

Each alias can name a section folder or end in `.npy`, `.h5`, or `.hdf5`. Store arrays in `(Z, Y, X)` order. HDF5 stacks use the dataset key `main`. Where both inputs are section folders, their numeric section IDs must agree. The validation stacks have local indices 0–99 for source sections 400–499. See the archived [MitoEM-H input layout](reproduction.md#mitoem-h-input-layouts) for the single-section reference at seed 1337.

For in-domain training, fitting centers are 0–333. Centers 334–339 form the embargo. EMA checkpoint selection and final threshold calibration use sections 340, 345, …, 395 of the training volume. Transfer uses the released validation labels solely for scoring after the source rules are frozen. Both workflows interpret positive instance IDs as semantic foreground.

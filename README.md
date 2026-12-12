# CSE480 Machine Vision — Oxford-IIIT Pet image recognition

Course project, Ain Shams University, Faculty of Engineering, Mechatronics Engineering Department, Fall 2026.

The project builds and evaluates image-recognition pipelines on the 37 cat and dog breeds of
[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), in two milestones that share the same splits:

* **Milestone 1** (tag `m1-final`): handcrafted descriptors, a frozen pretrained transformer and a bag of visual
  words; mRMR feature selection; 1-NN and K-NN classifiers written from scratch in NumPy.
* **Milestone 2** (tag `m2-final`): three fine-tuned classifiers, a hyper-parameter search on the best one, semantic
  segmentation (DeepLabV3) and instance segmentation (Mask R-CNN).

Reports: [`report/m1_report.pdf`](report/m1_report.pdf) and [`report/m2_report.pdf`](report/m2_report.pdf). Demonstration
notebooks: [`notebooks/m1_demo.ipynb`](notebooks/m1_demo.ipynb) and [`notebooks/m2_demo.ipynb`](notebooks/m2_demo.ipynb).

## Milestone 2 results

TEST, evaluated once with the settings chosen on VAL:

| classifier | TEST accuracy | TEST macro-F1 | parameters |
|---|---:|---:|---:|
| Milestone 1 best (frozen Swin-T + K-NN) | 90.2% | 89.9% | 27.5 M |
| ResNet-50 | 93.6% | 93.5% | 23.6 M |
| Swin-T | 93.6% | 93.4% | 27.5 M |
| ConvNeXt-T | 93.8% | 93.8% | 27.8 M |
| ConvNeXt-T, tuned (30 trials) | **94.0%** | **93.9%** | 27.8 M |

| segmentation | TEST result |
|---|---|
| DeepLabV3-ResNet50 (background, pet, border) | mean IoU **82.1%** (94.5 / 89.6 / 62.1), pixel accuracy 93.9% |
| Mask R-CNN ResNet-50 FPN (pet) | mask AP **83.1%**, box AP 80.2% (0.5:0.95); 98.9% and 98.7% at IoU 0.5 |
| Pet region on the same images | IoU 92.6% (DeepLabV3), 91.3% (Mask R-CNN) |

## Milestone 1 results

TEST accuracy, evaluated once with the settings chosen on VAL (37 classes, chance 2.7%):

| feature set | features | K-NN setting (chosen on VAL) | TEST accuracy | TEST macro-F1 |
|---|---:|---|---:|---:|
| Colour statistics | 90 | K=3, cosine | 6.5% | 6.6% |
| LBP | 170 | K=15, Euclidean | 8.3% | 8.2% |
| GLCM | 60 | K=9, Euclidean | 5.4% | 5.4% |
| HOG | 324 | K=3, cosine | 7.8% | 7.7% |
| Pooled HOG | 144 | K=3, cosine | 7.6% | 7.5% |
| All handcrafted | 788 | K=15, cosine | 12.0% | 11.4% |
| Backbone (frozen Swin-T) | 768 | K=15, cosine | **90.2%** | **89.9%** |
| BoVW (SIFT, 100 words) | 100 | K=9, cosine | 8.7% | 8.2% |
| ALL (the three concatenated) | 1,656 | K=9, cosine | 85.1% | 84.7% |
| ALL + mRMR (k = 100) | 100 | K=9, cosine | 89.0% | 88.7% |

All tables are in [`results/tables/`](results/tables) as CSV, all figures in
[`results/figures/`](results/figures).

## Repository layout

```
src/pets/            library: data and splits, preprocessing, descriptors, backbone, BoVW, K-NN, metrics,
                     fine-tuning (classify.py), segmentation (segment.py), trial records (trials.py)
src/m1_XX_*.py       Milestone 1 pipeline steps, run in order by run_m1.sh
src/m2_XX_*.py       Milestone 2 pipeline steps, run in order by run_m2.sh
tests/               unit tests (descriptors, preprocessing, K-NN and metrics against reference implementations)
splits/              TRAIN / VAL / TEST index files (shared by both milestones)
features/            cached feature matrices (.npy, float32) with labels, and feature_dictionary.json
results/tables/      every table as CSV (Tables 1.1-1.5 and 2.1-2.4, all trials, confusion matrices, ...)
results/figures/     every figure as PNG
results/logs/        settings chosen on VAL, timings, hardware, one record with the full curve per M2 trial
notebooks/           demonstration notebooks (reproduce Tables 1.3 and 2.4 in seconds)
report/              both reports: PDF (IEEE layout), LaTeX templates, references, logos
```

## Setup

Python 3.12. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

or with pip: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`.

## Reproducing Milestone 1

```bash
.venv/bin/python src/m1_00_download.py    # dataset into data/ (about 800 MB, not committed)
./run_m1.sh                               # every step, table, figure and the report PDF
.venv/bin/python -m pytest                # unit tests
```

The full pipeline takes about 7 minutes on an Apple M4 Pro laptop. The backbone uses the GPU through PyTorch MPS or
CUDA when one is available, and the CPU otherwise. Building the PDF needs [Tectonic](https://tectonic-typesetting.github.io)
(`brew install tectonic`), which fetches the LaTeX packages it needs on first use. To run only the
demonstration, which needs the committed `features/` folder but no dataset, run:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/m1_demo.ipynb
```

| step | what it does | splits it reads |
|---|---|---|
| `m1_01_splits` | stratified TRAIN/VAL split of the official trainval list (one contiguous block of image numbers per breed in VAL), image cache | trainval, test lists |
| `m1_02_preprocessing` | preprocessing study, one change at a time, 1-NN (Table 1.1) | TRAIN, VAL |
| `m1_03_handcrafted` | colour, LBP, GLCM, HOG, pooled HOG with the chosen preprocessing | all (extraction only) |
| `m1_04_backbone` | frozen Swin-T features (torchvision, ImageNet-1K weights) | all (extraction only) |
| `m1_05_bovw` | SIFT, k-means vocabulary on TRAIN, vocabulary size chosen on VAL | TRAIN fit, VAL choice |
| `m1_06_feature_matrices` | `features/*.npy` and `feature_dictionary.json` | – |
| `m1_07_knn_grid` | K-NN grid on VAL for the nine feature sets | TRAIN, VAL |
| `m1_08_mrmr` | mRMR on ALL, k chosen on VAL | TRAIN fit, VAL choice |
| `m1_09_evaluate_test` | the single TEST evaluation (Tables 1.2–1.4, confusion matrices) | TEST |
| `m1_10_split_check` | contiguous versus random VAL split (near-duplicate leakage) | TRAIN, VAL, TEST |
| `m1_11_cost` | Table 1.5: time, memory, hardware | VAL (timing only) |
| `m1_12_figures`, `m1_13_report` | figures and the report PDF | – |

## Reproducing Milestone 2

```bash
./run_m2.sh     # needs the dataset, splits/ and features/; about 4 hours on an RTX 3060 12 GB
```

Install the CUDA build of PyTorch for an NVIDIA GPU (see [pytorch.org](https://pytorch.org)). Pretrained weights are
downloaded on first use and checkpoints go to `models/`, which is not committed. A finished trial is skipped when its
record is already in `results/logs/`, so delete the `m2_stage1`, `m2_stage2`, `m2_semantic` and `m2_instance` folders
there to train from scratch. GPU training is not bit-for-bit deterministic, so a rerun differs slightly.

| step | what it does | splits it reads |
|---|---|---|
| `m2_00_checks` | overfits 74 images, trains a head only: checks of the training loop | TRAIN, VAL |
| `m2_01_classifiers` | ResNet-50, Swin-T, ConvNeXt-T: the same 8 trials each | TRAIN fit, VAL choice |
| `m2_02_tuning` | 30-trial random search on the best network (Table 2.4) | TRAIN fit, VAL choice |
| `m2_04_semantic`, `m2_05_instance` | DeepLabV3 and Mask R-CNN, learning rate and epochs chosen on VAL | TRAIN fit, VAL choice |
| `m2_03_evaluate_test`, `m2_06_segmentation_test` | the single TEST evaluations (Tables 2.1-2.4) | TEST |
| `m2_07_error_analysis`, `m2_08_box_noise` | describe the finished results and the trimap quality | TRAIN, VAL, TEST |
| `m2_12_figures`, `m2_13_report` | figures and the report PDF | – |

## Ground rules followed

* Preprocessing filters, histograms, equalisation and stretching, and all handcrafted descriptors are our own NumPy
  code. Libraries are used only for image I/O, resizing, colour conversion and counting. scikit-image appears only in
  the tests, as a reference.
* 1-NN and K-NN use NumPy only. Distances are vectorised, with no loop over pairs, and features are standardised with
  TRAIN statistics.
* Scaling, vocabularies, mRMR and classifiers are fitted on TRAIN only. Every choice is made on VAL. In Milestone 1, TEST labels are
  used for evaluation only in `m1_09_evaluate_test.py`; `m1_10_split_check.py` also reads them, but only to measure
  near-duplicates.
* Milestone 1 uses seed 42 throughout. k-means runs on one thread, so rerunning `run_m1.sh` reproduces every table exactly; only the
  measured times change.

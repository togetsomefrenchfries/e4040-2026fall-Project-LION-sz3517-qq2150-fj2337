sz3517 Shangyi Zhou, qq2150 Qing Qin, fj2337 Fangzhuo Jin<br>
e4040-2026fall-Project-LION-sz3517-qq2150-fj2337

# RepVGG Structural Reparameterization on CIFAR-10 and ImageNet Subsets

**Team LION · ECBM E4040 · Fall 2026**<br>
The second line gives the intended Classroom50 project name. The original Classroom repository was assigned group number 35.

[Project repository](https://github.com/ecbme4040/e4040-2026fall-e4040-2026fall-project-group-35) · [Project report](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf) · [Results notebook](project.ipynb) · [TensorFlow B0 measurements](results/tensorflow_b0/)

## Start here

**[Download all 25 model files from Columbia LionDrive](https://drive.google.com/drive/folders/1zoqZJPEhqdkBIbSOzCiZDlJACsi2hNqn)** · 8 B0 training weight files, 8 fused B0 classifiers and 9 compact checkpoints. On Drive, double underscores separate the folders under `results/`. For example, `tensorflow_b0__cifar10__full__best.weights.h5` corresponds to `results/tensorflow_b0/cifar10/full/best.weights.h5`.

The main reproduction is the 28-block TensorFlow RepVGG-B0. The [report](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf#page=6) and [notebook](project.ipynb) compare four branch configurations on two datasets. All eight sets of [weights and fused classifiers](results/tensorflow_b0/README.md) are in this private repository. No external model download or retraining is needed.

1. From the repository root, use a fresh Python 3.10 environment and run `python -m pip install -r tf_repvgg/requirements.txt`. This environment covers B0 and the results notebook. The earlier compact training scripts have a separate [setup](#setup).
2. Run `python results/tensorflow_b0/check.py` to recompute all eight scores from predictions. For a quick check, only NumPy is needed.
3. Start `jupyter lab project.ipynb`. Run all cells to review the compact baseline, compare B0 with the paper, check the model files and test fusion. Section 6 starts the B0 study. See [training and data instructions](tf_repvgg/README.md) for the optional training runs.
4. See [team contributions](#team-contributions), [file responsibilities](#file-responsibilities) and [development records](DEVELOPMENT.md) for the division of work and the history of the different repositories.

### Earlier eight-block experiment

We compare a compact plain 3x3 Conv-BN-ReLU network to a matched multi-branch RepVGG-style network. Both have two blocks in each of four stages (32, 64, 128, 256 channels). Training uses 45,000 CIFAR-10 samples, a stratified 5,000-image validation split and the official 10,000-image test set. Splits and normalization statistics are stored in `data/cifar10_split.npz`. Source data are downloaded by `tensorflow.keras.datasets.cifar10` from https://www.cs.toronto.edu/~kriz/cifar.html (Keras download mirror).

## TensorFlow replication of the full RepVGG architecture

[TensorFlow implementation and commands](tf_repvgg/README.md) · [Saved measurements](results/tensorflow_b0/) · [Paper, Tables 2, 3 and 6](https://arxiv.org/pdf/2101.03697)

The new TensorFlow/Keras package implements the complete **28-block RepVGG-B0**. Stage depths are 1, 4, 6, 16 and 1. The default model has 224 × 224 inputs and 1,000 outputs. Its deployment graph contains 28 biased 3 × 3 convolutions, no batch normalization or branch additions, and 14,339,048 parameters including the classifier. The package also provides A0–A2, B1–B3 and grouped variants. It requires no PyTorch code or weights.

Run `python -m tf_repvgg.verify` from the repository root to test full-size forward propagation, gradients, conversion and Keras serialization with synthetic inputs. Run `python results/tensorflow_b0/check.py` to verify the separate real-data experiments offline. Pages 6–8 of the current report cover all eight TensorFlow B0 runs, the paired error analysis and deployment checks. We used AI assistance for the B0 implementation and analysis.

### TensorFlow B0 results on the lab accelerator

Our two rows use one training seed (42). The first row is the published reference from [Ding et al., Table 6](https://arxiv.org/pdf/2101.03697#page=8). Compare the effect of each branch within a row because the class counts and training budgets differ. The four configurations share the same training budget within each dataset. The ImageNet subset keeps the original 224 × 224 input and five downsampling steps. The CIFAR-10 adaptation changes the first stride to 1. Both tasks replace the classifier. The standard 1,000-class model was [checked separately on the accelerator](results/tensorflow_b0/verification_dcu.json) with synthetic inputs.

| Evaluation | Plain | + 1×1 only | + Identity only | Full | Full minus plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper, ImageNet-1K, 120 epochs | 72.39% | 73.15% | 74.79% | 75.14% | +2.75 pp |
| CIFAR-10 test, 20 epochs | 52.87% | 70.17% | 83.82% | 81.16% | +28.29 pp |
| 100-class ImageNet subset validation, 10 epochs | 4.70% | 4.56% | 23.12% | 18.31% | +13.61 pp |

We selected the CIFAR-10 checkpoint by validation accuracy and scored it on all 10,000 test images. On the 100-class subset we used the final checkpoint at step 1,000 and excluded four duplicate or overlapping validation images, leaving 4,996. Across all eight runs, fusion preserved 59,984 of 59,984 predicted labels. One seed and shorter schedules limit comparisons with the paper’s ImageNet-1K benchmark.

[Training curves and held-out results](results/tensorflow_b0/accuracy.png) · [Runtime and file checksums](results/tensorflow_b0/environment.json) · [Regenerate the plot](results/tensorflow_b0/plot.py)

**Rebuild the report figures.** Install Matplotlib and NumPy, then run `python results/tensorflow_b0/report_figures.py --out runs/tf/figures` from the repository root. The [analysis script](results/tensorflow_b0/report_figures.py) validates the saved predictions, regenerates Figures 5–9 as vector PDFs and prints the paired counts for Table VIII. The identity-only variant led full B0 in 9 of 10 CIFAR-10 classes and 66 of 100 ImageNet subset classes. Each comparison uses the same held-out images for both models.

## Repository layout

```text
.
|-- E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf
|-- project.ipynb
|-- README.md
|-- requirements.txt
|-- docs/archive/                # Earlier compact-model report
|-- prepare_seed123_ablations.py
|-- data/
|   `-- cifar10_split.npz
|-- src/                         # Preparation, training, fusion and evaluation
|-- tf_repvgg/                   # Full TensorFlow model family, training, fusion and tests
|-- supplement/                  # Separate PyTorch training and verification tools
`-- results/
    |-- baseline_*/              # Plain classifier runs
    |-- repvgg*/                 # Multi-branch runs and fused checkpoint
    |-- ablation_*/              # Branch-removal runs and evaluations
    |-- final_evaluation/        # CIFAR-10 test results
    |-- benchmark/               # CPU inference measurements
    |-- figures/                 # Learning curves
    |-- tensorflow_b0/           # B0 weights, fused models, logs and predictions
    `-- supplement/              # Logs, manifests and per-image predictions
```

## Team contributions

Team LION reported **21 tasks and 72 hours** across four weeks. Each member contributed **24 hours (33.33%)**, consistent with the equal shares in Table X of the report. All three members worked on code, experiments and documentation.

| Member | Reported tasks | Code | GPU experiments and evaluation | Notebook, README and report | Total | Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shangyi Zhou (sz3517) | 7 | 12 h | 4 h | 8 h | 24 h | 33.33% |
| Qing Qin (qq2150) | 7 | 13 h | 4 h | 7 h | 24 h | 33.33% |
| Fangzhuo Jin (fj2337) | 7 | 14 h | 6 h | 4 h | 24 h | 33.33% |
| **Total** | **21** | **39 h** | **14 h** | **19 h** | **72 h** | **100%** |

Jin’s 14 coding hours include the four hours of notebook programming and environment setup in FJ6. His four writing hours cover FJ7.

### Four-week work log

The team reported completing the project over four weeks, from November 23 through December 20, 2026. Each ID represents one reported task.

The dates below are team-reported work periods. They do not establish when a commit reached GitHub. The [file index](#file-responsibilities) maps the team's task IDs to the scripts in this repository. The team log refers to shared modules under `models/`, `utils/` and `scripts/`. This version keeps the individual scripts in `src/` and the original results notebook. The compact-model archive includes the original CIFAR-10 runs and two-model CPU timing. Its separate weight-decay runs and three-model GPU measurements are unavailable. The new 28-block TensorFlow runs have their own logs, weights and timings. Use the file index below for runnable paths. The paths in the work log describe the team’s earlier organization.

#### W1 · 11/23–11/29 · Data and models · 21 h

| Task | Contributor | Work reported by the team | Hours |
| --- | --- | --- | ---: |
| SZ1 | Shangyi Zhou | Separated data loading, splitting and augmentation into `utils/data.py`. | 3 |
| SZ2 | Shangyi Zhou | Built the plain CNN in `models/baseline.py`. | 2 |
| SZ3 | Shangyi Zhou | Updated `scripts/prepare_data.py` to use the shared data pipeline and checked the split statistics. | 2 |
| QQ1 | Qing Qin | Implemented the RepVGG block and configurable branches in `models/repvgg.py`. | 4 |
| QQ2 | Qing Qin | Implemented Conv-BN folding and branch fusion in `models/fusion.py` following [Ding et al., Sec. 3.3](https://arxiv.org/pdf/2101.03697#page=4). | 3 |
| FJ1 | Fangzhuo Jin | Combined four evaluation scripts in `utils/evaluate.py`, moved `prepare_seed123_ablations.py` to `scripts/` and corrected comments in `src/train_repvgg.py`. | 4 |
| FJ2 | Fangzhuo Jin | Added plain baseline timing to `scripts/benchmark.py`. | 3 |

#### W2 · 11/30–12/6 · Training, evaluation and timing · 28 h

| Task | Contributor | Work reported by the team | Hours |
| --- | --- | --- | ---: |
| SZ4 | Shangyi Zhou | Consolidated the training scripts in `scripts/train.py` with `--model`, `--seed` and `--weight_decay`. | 5 |
| SZ5 | Shangyi Zhou | Trained the baseline on GPU with weight decay 1e-4 at seeds 42 and 123 (`results/baseline_wd_seed*/`). | 4 |
| QQ3 | Qing Qin | Updated `scripts/fuse.py` to call `models/fusion.py`. | 3 |
| QQ4 | Qing Qin | Updated `scripts/test_fusion.py` to use the shared modules and documented `models/*.py`. | 3 |
| QQ5 | Qing Qin | Trained RepVGG on GPU with weight decay 1e-4 at both seeds and checked fusion equivalence (`results/repvgg_wd_seed*/` and `results/repvgg_fusion/`). | 4 |
| FJ3 | Fangzhuo Jin | Timed the baseline, unfused RepVGG and fused RepVGG on GPU (`results/benchmark/benchmark_results_gpu.json`). | 3 |
| FJ4 | Fangzhuo Jin | Evaluated the weight-decay runs and recorded test scores in `results/final_evaluation/test_results_wd*.json`. | 3 |
| FJ5 | Fangzhuo Jin | Separated plotting into `utils/plotting.py` and `scripts/plot_training.py` and generated comparison curves (`results/figures/*_wd.png`). | 3 |

#### W3 · 12/7–12/13 · Documentation and notebook · 11 h

| Task | Contributor | Work reported by the team | Hours |
| --- | --- | --- | ---: |
| SZ6 | Shangyi Zhou | Documented the dataset, repository layout and file responsibilities in `README.md`. | 4 |
| QQ6 | Qing Qin | Added a single-block fusion demonstration using the shared modules in `project.ipynb`. | 3 |
| FJ6 | Fangzhuo Jin | Added weight-decay and baseline timing tables to `project.ipynb`, pinned dependencies in `requirements.txt`, updated `.gitignore` and cleaned up temporary benchmark output. | 4 |

#### W4 · 12/14–12/20 · Report and submission · 12 h

| Task | Contributor | Work reported by the team | Hours |
| --- | --- | --- | ---: |
| SZ7 | Shangyi Zhou | Wrote the introduction and dataset sections, compared the paper’s settings with ours and linked the report and repository in `README.md`. | 4 |
| QQ7 | Qing Qin | Wrote the method section, described the study as a scaled-down reproduction and corrected reference [2]. | 4 |
| FJ7 | Fangzhuo Jin | Updated the results and discussion, added the GitHub link and exported [E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf). | 4 |

### File responsibilities

The task IDs identify everyone who contributed to the component, including collaborators who worked on other files.

| File | Responsible member(s) | Related tasks | Work in this checkout |
| --- | --- | --- | --- |
| [`src/prepare_data.py`](src/prepare_data.py) | Shangyi Zhou | SZ1, SZ3 | Stratified CIFAR-10 split and training-set channel statistics |
| [`src/train_baseline_symmetric.py`](src/train_baseline_symmetric.py) | Shangyi Zhou | SZ1, SZ2, SZ4, SZ5 | Symmetrically padded plain CNN and seed-42 training |
| [`src/train_baseline_seed123.py`](src/train_baseline_seed123.py) | Shangyi Zhou | SZ1, SZ2, SZ4, SZ5 | Plain CNN training with seed 123 on the fixed split |
| [`src/train_repvgg.py`](src/train_repvgg.py) | Qing Qin | QQ1, FJ1, SZ4, QQ5 | Multi-branch RepVGG-style network and seed-42 training |
| [`src/train_repvgg_seed123.py`](src/train_repvgg_seed123.py) | Qing Qin | QQ1, SZ4, QQ5 | Multi-branch RepVGG-style network and seed-123 training |
| [`src/fuse_repvgg.py`](src/fuse_repvgg.py) | Qing Qin | QQ2, QQ3, QQ5 | Convolution and batch-normalization folding, branch fusion and model export |
| [`prepare_seed123_ablations.py`](prepare_seed123_ablations.py) | Fangzhuo Jin | FJ1 | Preparation of the two seed-123 ablation training scripts |
| [`src/train_ablation_no_1x1_seed42.py`](src/train_ablation_no_1x1_seed42.py) | Fangzhuo Jin | QQ1, SZ4 | Branch ablation without the 1x1 convolution, seed 42 |
| [`src/train_ablation_no_1x1_seed123.py`](src/train_ablation_no_1x1_seed123.py) | Fangzhuo Jin | QQ1, FJ1, SZ4 | Branch ablation without the 1x1 convolution, seed 123 |
| [`src/train_no_identity.py`](src/train_no_identity.py) | Fangzhuo Jin | QQ1, SZ4 | Branch ablation without the identity path, seed 42 |
| [`src/train_ablation_no_identity_seed123.py`](src/train_ablation_no_identity_seed123.py) | Fangzhuo Jin | QQ1, FJ1, SZ4 | Branch ablation without the identity path, seed 123 |
| [`src/evaluate_test.py`](src/evaluate_test.py) | Fangzhuo Jin | FJ1, FJ4 | Seed-42 test evaluation of the plain, multi-branch and fused classifiers |
| [`src/evaluate_seed123.py`](src/evaluate_seed123.py) | Fangzhuo Jin | FJ1, FJ4 | Seed-123 test evaluation of the plain and multi-branch classifiers |
| [`src/evaluate_ablations.py`](src/evaluate_ablations.py) | Fangzhuo Jin | FJ1, FJ4 | Test accuracy for the seed-42 branch ablations |
| [`src/evaluate_ablations_seed123.py`](src/evaluate_ablations_seed123.py) | Fangzhuo Jin | FJ1, FJ4 | Test accuracy for the seed-123 branch ablations |
| [`src/test_repvgg_fusion.py`](src/test_repvgg_fusion.py) | Qing Qin | QQ4 | Numerical equivalence tests for individual blocks before and after fusion |
| [`src/benchmark_repvgg.py`](src/benchmark_repvgg.py) | Fangzhuo Jin | FJ2, FJ3 | CPU inference latency and throughput measurement |
| [`src/plot_training.py`](src/plot_training.py) | Fangzhuo Jin | FJ5 | Training and validation accuracy and loss figures |
| [`project.ipynb`](project.ipynb) | Qing Qin and Fangzhuo Jin | QQ6, FJ6 | Zhou supplied the baseline and data protocol, Qin the model and conversion, and Jin the evaluation and figures |
| [`E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf`](E4040.2026Fall.LION.report.fj2337.qq2150.sz3517.pdf) and [`README.md`](README.md) | Team LION | SZ6, SZ7, QQ7, FJ7 | Zhou documented the project and dataset, Qin described the method and Jin covered results and discussion. |
| [`requirements.txt`](requirements.txt) and [`.gitignore`](.gitignore) | Fangzhuo Jin | FJ6 | Dependencies and local file exclusions |

The split, weights, logs and figures are generated artifacts. The public RepVGG model is credited below. The reference adapter and supplemental training scripts are separate from the core TensorFlow code.

### B0 file guide

| File | Purpose |
| --- | --- |
| [Package entry point](tf_repvgg/__init__.py) and [model.py](tf_repvgg/model.py) | Construct the stages and branches, fold BN and export a single-path graph. |
| [data.py](tf_repvgg/data.py) and [train.py](tf_repvgg/train.py) | Prepare CIFAR-10 or local ImageNet folders, train, select a checkpoint and compare predictions. |
| [test_model.py](tf_repvgg/test_model.py) and [verify.py](tf_repvgg/verify.py) | Test branch layouts and the 1,000-class graph with synthetic inputs. |
| [check.py](results/tensorflow_b0/check.py) and [checkpoint manifest](results/tensorflow_b0/checkpoints.json) | Audit saved predictions and locate the hashes used by the notebook. |
| [plot.py](results/tensorflow_b0/plot.py) and [report_figures.py](results/tensorflow_b0/report_figures.py) | Generate the score overview and report figures 5–9. |

## Archived experiments outside the current report

**Verify archived results** with `python supplement/verify.py` from the root. This requires NumPy only and checks the original supplementary tables against the per-image predictions and matching training epochs. The [supplementary guide](supplement/README.md) lists each training and data preparation script, its inputs and commands for fresh runs. Use the [separate PyTorch dependencies](supplement/requirements.txt) for those runs. No ImageNet download is triggered by the notebook or verifier.

The earlier PyTorch experiments are retained here for provenance. Their scores, seeds and training budgets are separate from the current TensorFlow report. The [earlier compact-model report](docs/archive/final_report.pdf) is archived for reference. The independent implementation retained B0's 28 blocks. The 32-pixel models use first-layer stride 1. The 224-pixel models retain all five stride-2 stage entries. Every supplementary run started from random initialization.

| Completed comparison | Plain Top-1 | Full Top-1 | Difference |
| --- | ---: | ---: | ---: |
| Compact Keras, CIFAR-10 test, 50 epochs | 89.75% | 88.42% | -1.33 pp |
| B0, CIFAR-10 test, 20 epochs | 68.140% | 86.025% | +17.885 pp |
| B0, custom ImageNet 100-class validation, 60 epochs | 24.14% | 48.00% | +23.86 pp |

Each row averages seeds 42 and 123. The rows use different training settings. On the custom subset the strongest variant retained the identity branch and omitted the 1×1 branch (50.62%). See the [20-epoch CIFAR-10 records](results/supplement/cifar10_20epochs.csv), [1,000-step size comparison](results/supplement/imagenet100_1000steps.csv) and [60-epoch ablations](results/supplement/imagenet100_60epochs.csv). The 100 classes were sampled from available [ImageNet](https://www.image-net.org/) files. The [selection](results/supplement/selection.json) records local shard filenames. Four [duplicate or overlapping](results/supplement/duplicates.json) validation files were excluded from the main 4,996-image analysis. Raw metrics use all 5,000 images.

The authors' [MIT-licensed RepVGG code at eae7c520](https://github.com/DingXiaoH/RepVGG/tree/eae7c5204001eaf195bbe2ee72fb6a37855cce33) supplied the full B0 constructor and deployment conversion. Both implementations used the same external training loop. The author-model runs stopped before validation. [Matched training records](results/supplement/matched_training.csv) give mean training Top-1 of 14.06% versus 14.68% at epoch 9 on the custom subset, and 31.73% versus 32.35% at epoch 6 on [Tiny ImageNet](https://cs231n.stanford.edu/tiny-imagenet-200.zip), with the authors' model listed first. No paired CIFAR training runs started.

For each seed, use the two 50-update windows ending at steps 850 and 900 in the [independent](results/supplement/imagenet100_history.json) and [interrupted](results/supplement/stopped.json) histories to calculate the epoch-9 training mean. Tiny ImageNet uses the entry at step 2,346. Average the two seeds within each implementation. [Initialization checks](results/supplement/preflight.json) and [weight-transfer results](results/supplement/transfers.json) test equivalence separately. Transferring two independent checkpoints to the authors' model yielded identical predictions in 128 of 128 comparisons on the same 64 images.

The earlier results can be verified without retraining. The installation and reproduction commands below cover the original TensorFlow experiments.

## Review the results

Open [project.ipynb](project.ipynb) from this directory and run all cells with a Python 3 Jupyter kernel. This reads local files only. It checks eight training logs against their summaries, calculates paired test differences and sample standard deviations, displays the learning curves, and compares fusion agreement and CPU latency. It does not run inference or change checkpoints.

| Path | Contents |
| --- | --- |
| `data/cifar10_split.npz` | Fixed split indices and channel statistics |
| `src/` | Data preparation, training, conversion, testing, timing and plotting |
| `results/baseline_symmetric/`, `results/repvgg/` | Seed-42 main runs |
| `results/*_seed123/`, `results/ablation_*_seed42/` | Replications and ablations |
| `results/final_evaluation/`, `results/ablation_evaluation/` | Test metrics for both seeds |
| `results/repvgg_fusion/` | Converted checkpoint and validation agreement |
| `results/benchmark/`, `results/figures/` | CPU timing records and seed-42 plots |

## Setup

This section covers the earlier eight-block model only. Its recorded environment was Windows, Python 3.13 and TensorFlow 2.22.0 CPU. For B0 and the full notebook use [Start here](#start-here). Install `pip install -r requirements.txt`; keep this environment separate from the B0 one. Execute all commands from this repository's root directory. Some training commands take around an hour each on the original CPU.

**Important:** training, fusion, evaluation and plotting scripts write into `results/` and may overwrite supplied files. Copy this repository first to retain recorded results. Random seeds do not guarantee bit-identical training across machines.

## Reproduction

1. `python src/prepare_data.py` regenerates the seed-42 stratified split and statistics.
2. `python src/train_baseline_symmetric.py` and `python src/train_repvgg.py` train the seed-42 models. The `*_seed123.py` files repeat the training with seed 123 and the same data split. Training is 50 epochs, batch size 64, SGD momentum 0.9, cosine decay from learning rate 0.01, random crops and horizontal flips.
3. `python src/test_repvgg_fusion.py` tests isolated blocks; `python src/fuse_repvgg.py` fuses the seed-42 model and verifies validation predictions.
4. `python src/evaluate_test.py` evaluates seed-42 models, and `python src/evaluate_seed123.py` evaluates seed-123 models. Both use checkpoints selected by validation accuracy.
5. `python src/train_ablation_no_1x1_seed42.py` and `python src/train_no_identity.py` train exploratory seed-42 ablations; `python src/evaluate_ablations.py` evaluates them. The corresponding seed-123 training scripts are `src/train_ablation_no_1x1_seed123.py` and `src/train_ablation_no_identity_seed123.py`; evaluate them using `python src/evaluate_ablations_seed123.py`. Test results were examined before these experiments, so treat the ablations as exploratory.
6. `python src/benchmark_repvgg.py` benchmarks original and fused seed-42 graphs on the same CPU with float32, warmup, 100 repeated runs and batch sizes 1 and 64. `python src/plot_training.py` makes the seed-42 curves.

To reproduce the oneDNN-disabled timing in a separate copy, run `python -c "import os, runpy; os.environ['TF_ENABLE_ONEDNN_OPTS']='0'; runpy.run_path('src/benchmark_repvgg.py', run_name='__main__')"` from the repository root. This sets the flag before importing TensorFlow. The script writes `benchmark_results.json`. The notebook uses the archived files ending in `_first.json`, `_second.json` and `_onednn_off.json`.

## Recorded results

| Model | Seed 42 | Seed 123 | Mean test accuracy | Sample SD (pp) |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 89.87% | 89.63% | 89.75% | 0.17 |
| RepVGG | 88.48% | 88.36% | 88.42% | 0.08 |
| Remove 1x1 branch | 89.47% | 88.51% | 88.99% | 0.68 |
| Remove identity branch | 89.00% | 89.15% | 89.08% | 0.11 |

The full model averaged 1.33 percentage points below the baseline. The SD describes two seeds on one split. Mean elapsed training and validation time was 50.78 minutes for the baseline and 78.23 minutes for the full model. The runs were recorded separately under variable system load.

With oneDNN disabled, fusion reduced median latency relative to the unfused checkpoint by 22.55% at batch size 1 and 27.18% at batch size 64. This benchmark did not time the plain baseline.

For seed 42, fused and unfused RepVGG agree on all 10,000 test predictions, with maximum absolute logit difference 0.00001907. This is an empirical check, not a guarantee for all inputs.

The benchmark JSONs in `results/benchmark/` preserve both default-oneDNN runs and a run with `TF_ENABLE_ONEDNN_OPTS=0`; the default batch-1 latency was unexpectedly high, and its cause is unresolved. Compare original and fused latencies only within the same setting. Throughput is batch size divided by median batch latency, including conversion of outputs to NumPy.

`results/` contains checkpoints, logs, summary JSONs and figures. Model weights are under GitHub's 100 MB individual-file limit. CIFAR-10 is downloaded, not stored in the repository. `project.ipynb` is the main results notebook; compact scripts are in `src/` and the B0 implementation is in `tf_repvgg/`.

## References

- X. Ding et al., *RepVGG: Making VGG-style ConvNets Great Again*, CVPR 2021, https://arxiv.org/abs/2101.03697; reference implementation https://github.com/DingXiaoH/RepVGG.
- A. Krizhevsky et al., CIFAR-10, https://www.cs.toronto.edu/~kriz/cifar.html.

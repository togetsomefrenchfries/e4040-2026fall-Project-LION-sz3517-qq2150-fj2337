sz3517 Shangyi Zhou, qq2150 Qing Qin, fj2337 Fangzhuo Jin<br>
e4040-2026fall-Project-LION-sz3517-qq2150-fj2337

# RepVGG Structural Reparameterization on CIFAR-10 and ImageNet Subsets

**Team LION · ECBM E4040 · Fall 2026**<br>
The second line gives the intended Classroom50 project name. The GitHub repository retains its automatically assigned group number 35.

[GitHub repository](https://github.com/ecbme4040/e4040-2026fall-e4040-2026fall-project-group-35) · [Project report](E4040.2026Fall.LION.report.sz3517.qq2150.fj2337.pdf) · [Results notebook](project.ipynb) · [Supplementary measurements](results/supplement/)

We compare a compact plain 3x3 Conv-BN-ReLU network to a matched multi-branch RepVGG-style network. Both have two blocks in each of four stages (32, 64, 128, 256 channels). Training uses 45,000 CIFAR-10 samples, a stratified 5,000-image validation split and the official 10,000-image test set. Splits and normalization statistics are stored in `data/cifar10_split.npz`. Source data are downloaded by `tensorflow.keras.datasets.cifar10` from https://www.cs.toronto.edu/~kriz/cifar.html (Keras download mirror).

## Repository layout

```text
.
|-- E4040.2026Fall.LION.report.sz3517.qq2150.fj2337.pdf
|-- project.ipynb
|-- README.md
|-- requirements.txt
|-- prepare_seed123_ablations.py
|-- data/
|   `-- cifar10_split.npz
|-- src/                         # Preparation, training, fusion and evaluation
|-- supplement/                  # Separate PyTorch training and verification tools
`-- results/
    |-- baseline_*/              # Plain classifier runs
    |-- repvgg*/                 # Multi-branch runs and fused checkpoint
    |-- ablation_*/              # Branch-removal runs and evaluations
    |-- final_evaluation/        # CIFAR-10 test results
    |-- benchmark/               # CPU inference measurements
    |-- figures/                 # Learning curves
    `-- supplement/              # Logs, manifests and per-image predictions
```

## Team contributions

Table X of the current report credits each member with one third of the original project (33.3% rounded). The [four-week work plan](#four-week-work-plan) estimates the hours for the next round of work separately.

| Member | Share | Work and code | Report sections |
| --- | ---: | --- | --- |
| Shangyi Zhou (sz3517) | 33.3% | Preprocessing, fixed split and plain CNN training | Introduction, problem formulation, dataset and baseline |
| Qing Qin (qq2150) | 33.3% | Multi-branch model, reparameterization and fusion | Paper review, related work, architecture and fusion |
| Fangzhuo Jin (fj2337) | 33.3% | Evaluation, ablations, equivalence tests, CPU timing and visualization | Results, discussion, limitations, conclusion, figures and tables |

### Four-week work plan

**December 21, 2026 – January 17, 2027.** Each row below describes one planned commit. The estimates cover 64 hours across 20 tasks. The [recorded submissions](#recorded-submissions) section lists the actual Git history separately. Paths in the plan include proposed files and outputs. The current run instructions still refer to the existing code.

| Member | Planned commits | Estimated hours | Share of planned hours |
| --- | ---: | ---: | ---: |
| Shangyi Zhou (sz3517) | 6 | 20 | 31.25% |
| Qing Qin (qq2150) | 6 | 20 | 31.25% |
| Fangzhuo Jin (fj2337) | 8 | 24 | 37.50% |
| **Total** | **20** | **64** | **100%** |

**Merge order.** Merge the Week 1 model and data utilities before starting Week 2 training and evaluation. In Week 3, Qing Qin merges the notebook demonstration before Fangzhuo Jin edits the same notebook.

**Final week.** Each member should verify authorship, add an accurate declaration to the files or sections they wrote and personally upload the final PDF to CourseWorks. Keep the course-named PDF in the repository root.

#### W1 · Shared data and model code · 19 h

2026-12-21 to 2026-12-27

| Task | Assigned member | Planned change | Target files or outputs | Hours |
| --- | --- | --- | --- | ---: |
| SZ1 | Shangyi Zhou | Extract CIFAR-10 loading, splitting and augmentation. | `utils/data.py` | 3 |
| SZ2 | Shangyi Zhou | Extract the plain CNN builder. | `models/baseline.py` | 2 |
| QQ1 | Qing Qin | Implement selectable 1×1 and identity branches in the shared RepVGG block and model. | `models/repvgg.py` | 4 |
| QQ2 | Qing Qin | Move Conv-BN folding and branch fusion out of `src/fuse_repvgg.py`. Cite [Ding et al., §3.3](https://arxiv.org/pdf/2101.03697). | `models/fusion.py` | 3 |
| FJ1 | Fangzhuo Jin | Consolidate `src/evaluate_*.py`, relocate the ablation helper and correct the comments in `src/train_repvgg.py`. | `utils/evaluate.py`, `scripts/prepare_seed123_ablations.py` | 4 |
| FJ2 | Fangzhuo Jin | Adapt the CPU timing script to include the independently trained plain model. | `scripts/benchmark.py` | 3 |

#### W2 · Training, evaluation and timing · 23 h

2026-12-28 to 2027-01-03

| Task | Assigned member | Planned change | Target files or outputs | Hours |
| --- | --- | --- | --- | ---: |
| SZ3 | Shangyi Zhou | Unify the existing `src/train_*.py` entry points. Support `--model`, `--seed` and `--weight_decay`. | `scripts/train.py` | 5 |
| SZ4 | Shangyi Zhou | Retrain the plain CNN on GPU with weight decay 1e-4 and seeds 42 and 123. | `results/baseline_wd_seed42/`, `results/baseline_wd_seed123/` | 3 |
| QQ3 | Qing Qin | Port the block equivalence tests and document the new model modules. | `scripts/test_fusion.py`, `models/*.py` | 3 |
| QQ4 | Qing Qin | Retrain RepVGG on GPU with weight decay 1e-4 and both seeds. Check fusion equivalence. | `results/repvgg_wd_seed42/`, `results/repvgg_wd_seed123/`, `results/repvgg_fusion/` | 4 |
| FJ3 | Fangzhuo Jin | Time plain, unfused and fused inference on the same GPU. | `results/benchmark/benchmark_results_gpu.json` | 3 |
| FJ4 | Fangzhuo Jin | Evaluate both weight-decay runs and publish their learning curves. | `results/final_evaluation/test_results_wd*.json`, `results/figures/*_wd.png` | 3 |
| FJ7 | Fangzhuo Jin | Extract reusable plots for multiple runs from `src/plot_training.py`. | `utils/plotting.py`, `scripts/plot_training.py` | 2 |

#### W3 · Documentation and notebook · 11 h

2027-01-04 to 2027-01-10

| Task | Assigned member | Planned change | Target files or outputs | Hours |
| --- | --- | --- | --- | ---: |
| SZ5 | Shangyi Zhou | Document every file, dataset and directory in the reorganized repository. | `README.md` | 3 |
| QQ5 | Qing Qin | Import the shared model modules and demonstrate fusion on one block. | `project.ipynb` | 3 |
| FJ5 | Fangzhuo Jin | Add weight-decay results and the three-model inference table after QQ5 merges. | `project.ipynb` | 3 |
| FJ8 | Fangzhuo Jin | Pin dependency versions, ignore temporary outputs and retire the redundant `results/benchmark/benchmark_results.json`. | `requirements.txt`, `.gitignore` | 2 |

#### W4 · Report and submission · 11 h

2027-01-11 to 2027-01-17

| Task | Assigned member | Planned change | Target files or outputs | Hours |
| --- | --- | --- | --- | ---: |
| SZ6 | Shangyi Zhou | Revise the introduction and dataset sections. Compare the paper’s settings with ours in a table. Link the report and repository. | Report source, `README.md` | 4 |
| QQ6 | Qing Qin | Revise the method section, describe the study as a scaled-down reproduction and correct reference [2]. | Report source | 3 |
| FJ6 | Fangzhuo Jin | Integrate verified results into Results and Discussion, add the GitHub link and export the course-named PDF. | [Project PDF](E4040.2026Fall.LION.report.sz3517.qq2150.fj2337.pdf) | 4 |

### Recorded submissions

The original project files were imported by **JinFangZhuo (Fangzhuo Jin, fj2337)** on **December 20, 2026**, Eastern time (UTC−05:00). The contributor listed in a file header identifies its assigned work. A contributor can differ from the Git submitter. This repository has no separate original commits by Zhou or Qin from which to establish their submission dates.

| First commit time (ET) | Commit | Files introduced |
| --- | --- | --- |
| 19:18:10 | [8884505](https://github.com/ecbme4040/e4040-2026fall-e4040-2026fall-project-group-35/commit/8884505bcd4961b83aba04e29b009dc5aa293cc2) | Split, preprocessing, baseline scripts and checkpoints |
| 19:18:16 | [0930e54](https://github.com/ecbme4040/e4040-2026fall-e4040-2026fall-project-group-35/commit/0930e542fa4f271d0bf6dce5d594125eeaf593b5) | Multi-branch training scripts and checkpoints |
| 19:18:16 | [2fd94de](https://github.com/ecbme4040/e4040-2026fall-e4040-2026fall-project-group-35/commit/2fd94de80c5d46e82b9151d7c66d20aea8c1e9f3) | Fusion, equivalence and test evaluation |
| 19:18:18 | [d58d3ba](https://github.com/ecbme4040/e4040-2026fall-e4040-2026fall-project-group-35/commit/d58d3ba5698dd39c0f6fd363031e4c6069cbf948) | Ablation preparation, training and evaluation |
| 19:18:18 | [b5c40b5](https://github.com/ecbme4040/e4040-2026fall-e4040-2026fall-project-group-35/commit/b5c40b5763c2b1e867e02850fbcb2dc32f306dcb) | CPU benchmarks and learning curves |
| 19:18:19 | [b20209c](https://github.com/ecbme4040/e4040-2026fall-e4040-2026fall-project-group-35/commit/b20209ce7122f87f1b62d61a431191d3796e5c08) | Supplementary records |
| 19:18:19 | [43c88b0](https://github.com/ecbme4040/e4040-2026fall-e4040-2026fall-project-group-35/commit/43c88b05828832be42dbcbd20da5d3c20f4b6407) | Report, notebook and project README |
| 19:55:35 | [215f1e9](https://github.com/ecbme4040/e4040-2026fall-e4040-2026fall-project-group-35/commit/215f1e9b9c77c2c82d846f67a3cf34eec9cc0839) | Supplementary PyTorch scripts, dependencies, archived predictions and offline verifier |

The core file headers record the first commit in this repository and the responsibilities in the report. The attribution comments and documentation used AI assistance. Each contributor must personally verify any declaration about the origin of their code. The supplemental PyTorch scripts are AI-assisted and carry separate provenance notices.

### File responsibilities

| File | Contributor | Work |
| --- | --- | --- |
| [`src/prepare_data.py`](src/prepare_data.py) | Shangyi Zhou | Stratified CIFAR-10 split and training-set channel statistics |
| [`src/train_baseline_symmetric.py`](src/train_baseline_symmetric.py) | Shangyi Zhou | Symmetrically padded plain CNN and seed-42 training |
| [`src/train_baseline_seed123.py`](src/train_baseline_seed123.py) | Shangyi Zhou | Plain CNN training with seed 123 on the fixed split |
| [`src/train_repvgg.py`](src/train_repvgg.py) | Qing Qin | Multi-branch RepVGG-style network and seed-42 training |
| [`src/train_repvgg_seed123.py`](src/train_repvgg_seed123.py) | Qing Qin | Multi-branch RepVGG-style network and seed-123 training |
| [`src/fuse_repvgg.py`](src/fuse_repvgg.py) | Qing Qin | Convolution and batch-normalization folding, branch fusion and model export |
| [`prepare_seed123_ablations.py`](prepare_seed123_ablations.py) | Fangzhuo Jin | Preparation of the two seed-123 ablation training scripts |
| [`src/train_ablation_no_1x1_seed42.py`](src/train_ablation_no_1x1_seed42.py) | Fangzhuo Jin | Branch ablation without the 1x1 convolution, seed 42 |
| [`src/train_ablation_no_1x1_seed123.py`](src/train_ablation_no_1x1_seed123.py) | Fangzhuo Jin | Branch ablation without the 1x1 convolution, seed 123 |
| [`src/train_no_identity.py`](src/train_no_identity.py) | Fangzhuo Jin | Branch ablation without the identity path, seed 42 |
| [`src/train_ablation_no_identity_seed123.py`](src/train_ablation_no_identity_seed123.py) | Fangzhuo Jin | Branch ablation without the identity path, seed 123 |
| [`src/evaluate_test.py`](src/evaluate_test.py) | Fangzhuo Jin | Seed-42 test evaluation of the plain, multi-branch and fused classifiers |
| [`src/evaluate_seed123.py`](src/evaluate_seed123.py) | Fangzhuo Jin | Seed-123 test evaluation of the plain and multi-branch classifiers |
| [`src/evaluate_ablations.py`](src/evaluate_ablations.py) | Fangzhuo Jin | Test accuracy for the seed-42 branch ablations |
| [`src/evaluate_ablations_seed123.py`](src/evaluate_ablations_seed123.py) | Fangzhuo Jin | Test accuracy for the seed-123 branch ablations |
| [`src/test_repvgg_fusion.py`](src/test_repvgg_fusion.py) | Fangzhuo Jin | Numerical equivalence tests for individual blocks before and after fusion |
| [`src/benchmark_repvgg.py`](src/benchmark_repvgg.py) | Fangzhuo Jin | CPU inference latency and throughput measurement |
| [`src/plot_training.py`](src/plot_training.py) | Fangzhuo Jin | Training and validation accuracy and loss figures |
| [`project.ipynb`](project.ipynb) | Team LION | Zhou supplied the baseline and data protocol, Qin the model and conversion, and Jin the evaluation and figures |
| [`E4040.2026Fall.LION.report.sz3517.qq2150.fj2337.pdf`](E4040.2026Fall.LION.report.sz3517.qq2150.fj2337.pdf) and [`README.md`](README.md) | Team LION | Report and documentation organized by the contributions above |

The split, weights, logs and figures are generated artifacts. The public RepVGG model is credited below. The reference adapter and supplemental training scripts are separate from the core TensorFlow code.

## Additional experiments

**Verify archived results** with `python supplement/verify.py` from the root. This requires NumPy only and checks Tables VI–IX against the per-image predictions and matching training epochs. The [supplementary guide](supplement/README.md) lists each training and data preparation script, its inputs and commands for fresh runs. Use the [separate PyTorch dependencies](supplement/requirements.txt) for those runs. No ImageNet download is triggered by the notebook or verifier.

The [report](E4040.2026Fall.LION.report.sz3517.qq2150.fj2337.pdf) separates original paper values, completed local evaluations and interrupted training. Pages 6 and 7 cover the supplementary work. The independent implementation retained B0's 28 blocks. The 32-pixel models use first-layer stride 1. The 224-pixel models retain all five stride-2 stage entries. Every supplementary run started from random initialization.

| Completed comparison | Plain Top-1 | Full Top-1 | Difference |
| --- | ---: | ---: | ---: |
| Compact Keras, CIFAR-10 test, 50 epochs | 89.75% | 88.42% | -1.33 pp |
| B0, CIFAR-10 test, 20 epochs | 68.140% | 86.025% | +17.885 pp |
| B0, custom ImageNet 100-class validation, 60 epochs | 24.14% | 48.00% | +23.86 pp |

Each row averages seeds 42 and 123. The rows use different training settings. On the custom subset the strongest variant retained the identity branch and omitted the 1×1 branch (50.62%). See the [20-epoch CIFAR-10 records](results/supplement/cifar10_20epochs.csv), [1,000-step size comparison](results/supplement/imagenet100_1000steps.csv) and [60-epoch ablations](results/supplement/imagenet100_60epochs.csv). The 100 classes were sampled from available [ImageNet](https://www.image-net.org/) files. The [selection](results/supplement/selection.json) records local shard filenames. Four [duplicate or overlapping](results/supplement/duplicates.json) validation files were excluded from the main 4,996-image analysis. Raw metrics use all 5,000 images.

The authors' [MIT-licensed RepVGG code at eae7c520](https://github.com/DingXiaoH/RepVGG/tree/eae7c5204001eaf195bbe2ee72fb6a37855cce33) supplied the full B0 constructor and deployment conversion. Both implementations used the same external training loop. The author-model runs stopped before validation. [Matched training records](results/supplement/matched_training.csv) give mean training Top-1 of 14.06% versus 14.68% at epoch 9 on the custom subset, and 31.73% versus 32.35% at epoch 6 on [Tiny ImageNet](https://cs231n.stanford.edu/tiny-imagenet-200.zip), with the authors' model listed first. No paired CIFAR training runs started.

For each seed, use the two 50-update windows ending at steps 850 and 900 in the [independent](results/supplement/imagenet100_history.json) and [interrupted](results/supplement/stopped.json) histories to calculate the epoch-9 training mean. Tiny ImageNet uses the entry at step 2,346. Average the two seeds within each implementation. [Initialization checks](results/supplement/preflight.json) and [weight-transfer results](results/supplement/transfers.json) test equivalence separately. Transferring two independent checkpoints to the authors' model yielded identical predictions in 128 of 128 comparisons on the same 64 images.

The notebook summarizes these archived measurements without retraining. The installation and reproduction commands below cover the original TensorFlow experiments.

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

Tested environment: Windows, Python 3.13, TensorFlow 2.22.0 CPU. Install `pip install -r requirements.txt`; use `jupyter lab` or another Jupyter frontend to open `project.ipynb`. Execute all commands from this repository's root directory. Some training commands take around an hour each on the original CPU.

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

`results/` contains checkpoints, logs, summary JSONs and figures. Model weights are under GitHub's 100 MB individual-file limit. CIFAR-10 is downloaded, not stored in the repository. `project.ipynb` is the main results notebook; executable Python scripts reside in `src/`.

## References

- X. Ding et al., *RepVGG: Making VGG-style ConvNets Great Again*, CVPR 2021, https://arxiv.org/abs/2101.03697; reference implementation https://github.com/DingXiaoH/RepVGG.
- A. Krizhevsky et al., CIFAR-10, https://www.cs.toronto.edu/~kriz/cifar.html.

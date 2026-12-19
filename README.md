# RepVGG Structural Reparameterization on CIFAR-10

Team LION · ECBM E4040

We compare a compact plain 3x3 Conv-BN-ReLU network to a matched multi-branch RepVGG-style network. Both have two blocks in each of four stages (32, 64, 128, 256 channels). Training uses 45,000 CIFAR-10 samples, a stratified 5,000-image validation split and the official 10,000-image test set. Splits and normalization statistics are stored in `data/cifar10_split.npz`. Source data are downloaded by `tensorflow.keras.datasets.cifar10` from https://www.cs.toronto.edu/~kriz/cifar.html (Keras download mirror).

## Team contributions

| Member | Work and Code Contribution | Report Contribution |
| --- | --- | --- |
| Shangyi Zhou (sz3517) | CIFAR-10 preprocessing, stratified data splitting, data augmentation, shared training pipeline, baseline CNN implementation and training, and learning curve visualization. (33.33%) | Introduction, problem formulation, dataset preprocessing, baseline architecture, training protocol, and training performance analysis. (33.33%) |
| Qing Qin (qq2150) | RepVGG-style architecture implementation and training, structural reparameterization, batch normalization folding, branch fusion, and block-level equivalence testing. (33.33%) | Original paper review, related work, RepVGG architecture, mathematical derivation of structural reparameterization, and fusion methodology. (33.33%) |
| Fangzhuo Jin (fj2337) | Branch ablation experiments, test-set evaluation, full-model equivalence verification, inference benchmarking, and experimental result aggregation. (33.33%) | Experimental workflow, classification results, ablation analysis, fusion evaluation, inference performance, and comparison with the original paper. (33.33%) |

Team members shared their work with Qing Qin over WeChat, and Qing assembled the project in the team repository. See [contributions by file](CONTRIBUTIONS.md) for source lines, experiment results and report sections, [Table VI](final_report.pdf#page=6) for the contribution shares, and the [development history](DEVELOPMENT.md) for dated commits and model checkpoints.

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

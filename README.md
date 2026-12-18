# RepVGG Structural Reparameterization on CIFAR-10

Team LION · ECBM E4040

We compare a compact plain 3x3 Conv-BN-ReLU network to a matched multi-branch RepVGG-style network. Both have two blocks in each of four stages (32, 64, 128, 256 channels). Training uses 45,000 CIFAR-10 samples, a stratified 5,000-image validation split and the official 10,000-image test set. Splits and normalization statistics are stored in `data/cifar10_split.npz`. Source data are downloaded by `tensorflow.keras.datasets.cifar10` from https://www.cs.toronto.edu/~kriz/cifar.html (Keras download mirror).

## Repository layout

| Path | Contents |
| --- | --- |
| `data/cifar10_split.npz` | Fixed split indices and channel statistics |
| `src/` | Data preparation, training, conversion, testing, timing and plotting |
| `results/baseline_symmetric/`, `results/repvgg/` | Seed-42 main runs |
| `results/*_seed123/`, `results/ablation_*_seed42/` | Replications and ablations |
| `results/final_evaluation/`, `results/ablation_evaluation/` | Test metrics |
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
5. `python src/train_ablation_no_1x1_seed42.py` and `python src/train_no_identity.py` train exploratory seed-42 ablations; `python src/evaluate_ablations.py` evaluates them.
6. `python src/benchmark_repvgg.py` benchmarks original and fused seed-42 graphs on the same CPU with float32, warmup, 100 repeated runs and batch sizes 1 and 64. `python src/plot_training.py` makes the seed-42 curves.

To reproduce the oneDNN-disabled timing in a separate copy, run `python -c "import os, runpy; os.environ['TF_ENABLE_ONEDNN_OPTS']='0'; runpy.run_path('src/benchmark_repvgg.py', run_name='__main__')"` from the repository root. This sets the flag before importing TensorFlow.

# RepVGG Structural Reparameterization on CIFAR-10

Team LION · ECBM E4040

We compare a compact plain 3x3 Conv-BN-ReLU network to a matched multi-branch RepVGG-style network. Both have two blocks in each of four stages (32, 64, 128, 256 channels). Training uses 45,000 CIFAR-10 samples, a stratified 5,000-image validation split and the official 10,000-image test set. Splits and normalization statistics are stored in `data/cifar10_split.npz`. Source data are downloaded by `tensorflow.keras.datasets.cifar10` from https://www.cs.toronto.edu/~kriz/cifar.html (Keras download mirror).

## Setup

Tested environment: Windows, Python 3.13, TensorFlow 2.22.0 CPU. Install `pip install -r requirements.txt`. Execute all commands from this repository's root directory.

## Data preparation

1. `python src/prepare_data.py` generates the seed-42 stratified split (500 validation images per class) and computes training-set channel statistics saved to `data/cifar10_split.npz`.

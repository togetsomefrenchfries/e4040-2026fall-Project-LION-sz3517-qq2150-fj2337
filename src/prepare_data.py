# Date (first repository commit): 2026-12-20T19:18:10-05:00 | JinFangZhuo | 8884505
# Team LION | Shangyi Zhou <sz3517@columbia.edu> | 33.33% of total project hours
# Contribution: Stratified CIFAR-10 split and training-set channel statistics.
# Team log W1 (11/23-11/29) | SZ1 Shangyi Zhou | data loading, split and augmentation.
# Team log W1 (11/23-11/29) | SZ3 Shangyi Zhou | split statistics and validation.
# Provenance: existing team Keras code. AI assistance added attribution comments.
# Individual authorship and originality declarations require the contributor's confirmation.

import numpy as np
from pathlib import Path
from tensorflow.keras.datasets import cifar10

SEED = 42
VALIDATION_PER_CLASS = 500

# Load the official CIFAR-10 training and test sets.
(x_all, y_all), (x_test, y_test) = cifar10.load_data()
labels = y_all.reshape(-1)

# Select 500 examples from each class for validation.
rng = np.random.default_rng(SEED)
train_parts = []
val_parts = []

for class_id in range(10):
    class_indices = np.flatnonzero(labels == class_id)
    rng.shuffle(class_indices)
    val_parts.append(class_indices[:VALIDATION_PER_CLASS])
    train_parts.append(class_indices[VALIDATION_PER_CLASS:])

train_indices = rng.permutation(np.concatenate(train_parts))
val_indices = rng.permutation(np.concatenate(val_parts))

# Calculate channel statistics from the training split only.
x_train = x_all[train_indices].astype(np.float32) / 255.0
mean = x_train.mean(axis=(0, 1, 2), dtype=np.float64)
std = x_train.std(axis=(0, 1, 2), dtype=np.float64)

# Save the split and statistics for both models.
output_dir = Path("data")
output_dir.mkdir(exist_ok=True)

np.savez(
    output_dir / "cifar10_split.npz",
    train_indices=train_indices,
    val_indices=val_indices,
    mean=mean,
    std=std,
    seed=SEED,
)

print("Training images:", len(train_indices))
print("Validation images:", len(val_indices))
print("Test images:", len(x_test))
print("Validation samples per class:", np.bincount(labels[val_indices], minlength=10))
print("Training channel mean:", mean)
print("Training channel std:", std)
print("Saved:", output_dir / "cifar10_split.npz")

# Date (first repository commit): 2026-12-20T19:18:18-05:00 | JinFangZhuo | b5c40b5
# Written by (per team responsibility table): Fangzhuo Jin <fj2337@columbia.edu>
# Contribution: Training and validation accuracy and loss figures.
# Team LION | Original project share: 33.3%. Planned follow-up (see README):
# W2 (2026-12-28 to 2027-01-03): FJ7 Fangzhuo Jin, FJ4 Fangzhuo Jin.
# Provenance: existing team Keras code. AI assistance added attribution comments.
# Individual authorship and originality declarations require the contributor's confirmation.

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

OUTPUT_DIR = Path("results/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_training_log(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"Training log is empty: {path}")

    required = ["epoch", "accuracy", "val_accuracy", "loss", "val_loss"]
    missing = [name for name in required if name not in rows[0]]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    return {
        "epoch": [int(row["epoch"]) + 1 for row in rows],
        "accuracy": [float(row["accuracy"]) for row in rows],
        "val_accuracy": [float(row["val_accuracy"]) for row in rows],
        "loss": [float(row["loss"]) for row in rows],
        "val_loss": [float(row["val_loss"]) for row in rows],
    }


baseline = read_training_log(
    "results/baseline_symmetric/training_log.csv"
)
repvgg = read_training_log(
    "results/repvgg/training_log.csv"
)

# Figure 1: training and validation accuracy.
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(baseline["epoch"], baseline["accuracy"],
        label="Baseline - training", linestyle="--")
ax.plot(baseline["epoch"], baseline["val_accuracy"],
        label="Baseline - validation")
ax.plot(repvgg["epoch"], repvgg["accuracy"],
        label="RepVGG - training", linestyle="--")
ax.plot(repvgg["epoch"], repvgg["val_accuracy"],
        label="RepVGG - validation")

ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy")
ax.set_title("Training and validation accuracy")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "accuracy_curves.png", dpi=300)
plt.close(fig)

# Figure 2: training and validation loss.
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(baseline["epoch"], baseline["loss"],
        label="Baseline - training", linestyle="--")
ax.plot(baseline["epoch"], baseline["val_loss"],
        label="Baseline - validation")
ax.plot(repvgg["epoch"], repvgg["loss"],
        label="RepVGG - training", linestyle="--")
ax.plot(repvgg["epoch"], repvgg["val_loss"],
        label="RepVGG - validation")

ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("Training and validation loss")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "loss_curves.png", dpi=300)
plt.close(fig)

print("Figures created:")
print(OUTPUT_DIR / "accuracy_curves.png")
print(OUTPUT_DIR / "loss_curves.png")

# Team LION | AI-assisted analysis of the TensorFlow B0 experiments.
# Reference for the published B0 ablation: Ding et al., CVPR 2021, Table 6.
# https://arxiv.org/pdf/2101.03697#page=8
"""Rebuild report Figures 5-9 from the saved TensorFlow logs and predictions."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from check import ROOT, BRANCHES, audit

DATASETS = ("cifar10", "imagenet100")
NAMES = ("Plain", "1×1 only", "Identity only", "Full")
COLORS = ("#64748B", "#BC571B", "#00796E", "#204991")
INK = "#172C40"
GRID = "#D6DFE7"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 7.6,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.45,
    }
)


def save(fig, dest, idx):
    fig.savefig(dest / f"fig{idx}.pdf")
    plt.close(fig)


def paired(ds):
    arrays = []
    for b in ("no_1x1", "full"):
        with np.load(ROOT / ds / b / "predictions.npz") as d:
            labels = d["labels"]
            arrays.append(d["original"] == labels)
    a, b = arrays
    counts = [int(mask.sum()) for mask in (a & b, a & ~b, ~a & b, ~a & ~b)]
    return counts, np.bincount(labels, weights=a.astype(int) - b)


def curves(dest):
    fig, axes = plt.subplots(1, 2, figsize=(514 / 72, 178 / 72))
    fig.subplots_adjust(left=0.055, right=0.98, top=0.745, bottom=0.17, wspace=0.21)
    for i, (ds, ax) in enumerate(zip(DATASETS, axes)):
        for br, name, color, style in zip(BRANCHES, NAMES, COLORS, ["--", "-.", ":", "-"]):
            with (ROOT / ds / br / "training.csv").open() as f:
                values = [float(r["accuracy"]) * 100 for r in csv.DictReader(f)]
            ax.plot(range(1, len(values) + 1), values, label=name, color=color, lw=1.65, ls=style)
        ax.grid(axis="y")
        ax.set_xticks([1, 5, 10, 15, 20] if i == 0 else [1, 2, 4, 6, 8, 10])
        ax.set_xlim(1, len(values))
        ax.set_ylim(0, 100 if i == 0 else 25)
        ax.set_xlabel("Epoch", labelpad=2)
        ax.set_title(
            ["(a) CIFAR-10", "(b) ImageNet subset"][i] + "   /   Training Top-1 (%)",
            loc="left",
            fontsize=8.1,
            pad=6,
            weight="bold",
        )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
        handlelength=3.1,
    )
    save(fig, dest, 5)


def effects(dest, scores):
    # Effect of adding a pointwise branch, conditional on the identity path.
    paper = [72.39, 73.15, 74.79, 75.14]
    rows = [paper] + [
        [100 * scores[ds, b]["top1"] for b in BRANCHES] for ds in ("cifar10", "folders")
    ]
    fig, ax = plt.subplots(figsize=(251 / 72, 163 / 72))
    fig.subplots_adjust(left=0.31, right=0.945, top=0.8, bottom=0.23)
    for j, (name, col) in enumerate(
        [("Without identity", COLORS[1]), ("With identity", COLORS[2])]
    ):
        vals = [row[2 * j + 1] - row[2 * j] for row in rows]
        y = np.arange(3) * 2 + 0.70 * j
        ax.barh(y, vals, height=0.54, color=col, label=name)
        for k, (v, yy) in enumerate(zip(vals, y)):
            ax.text(
                v + (0.42 if v >= 0 else -0.42),
                yy,
                f"{v:+.2f}",
                ha="left" if v >= 0 else "right",
                va="center",
                fontsize=7,
                color=INK,
            )
    ax.set_yticks(np.arange(3) * 2 + 0.35, ["Paper [1]", "CIFAR-10", "ImageNet subset"])
    ax.set_ylim(5.2, -0.50)
    ax.set_xlim(-10, 23)
    ax.set_xticks([-10, -5, 0, 5, 10, 15, 20])
    ax.axvline(0, color=INK, lw=0.6)
    ax.grid(axis="x")
    ax.set_xlabel("Change in Top-1 (percentage points)")
    fig.legend(loc="upper center", frameon=False, ncol=2, fontsize=7.1)
    save(fig, dest, 6)


def class_matrix(dest):
    values = []
    for branch in BRANCHES:
        with np.load(ROOT / "cifar10" / branch / "predictions.npz") as d:
            y = d["labels"]
            values.append(100 * np.bincount(y[d["original"] == y], minlength=10) / np.bincount(y))
    data = np.array(values).T
    fig, ax = plt.subplots(figsize=(251 / 72, 203 / 72))
    fig.subplots_adjust(left=0.202, right=0.99, bottom=0.025, top=0.87)
    cmap = LinearSegmentedColormap.from_list(
        "score", ["#F4F8FC", "#D4E8F3", "#96CBDA", "#27768D", "#073B58"]
    )
    ax.imshow(data, aspect="auto", cmap=cmap, vmin=30, vmax=95, interpolation="none")
    ax.set_xticks(range(4), ["Plain", "1×1 only", "Identity", "Full"])
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(10),
        ["Airplane", "Car", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"],
    )
    for (i, j), v in np.ndenumerate(data):
        ax.text(
            j,
            i,
            f"{v:.1f}",
            ha="center",
            va="center",
            color="white" if v > 72 else INK,
            weight="bold" if v == data[i].max() else "normal",
        )
    for k in range(1, 10):
        ax.axhline(k - 0.5, color="white", lw=0.7)
    for k in range(1, 4):
        ax.axvline(k - 0.5, color="white", lw=0.7)
    save(fig, dest, 7)


def classes(dest):
    _, delta = paired("imagenet100")
    x = np.arange(int(delta.min()), int(delta.max()) + 1)
    counts = np.array([(delta == i).sum() for i in x])
    fig, ax = plt.subplots(figsize=(251 / 72, 142 / 72))
    fig.subplots_adjust(left=0.16, right=0.985, bottom=0.25, top=0.825)
    ax.bar(
        x,
        counts,
        color=[COLORS[3] if i < 0 else COLORS[0] if i == 0 else COLORS[2] for i in x],
        width=0.83,
    )
    ax.set_ylabel("Number of classes", labelpad=2)
    ax.set_xlabel("Extra correct predictions per class", labelpad=3)
    ax.grid(axis="y")
    ax.set_xlim(-5.8, 13.8)
    ax.set_xticks([-5, -3, 0, 2, 4, 6, 8, 10, 13])
    ax.set_ylim(0, max(counts) + 2)
    for pos, txt, color in [
        (0.205, "Full wins", COLORS[3]),
        (0.505, "Ties", COLORS[0]),
        (0.78, "Identity wins", COLORS[2]),
    ]:
        fig.text(pos, 0.915, txt, ha="center", fontsize=7.2, weight="bold", color=color)
    save(fig, dest, 8)


def cost(dest, scores):
    fig, ax = plt.subplots(figsize=(251 / 72, 162 / 72))
    fig.subplots_adjust(left=0.245, right=0.98, top=0.805, bottom=0.23)
    for j, (ds, name, color) in enumerate(
        [("cifar10", "CIFAR-10", COLORS[3]), ("folders", "ImageNet subset", COLORS[2])]
    ):
        vals = [scores[ds, b]["fit_seconds"] / 60 for b in BRANCHES]
        y = np.arange(4) + 0.44 * j
        ax.barh(y, vals, height=0.32, color=color, label=name)
        for val, yy in zip(vals, y):
            ax.text(val + 0.09, yy, f"{val:.2f}", va="center", fontsize=7)
    ax.set_yticks(np.arange(4) + 0.22, NAMES)
    ax.set_ylim(3.85, -0.40)
    ax.set_xlim(0, 7.9)
    ax.set_xticks([0, 2, 4, 6])
    ax.grid(axis="x")
    ax.set_xlabel("Elapsed fit time (minutes)", labelpad=2)
    fig.legend(loc="upper center", frameon=False, ncol=2)
    save(fig, dest, 9)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    dest = p.parse_args().out
    dest.mkdir(exist_ok=True, parents=True)
    scores = audit()
    curves(dest)
    effects(dest, scores)
    class_matrix(dest)
    classes(dest)
    cost(dest, scores)
    for ds in DATASETS:
        counts, delta = paired(ds)
        print(
            ds,
            "paired counts",
            counts,
            "class wins/ties/losses",
            sum(delta > 0),
            sum(delta == 0),
            sum(delta < 0),
        )

# Team LION | AI-assisted visualization by OpenAI Codex, 2026-12-20.
# Inputs are archived TensorFlow measurements for the four Table 6 variants.

"""Run python results/tensorflow_b0/plot.py to regenerate the accuracy figure."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from check import ROOT, BRANCHES, audit

LABELS = ["Plain", "+ 1×1", "+ Identity", "Full B0"]
COLORS = ["#64748B", "#CD6626", "#008477", "#234894"]


def draw():
    records = audit()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    fig.subplots_adjust(left=0.085, right=0.965, bottom=0.14, top=0.785, hspace=0.56, wspace=0.24)
    fig.text(0.032, 0.94, "RepVGG-B0   /   TensorFlow branch ablations", fontsize=19, weight="bold")
    fig.text(
        0.034,
        0.894,
        "Extra branches are added to the 3×3 path. Full B0 uses both optional branches.",
        fontsize=11,
        color="#475569",
    )
    for col, (ds, folder, title, split) in enumerate(
        [
            ("cifar10", "cifar10", "CIFAR-10", "test"),
            ("folders", "imagenet100", "ImageNet subset", "validation"),
        ]
    ):
        line, bar = axes[:, col]
        line.set_title(title + "   ·   Training accuracy", loc="left", fontsize=12, pad=10)
        bar.set_title(
            title + "   ·   Held-out " + split + " Top-1", loc="left", fontsize=12, pad=10
        )
        scores = []
        for i, variant in enumerate(BRANCHES):
            with (ROOT / folder / variant / "training.csv").open() as f:
                rows = list(csv.DictReader(f))
            line.plot(
                [int(r["epoch"]) + 1 for r in rows],
                [float(r["accuracy"]) for r in rows],
                color=COLORS[i],
                lw=2.15,
                label=LABELS[i],
            )
            scores.append(records[ds, variant]["top1"])
        line.set_xlabel("Epoch")
        line.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        line.set_xlim(1, len(rows))
        line.set_ylim(bottom=0)
        bar.bar(LABELS, scores, color=COLORS, width=0.64)
        bar.set_ylim(0, max(scores) * 1.20)
        for i, value in enumerate(scores):
            bar.text(
                i,
                value + max(scores) * 0.035,
                f"{value:.2%}",
                ha="center",
                fontsize=11,
                weight="bold",
            )
        for ax in (line, bar):
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=0.7, color="#DAE2ED")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, labelsize=10)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.885),
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.033,
        0.041,
        "Seed 42   /   CIFAR-10: 10,000 test images, best validation epoch   /   "
        "ImageNet subset: 4,996 validation images, final epoch",
        fontsize=10,
        color="#475569",
    )
    fig.savefig(ROOT / "accuracy.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()

# Team LION | AI-assisted archive checker by OpenAI Codex, 2026-12-20.
# Verifies the TensorFlow experiments following Ding et al. Table 6.
# https://arxiv.org/abs/2101.03697

"""Check archived measurements from saved labels and predictions using only NumPy."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BRANCHES = ("plain", "no_identity", "no_1x1", "full")


def read_run(folder, reference):
    cfg = json.loads((folder / "config.json").read_text())
    score = json.loads((folder / "metrics.json").read_text())
    with (folder / "training.csv").open(newline="") as f:
        history = list(csv.DictReader(f))
    cifar = cfg["dataset"] == "cifar10"
    expected = (20, 256, 176, 32, 10, 0) if cifar else (10, 128, 100, 224, 100, 4)
    actual = (
        cfg["epochs"],
        cfg["batch"],
        cfg["steps_per_epoch"],
        cfg["input_size"],
        len(cfg["classes"]),
        cfg["excluded_val"],
    )
    if cfg["variant"] != "B0" or cfg["seed"] != 42 or actual != expected:
        raise ValueError(f"Unexpected B0 run configuration in {folder}")
    if [int(row["epoch"]) for row in history] != list(range(cfg["epochs"])):
        raise ValueError(f"Incomplete training log in {folder}")
    chosen = 1 + int(np.argmax([float(r["val_accuracy"]) for r in history])) if cifar else 10
    np.testing.assert_equal(score["selected_epoch"], chosen)
    np.testing.assert_equal(score["split"], "test" if cifar else "validation")
    with np.load(folder / "predictions.npz", allow_pickle=False) as raw:
        y, p, q, hits = (raw[k] for k in ("labels", "original", "fused", "top5"))
    n = 10000 if cifar else 4996
    if any(a.shape != (n,) for a in (y, p, q, hits)) or hits.dtype != np.bool_:
        raise ValueError(f"Invalid prediction arrays in {folder}")
    for a in (y, p, q):
        if a.min() < 0 or a.max() >= len(cfg["classes"]):
            raise ValueError("Invalid class ID")
    np.testing.assert_array_equal(y, reference.setdefault(cfg["dataset"], y))
    np.testing.assert_equal(score["images"], n)
    np.testing.assert_equal(score["correct"], int((p == y).sum()))
    np.testing.assert_equal(score["matching_predictions"], int((p == q).sum()))
    np.testing.assert_allclose(
        [score["top1"], score["fused_top1"], score["top5"]],
        [(p == y).mean(), (q == y).mean(), hits.mean()],
        rtol=0,
        atol=1e-10,
    )
    return cfg, score


def audit():
    reference, records = {}, {}
    for cfg_file in ROOT.glob("*/*/config.json"):
        cfg, score = read_run(cfg_file.parent, reference)
        key = (cfg["dataset"], cfg["branches"])
        if key in records:
            raise ValueError(f"Duplicate record {key}")
        records[key] = score
    expected = {(ds, variant) for ds in ("cifar10", "folders") for variant in BRANCHES}
    if set(records) != expected:
        raise ValueError(f"Check runs {set(records)^expected}")
    return records


if __name__ == "__main__":
    records = audit()
    for ds in ("cifar10", "folders"):
        base = records[ds, "plain"]["top1"]
        for branch in BRANCHES:
            r = records[ds, branch]
            print(
                f"{ds:8} {branch:12} {100*r['top1']:7.3f}% "
                f"{100*(r['top1']-base):+7.3f} pp   "
                f"agreement {r['matching_predictions']}/{r['images']}"
            )

# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: Offline verification of archived metrics and per-image predictions.

"""Recompute Tables VI-IX from archived predictions and histories without training."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from collections import defaultdict

import numpy as np

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "results/supplement"
SEEDS = (42, 123)


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def rows(name, count):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    assert len(data) == count, name
    return data


def close(value, expected):
    if abs(value - float(expected)) > 1e-6 or not np.isfinite(value):
        raise ValueError(f"{value} does not match {expected}")


def report(label, groups):
    print(label)
    for key, values in sorted(groups.items()):
        print(f"  {key:24} {mean(values):.3f}%  ({len(values)} runs)")


def cifar():
    runs = read("cifar10_history.json")
    results = defaultdict(list)
    split = hashlib.sha256((BASE / "data/cifar10_split.npz").read_bytes()).hexdigest()
    seen = set()
    labels = None
    for row in rows("cifar10_20epochs.csv", 8):
        key = row["run"]
        h = runs[key]["history"]
        assert len(h) == 20
        assert runs[key]["final"]["split_sha256"] == split
        assert max(h, key=lambda e:e["val"])["epoch"] == int(row["best_epoch"])
        with np.load(DATA / "predictions" / (key + ".npz")) as f:
            y,a,b = f["truth"],f["pred"],f["fused"]
            if labels is None:
                labels = y
            assert len(y) == 10000 and np.array_equal(y, labels)
            close(100*(a==y).mean(), row["test_%"])
            close(100*(b==y).mean(), row["deploy_%"])
            assert (a==b).sum() == int(row["matches_of_10000"])
            results[key.rsplit("_s",1)[0]].append(100*(a==y).mean())
        seen.add(key)
    assert seen == set(runs)
    report("VI  CIFAR-10 test Top-1", results)


def mask():
    split = read("selection.json")["rows"]
    assert len(set(s["label"] for s in split)) == 100
    keep = np.ones(5000, dtype=bool)
    for group in read("duplicates.json").values():
        for r in group:
            assert split[r["cls"]][r["split"]][r["idx"]] == r["name"]
            if r["split"] == "val":
                keep[50*r["cls"]+r["idx"]] = False
    assert keep.sum() == 4996
    return keep


def mini(short):
    keep = mask()
    y = np.repeat(np.arange(100),50)
    runs = read("short_history.json" if short else "imagenet100_history.json")
    suffix = "1000steps" if short else "60epochs"
    results = defaultdict(list)
    keys = set()
    for r in rows("imagenet100_"+suffix+".csv",8):
        group = "n"+str(int(r["train"])//100) if short else "mini"
        key = f"{group}_{r['variant']}_s{r['seed']}"
        rec = runs[key]["final"]
        assert rec["steps"] == int(r["steps"]) == (1000 if short else 6000)
        assert rec["epochs"] == int(r["epochs"])
        assert rec["selection_sha256"] == hashlib.sha256((DATA/"selection.json").read_bytes()).hexdigest()
        with np.load(DATA/"predictions"/(key+".npz")) as f:
            assert np.array_equal(f["target"], y)
            top,b = f["top5"],f["fused"]
            a = top[:,0]
            close(100*(a==y).mean(),r["raw_top1_pct"])
            close(100*(a[keep]==y[keep]).mean(),r["top1_pct"])
            close(100*(top[keep]==y[keep,None]).any(axis=1).mean(),r["top5_pct"])
            assert (a==b).sum()==int(r["raw_matches"])==rec["agreement"]
            if not short:
                close(100*(b[keep]==y[keep]).mean(),r["fused_pct"])
                assert (b[keep]==a[keep]).sum()==int(r["matches"])
            results[group+" "+r["variant"]].append(100*(a[keep]==y[keep]).mean())
        keys.add(key)
    assert keys==set(runs) and len(keys)==8
    report(("VII" if short else "VIII")+"  Custom ImageNet validation Top-1",results)


def training():
    runs = read("imagenet100_history.json")
    stopped = read("stopped.json")
    assert not set(runs).intersection(stopped)
    runs.update(stopped)
    results = defaultdict(list)
    for row in rows("matched_training.csv",4):
        d,seed,ep = row["dataset"],row["seed"],int(row["epoch"])
        for role,v in [("upstream","author"),("independent","full")]:
            run = runs[f"{d}_{v}_s{seed}"]
            if v == "author":
                assert run["config"]["upstream"] == read("preflight.json")["upstream"]
            h = [e for e in run["history"] if e["epoch"]==ep]
            assert [e["step"] for e in h]==([850,900] if d=="mini" else [2346])
            assert h[-1]["step"] == int(row["through_step"])
            acc = 100*mean(e["train_top1"] for e in h)
            close(acc,row[role+"_train_top1_pct"])
            close(mean(e["loss"] for e in h),row[role+"_train_loss"])
            results[f"{d} epoch {ep} {role}"].append(acc)
    report("IX  Training Top-1 only",results)
    transfers = read("transfers.json")
    assert sorted(t["seed"] for t in transfers)==list(SEEDS)
    assert all(t["matches"]==t["fused_matches"]==t["n"]==64 and t["max_error"]==0 for t in transfers)
    assert read("pilot.json")["history"][1]["val"]["top1"]==.0984
    print("Archived checks: 128/128 shared-weight predictions agree. Pilot epoch 2: 9.84%.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks")
    cifar()
    mini(True)
    mini(False)
    training()

# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: Evaluation of newly trained checkpoints and matched training logs.

"""Report held-out scores for new runs and matched training means for interrupted runs."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean

import numpy as np

from verify import mask


def summarize(work):
    series = defaultdict(list)
    for pattern in ("runs/*", "short/*", "mini60/*", "paired/*"):
        for d in sorted(work.glob(pattern)):
            file=d/"predictions.npz"
            if not file.exists() or not (d/"final.json").exists():
                continue
            with np.load(file) as f:
                if "truth" in f:
                    y,a=f["truth"],f["pred"]
                else:
                    y,a=f["target"],f["top5"][:,0]
                b=f["fused"]
                assert a.shape==y.shape==b.shape
                k=mask() if len(y)==5000 else np.ones(len(y),dtype=bool)
                if len(y)==5000:
                    assert np.array_equal(y,np.repeat(np.arange(100),50))
                key=d.parent.name+"/"+d.name.rsplit("_s",1)[0]
                score=100*(a[k]==y[k]).mean()
                series[key].append(score)
                print(f"{d.name}  Top-1 {score:.4f}%  correct {int((a[k]==y[k]).sum())}/{k.sum()}"
                      f"  fusion agreement {int((a==b).sum())}/{len(y)}")
    for dataset,epoch in [("tiny",6),("mini",9)]:
        for variant in ("full","author"):
            for seed in (42,123):
                if dataset=="mini" and variant=="full":
                    candidates=[work/f"{p}/n128_full_s{seed}" for p in ("matched_mini","mini60")]
                else:
                    candidates=[work/f"{p}/{dataset}_{variant}_s{seed}" for p in ("matched","paired")]
                for d in candidates:
                    if not (d/"history.json").is_file():
                        continue
                    h=json.loads((d/"history.json").read_text())
                    window=[r for r in h if r["epoch"]==epoch]
                    if [r["step"] for r in window]!=([850,900] if dataset=="mini" else [2346]):
                        continue
                    key=f"training only: {dataset} epoch {epoch} {variant}"
                    score=100*mean(x["train_top1"] for x in window)
                    print(f"{key} seed {seed} {score:.4f}%")
                    series[key].append(score)
                    break
    if not series:
        raise SystemExit("No completed evaluations or matched training windows in "+str(work))
    for key,values in sorted(series.items()):
        print(f"{key} mean {mean(values):.4f}% ({len(values)} runs)")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("work",type=Path,nargs="?",default=Path("."))
    summarize(parser.parse_args().work)

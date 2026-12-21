# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: Independent subset training, branch ablations and deployment evaluation.
# Design reference: Ding et al., sections 3-4, https://arxiv.org/pdf/2101.03697
# Reference model only: Ding et al. (MIT), imported via author_b0.py.
# https://github.com/DingXiaoH/RepVGG/blob/eae7c5204001eaf195bbe2ee72fb6a37855cce33/repvgg.py

"""Independent B0 experiment on a custom, nested 100-class subset of the lab's frozen ImageNet files.
Design reference: Ding et al. arXiv:2101.03697, sections 3 and 4.2. No pretrained parameters.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets.folder import default_loader

from network import Classifier

ROOT = Path("images")
RUNS = Path("runs")
STEPS = 1000
BATCH = 128
JOBS = [(n, branch, seed) for n in (32, 128) for seed in (42, 123)
        for branch in ("full", "plain")]


def write(path, value):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, allow_nan=False, indent=2))
    tmp.replace(path)


class Images(Dataset):
    def __init__(self, selection, n, split):
        self.items = []
        for idx, row in enumerate(selection["rows"]):
            filenames = row[split][:n] if split == "train" else row[split]
            self.items.extend((ROOT/split/f"{row['label']:04d}"/f,idx) for f in filenames)
        aug = ([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()]
               if split == "train" else [transforms.Resize(256), transforms.CenterCrop(224)])
        self.read = transforms.Compose(aug + [transforms.PILToTensor()])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, target = self.items[i]
        return self.read(default_loader(path)), target


def train(index, *, device_id=None, reference=None, seed_override=None, out_override=None, selection_path=None, steps=None, log_only=False):
    n, branch, seed = JOBS[index] if reference is None else (128, "full", seed_override)
    out = out_override or RUNS/f"n{n}_{branch}_s{seed}"
    total_steps = steps or STEPS
    out.mkdir(parents=True)
    index = index if device_id is None else device_id
    device = torch.device("cuda",index)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if reference is None:
        net = Classifier("B0",branch)
        net.head = nn.Linear(net.head.in_features,100)
    else:
        net = reference.model(100,224)
    net.to(device, memory_format=torch.channels_last)
    raw = (selection_path or Path(__file__).resolve().parents[1]/"results/supplement/selection.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "8e0c2ff42a24108dc1eb3ead0eee10feb1675efe564c2a1f67010ee737eb6f98":
        raise ValueError("Unexpected split or line endings")
    split = json.loads(raw)
    tr = Images(split,n,"train")
    va = Images(split,n,"val")
    # Separate RNG streams make order and crop/flip decisions match for each paired comparison.
    loader = DataLoader(tr, batch_size=BATCH, shuffle=True, num_workers=6, persistent_workers=True,
                        pin_memory=True, generator=torch.Generator().manual_seed(seed+5000))
    assert len(tr)==100*n and len(va)==5000 and len(tr)%BATCH==0 and total_steps%len(loader)==0
    epochs = total_steps//len(loader)
    cfg = dict(n=n,variant=branch,seed=seed,train=len(tr),validation=len(va),epochs=epochs,steps=total_steps,
               batch=BATCH,arch="B0",classes=100,lr=.1,momentum=.9,decay=.0001,
               device=index,precision="FP32",torch=str(torch.__version__),
               selection_sha256=hashlib.sha256(raw).hexdigest(),
               parameters=sum(p.numel() for p in net.parameters()))
    if reference is not None:
        cfg["upstream"] = reference.COMMIT
    write(out/"config.json",cfg)
    print(cfg)
    params = list(net.parameters())
    opt = torch.optim.SGD([dict(params=[p for p in params if p.ndim>1], weight_decay=.0001),
                           dict(params=[p for p in params if p.ndim==1])],lr=.1,momentum=.9,foreach=True)
    mean = torch.tensor([.485,.456,.406],device=device).view(1,3,1,1)
    std = torch.tensor([.229,.224,.225],device=device).view(1,3,1,1)

    def pixels(x):
        return x.to(device,dtype=torch.float32,memory_format=torch.channels_last,
                    non_blocking=True).div_(255).sub_(mean).div_(std)

    start = time.perf_counter()
    history = []
    step = 0
    totals = torch.zeros(2,device=device)
    for epoch in range(9 if log_only else epochs):
        for x,y in loader:
            lr = .05*(1+math.cos(math.pi*step/total_steps))
            for g in opt.param_groups:
                g["lr"]=lr
            opt.zero_grad(set_to_none=True)
            y = y.to(device,non_blocking=True)
            scores = net(pixels(x))
            loss = nn.functional.cross_entropy(scores,y)
            loss.backward()
            opt.step()
            step += 1
            totals[0] += loss.detach()
            totals[1] += (scores.detach().argmax(1)==y).sum()
            if step==1:
                print("first batch",loss.item(),time.perf_counter()-start)
            if step%50==0:
                summed,hits = totals.tolist()
                row = dict(step=step,epoch=epoch+1,lr=lr,loss=summed/50,
                           train_top1=hits/(50*BATCH),seconds=time.perf_counter()-start)
                totals.zero_()
                history.append(row)
                print(row)
                write(out/"history.json",history)
    if log_only:
        assert step == 900
        return
    assert step==total_steps
    elapsed = time.perf_counter()-start
    del loader
    # No validation-based selection. Score only the last update for each run.
    net.eval()
    folded = (net.export() if reference is None else reference.convert(net)).to(memory_format=torch.channels_last)
    write(out/"last.pt", net.state_dict())
    write(out/"deploy.pt", folded.state_dict())
    target, raw_scores, fused_scores = [],[],[]
    with torch.no_grad():
        for x,y in DataLoader(va,batch_size=BATCH,num_workers=5,pin_memory=True):
            xx = pixels(x)
            target.append(y)
            raw_scores.append(net(xx).cpu())
            fused_scores.append(folded(xx).cpu())
    y, a, b = map(torch.cat, [target,raw_scores,fused_scores])
    assert len(y)==5000 and torch.isfinite(a).all() and torch.isfinite(b).all()
    pred = a.topk(5).indices
    other = b.argmax(1)
    result = dict(**cfg,seconds=elapsed,top1=int((pred[:,0]==y).sum()),
                  top5=int((pred==y[:,None]).sum()),fused_top1=int((other==y).sum()),
                  agreement=int((pred[:,0]==other).sum()),max_error=(a-b).abs().max().item())
    np.savez_compressed(out/"predictions.npz",target=y.numpy().astype("uint8"),
                        top5=pred.numpy().astype("uint8"),fused=other.numpy().astype("uint8"))
    write(out/"final.json",result)
    print("finished",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--job",type=int,choices=range(8))
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--ablation",action="store_true")
    p.add_argument("--matched",action="store_true",help="Full B0 through epoch 9, keeping the 60-epoch schedule")
    args=p.parse_args()
    if args.matched:
        if args.job is not None or args.ablation:
            p.error("--matched runs both seeds, without --job or --ablation")
        RUNS=Path("matched_mini")
        STEPS=6000
        JOBS=[(128,"full",s) for s in (42,123)]
    elif args.ablation:
        RUNS=Path("mini60")
        STEPS=6000
        JOBS=[(128,v,s) for s in (42,123) for v in ("full","no_identity","no_1x1","plain")]
    else:
        RUNS=Path("short")
    for job in range(len(JOBS)) if args.job is None else [args.job]:
        train(job,device_id=args.device,log_only=args.matched)

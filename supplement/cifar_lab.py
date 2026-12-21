# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: CIFAR-10 training and held-out evaluation.
# Design reference: Ding et al., sections 3-4, https://arxiv.org/pdf/2101.03697

"""CIFAR-10 adaptation of the independent A0/B0 implementation (Ding et al. §3).
The CLI runs serially on one accelerator by default. No ImageNet downloads or pretrained weights.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torchvision.datasets import CIFAR10

from network import Classifier, profile
from train import augment

# The last two jobs repeat the main comparison with another seed.
JOBS = [("B0", "full", 42), ("B0", "plain", 42), ("B0", "no_identity", 42),
        ("B0", "no_1x1", 42), ("A0", "full", 42), ("A0", "plain", 42),
        ("B0", "full", 123), ("B0", "plain", 123)]
BATCH = 256
EPOCHS = 20
RUNS = Path("runs")
SPLIT = Path(__file__).resolve().parents[1]/"data/cifar10_split.npz"


def make_net(arch, variant):
    net = Classifier(arch, variant)
    # Preserve each stage's channels and depth. Sample the first layer at every
    # pixel so the spatial path is 32 -> 16 -> 8 -> 4 -> 2 instead of ending at 1.
    for branch in net.trunk[0].paths.values():
        branch[0].stride = (1, 1)
    net.head = nn.Linear(net.head.in_features, 10)
    return net


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def dataset(device, test=False):
    ds = CIFAR10("data", train=not test, download=False)
    split = np.load(SPLIT)
    x = torch.from_numpy(ds.data).to(device=device, dtype=torch.float32).div_(255)
    x.sub_(torch.as_tensor(split["mean"], device=device, dtype=x.dtype).reshape(1,1,1,3))
    x.div_(torch.as_tensor(split["std"], device=device, dtype=x.dtype).reshape(1,1,1,3))
    y = torch.tensor(ds.targets, device=device)
    x = x.permute(0,3,1,2)
    if test:
        assert len(y) == 10000
        return x, y
    tr, va = [torch.as_tensor(split[k], dtype=torch.long, device=device)
              for k in ("train_indices", "val_indices")]
    assert torch.equal(torch.cat((tr, va)).sort().values, torch.arange(50000, device=device))
    assert (torch.bincount(y[va]) == 500).all() and len(tr) == 45000
    return x, y, tr, va


@torch.no_grad()
def infer(net, x):
    net.eval()
    return torch.cat([net(b.contiguous(memory_format=torch.channels_last)) for b in x.split(BATCH)])


def train(index, device=0):
    arch, variant, seed = JOBS[index]
    dev = torch.device("cuda", device)
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    out = RUNS / f"{arch}_{variant}_s{seed}"
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    net = make_net(arch, variant).to(dev, memory_format=torch.channels_last)
    x, y, train_ids, val_ids = dataset(dev)
    vx, vy = x[val_ids], y[val_ids]
    cfg = dict(arch=arch, variant=variant, seed=seed, epochs=EPOCHS, batch=BATCH,
               sizes=[45000,5000,10000], depth=len(net.trunk), strides=[1,2,2,2,2],
               precision="float32", lr=.1, weight_decay=1e-4, momentum=.9,
               device_index=device, device=torch.cuda.get_device_name(dev), torch=str(torch.__version__),
               split_sha256=hashlib.sha256(SPLIT.read_bytes()).hexdigest())
    save(out / "config.json", cfg)
    print(cfg)
    opt = torch.optim.SGD([dict(params=[p for p in net.parameters() if p.ndim>1], weight_decay=1e-4),
                           dict(params=[p for p in net.parameters() if p.ndim==1])],
                          lr=.1, momentum=.9, foreach=True)
    steps = math.ceil(len(train_ids)/BATCH)
    history = []
    best = -1
    started = time.perf_counter()
    for ep in range(EPOCHS):
        net.train()
        # Reset after initialization so models with different path counts get paired augmentation.
        torch.manual_seed(10000*(ep+1)+seed)
        order = train_ids[torch.randperm(len(train_ids), device=dev)]
        stats = torch.zeros(2, device=dev)
        t0 = time.perf_counter()
        for i, idx in enumerate(order.split(BATCH)):
            lr = .05 * (1+math.cos(math.pi*(ep*steps+i)/(steps*EPOCHS)))
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            scores = net(augment(x[idx]))
            loss = nn.functional.cross_entropy(scores, y[idx])
            loss.backward()
            opt.step()
            stats[0] += loss.detach()*len(idx)
            stats[1] += scores.detach().argmax(1).eq(y[idx]).sum()
            if ep == 0 and i in (0, 49, 99):
                print("step", i+1, "loss", loss.item(), "elapsed", time.perf_counter()-t0)
        logits = infer(net, vx)
        correct = int((logits.argmax(1)==vy).sum())
        loss_mean, acc = (stats/len(train_ids)).tolist()
        row = dict(epoch=ep+1, loss=loss_mean, train=acc, val=correct/len(vy),
                   val_loss=nn.functional.cross_entropy(logits, vy).item(),
                   seconds=time.perf_counter()-t0, lr=lr)
        history.append(row)
        print(row)
        save(out/"history.json",history)
        if correct>best:
            best, chosen = correct, ep+1
            save(out/"best.pt", net.state_dict())
    elapsed = time.perf_counter()-started
    # Test exactly the validation-selected checkpoint. Also re-evaluate the folded graph.
    net.load_state_dict(torch.load(out/"best.pt", map_location=dev, weights_only=True))
    net.eval()
    folded = net.export().to(memory_format=torch.channels_last)
    test_x, truth = dataset(dev, test=True)
    a, b = infer(net, test_x), infer(folded, test_x)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    pred, other = a.argmax(1), b.argmax(1)
    result = dict(**cfg, best_epoch=chosen, best_val=best/len(vy), train_val_seconds=elapsed,
                  test_n=len(truth), test_correct=int(pred.eq(truth).sum()),
                  fused_correct=int(other.eq(truth).sum()), matches=int(pred.eq(other).sum()),
                  max_logit_error=float((a-b).abs().max()), original=profile(net,test_x),
                  deploy=profile(folded,test_x))
    np.savez_compressed(out/"predictions.npz", truth=truth.cpu().numpy(),
                        pred=pred.cpu().numpy(), fused=other.cpu().numpy())
    save(out/"deploy.pt",folded.state_dict())
    save(out/"final.json", result)
    print("done", result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--job",type=int,choices=range(len(JOBS)),help="Default: run the eight jobs serially")
    parser.add_argument("--device",type=int,default=0)
    args=parser.parse_args()
    for index in range(len(JOBS)) if args.job is None else [args.job]:
        train(index,args.device)

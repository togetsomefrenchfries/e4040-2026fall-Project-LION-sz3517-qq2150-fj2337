# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: Two-epoch ImageNet pilot with the original 120-epoch schedule.
# Design reference: Ding et al., sections 3-4, https://arxiv.org/pdf/2101.03697

"""Independent, AI-assisted ImageNet experiments for Ding et al. arXiv:2101.03697 §4.1–4.2.
Run with python or torchrun. Only locally generated checkpoints are eligible for resume.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler, Subset, TensorDataset

from network import Classifier, FACTORIAL
from train import make_datasets


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + ".part")
    if path.suffix == ".pt":
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def reduce_sum(t):
    if dist.is_initialized():
        dist.all_reduce(t)
    return t


def get_data(args):
    if args.smoke:
        generator = torch.Generator().manual_seed(37)
        return tuple(TensorDataset(torch.randn(n, 3, 224, 224, generator=generator),
                                   torch.arange(n)) for n in (8, 4))
    train, val = make_datasets(args)
    # Published sizes: https://www.image-net.org/download.php
    if args.subset:
        spec = json.loads(args.subset.read_text())
        if spec["train"] != 320292 or spec["val"] != 50000 or spec["classes"] != 1000:
            raise ValueError("Unexpected frozen subset")
        for split, dataset in (("train", train), ("val", val)):
            paths = hashlib.sha256()
            for filename, label in dataset.samples:
                path = Path(filename)
                if path.parent.name != f"{label:04d}":
                    raise ValueError("Inconsistent label mapping")
                paths.update(f"{label:04d}/{path.name}\n".encode())
            if len(dataset) != spec[split] or paths.hexdigest() != spec[split+"_sha256"]:
                raise ValueError("Changed subset: " + split)
    elif len(train) != 1281167 or len(val) != 50000:
        raise ValueError(f"Incomplete ImageNet-1K: {len(train)} train, {len(val)} validation")
    if not np.all(np.bincount(val.targets, minlength=1000) == 50):
        raise ValueError("Validation is not balanced at 50 examples per class")
    if (args.data / "train").resolve() == (args.data / "val").resolve():
        raise ValueError("Training and validation paths are identical")
    return train, val


@torch.no_grad()
def evaluate(model, validation, device, deployed=None):
    model.eval()
    if dist.is_initialized():
        for buffer in model.buffers():
            dist.broadcast(buffer, 0)
    sums = torch.zeros(6, dtype=torch.long, device=device)
    error = torch.zeros((), device=device)
    for x, y in validation:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        hits = logits.topk(5).indices == y[:, None]
        sums[0] += len(y)
        sums[1] += hits[:, 0].sum()
        sums[2] += hits.sum()
        if deployed is not None:
            other = deployed(x)
            hit = other.topk(5).indices == y[:, None]
            sums[3] += hit[:, 0].sum()
            sums[4] += hit.sum()
            sums[5] += logits.argmax(1).eq(other.argmax(1)).sum()
            error = torch.maximum(error, (logits - other).abs().max())
    n, a, b, fa, fb, agreement = reduce_sum(sums).tolist()
    result = dict(count=n, top1=a/n, top5=b/n)
    if deployed is not None:
        if dist.is_initialized():
            dist.all_reduce(error, op=dist.ReduceOp.MAX)
        result.update(fused_top1=fa/n, fused_top5=fb/n, matches=agreement, max_error=error.item())
    return result


@torch.no_grad()
def benchmark(model, device, smoke):
    if device.type != "cuda":
        return None
    n, loops = (2, 2) if smoke else (128, 50)
    x = torch.randn(n, 3, 224, 224, device=device).contiguous(memory_format=torch.channels_last)
    for _ in range(loops):
        model(x)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(loops):
        model(x)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return dict(batch=n, warmup=loops, timed=loops, seconds=seconds, images_s=n*loops/seconds)


def run(args, variant, data, rank, world, device):
    train, val = data
    root = args.out / f"{args.arch}_{variant}_s{args.seed}"
    latest = root / "resume.pt"
    meta = dict(arch=args.arch, variant=variant, seed=args.seed, epochs=args.epochs,
                data="synthetic" if args.smoke else str(args.data.resolve()),
                sizes=[len(train), len(val)], world=world, global_batch=args.batch,
                microbatch=args.micro, workers=args.workers, lr=0.1, momentum=0.9,
                decay=1e-4, precision="fp32", torch=str(torch.__version__),
                accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                code={p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                      for p in ("network.py", "train.py", "paper_run.py")})
    if args.subset:
        meta["subset"] = json.loads(args.subset.read_text())
    config = root / "config.json"
    if rank == 0:
        root.mkdir(parents=True, exist_ok=args.resume)
        if config.exists() and json.loads(config.read_text()) != meta:
            raise ValueError(f"Cannot resume a different configuration: {root}")
        atomic(config, meta)
        print("starting", meta, flush=True)
    barrier()
    if args.resume and (root / "final.json").exists():
        return
    torch.manual_seed(args.seed)
    model = Classifier(args.arch, variant).to(device, memory_format=torch.channels_last)
    net = nn.parallel.DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    groups = [dict(params=[p for p in model.parameters() if p.ndim > 1], weight_decay=1e-4),
              dict(params=[p for p in model.parameters() if p.ndim == 1], weight_decay=0.)]
    opt = torch.optim.SGD(groups, lr=.1, momentum=.9)
    history = []
    if args.resume and latest.exists():
        state = torch.load(latest, map_location="cpu", **({"weights_only": True}
                           if int(torch.__version__.split(".")[0]) >= 2 else {}))
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        del state

    sampler = DistributedSampler(train, num_replicas=world, rank=rank, seed=args.seed)
    params = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    loader = DataLoader(train, batch_size=args.micro, sampler=sampler, **params)
    # No sampler padding on validation, so all 50,000 images are counted exactly once.
    valid = DataLoader(Subset(val, range(rank, len(val), world)), batch_size=args.micro, **params)
    local_batch = args.batch // world
    updates = math.ceil(len(sampler) / local_batch)
    accumulate = local_batch // args.micro
    for epoch in range(len(history), min(args.epochs, args.stop_after)):
        net.train()
        sampler.set_epoch(epoch)
        seed = args.seed + 10000 * epoch + rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        start = time.perf_counter()
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        for i, (x, y) in enumerate(loader):
            step = i // accumulate
            if i % accumulate == 0:
                opt.zero_grad(set_to_none=True)
                size = min(local_batch, len(sampler) - step * local_batch)
                progress = (epoch * updates + step) / (args.epochs * updates)
                lr = .05 * (1 + math.cos(math.pi * progress))
                for group in opt.param_groups:
                    group["lr"] = lr
            end = (i+1) % accumulate == 0 or i+1 == len(loader)
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with net.no_sync() if world > 1 and not end else contextlib.nullcontext():
                scores = net(x)
                loss = nn.functional.cross_entropy(scores, y, reduction="sum")
                (loss / size).backward()
            totals[0] += loss.detach()
            totals[1] += scores.detach().argmax(1).eq(y).sum()
            totals[2] += len(y)
            if end:
                opt.step()
                if rank == 0 and (step == 0 or (step+1) % 100 == 0):
                    avg = (totals[0]/totals[2]).item()
                    print(f"{variant} epoch={epoch+1} step={step+1}/{updates} lr={lr:.6g} "
                          f"local_loss={avg:.4f} seconds={time.perf_counter()-start:.1f}", flush=True)
                    if not math.isfinite(avg):
                        raise FloatingPointError("Nonfinite loss")
        loss, hits, n = reduce_sum(totals).tolist()
        val_row = evaluate(model, valid, device)
        if val_row["count"] != len(val):
            raise RuntimeError("Validation count changed")
        row = dict(epoch=epoch+1, loss=loss/n, train_top1=hits/n, train_samples=int(n),
                   val=val_row, seconds=time.perf_counter()-start, last_lr=lr)
        new_best = not history or val_row["top1"] > max(h["val"]["top1"] for h in history)
        history.append(row)
        if rank == 0:
            print(row, flush=True)
            atomic(latest, dict(model=model.state_dict(), optimizer=opt.state_dict(), history=history))
            atomic(root / "history.json", history)
            if new_best:
                atomic(root / "best.pt", model.state_dict())
        barrier()

    if len(history) < args.epochs:
        return
    model.eval()
    if dist.is_initialized():
        for buf in model.buffers():
            dist.broadcast(buf, 0)
    folded = model.export().to(memory_format=torch.channels_last)
    final = evaluate(model, valid, device, folded)
    if rank == 0:
        atomic(root / "deploy.pt", folded.state_dict())
        final.update(best=max(history, key=lambda x: x["val"]["top1"]),
                     last_epoch=history[-1]["epoch"], synthetic=args.smoke)
        try:
            final["before"] = benchmark(model, device, args.smoke)
            final["deployed"] = benchmark(folded, device, args.smoke)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            final["benchmark_error"] = str(exc)
        atomic(root / "final.json", final)
        print("completed", variant, final, flush=True)
    barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--subset", type=Path, help="Frozen subset sizes and ordered path digests")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arch", choices=["A0", "B0"], default="B0")
    parser.add_argument("--variants", nargs="+", choices=FACTORIAL,
                        default=["full", "plain", "no_1x1", "no_identity"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--micro", type=int, default=32)
    parser.add_argument("--stop-after", type=int, default=2, help="Preserve the 120-epoch LR schedule but stop after this epoch")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Only synthetic 224x224 plumbing test")
    parser.add_argument("--local-rank", "--local_rank", type=int, default=int(os.getenv("LOCAL_RANK", 0)))
    args = parser.parse_args()
    if not 1 <= args.stop_after <= 120:
        parser.error("--stop-after must be in 1..120")
    args.batch, args.epochs, args.per_class = 256, 120, 0
    world = int(os.getenv("WORLD_SIZE", 1))
    if args.smoke:
        args.out = args.out / "synthetic_only"
        args.batch, args.epochs, args.micro, args.workers = 4*world, 1, 2, 0
    elif not args.data or not torch.cuda.is_available():
        parser.error("Full training requires --data with ImageNet-1K and a visible GPU")
    if args.micro < 1 or args.batch % (args.micro * world):
        parser.error("microbatch times GPU count must divide 256")
    torch.set_num_threads(2)
    device = torch.device("cuda", args.local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cpu" and os.name == "nt":
        # Avoid a native crash in the PyTorch 1.12 Windows CPU backward kernel.
        torch.backends.mkldnn.enabled = False
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group("nccl")
    try:
        rank = dist.get_rank() if world > 1 else 0
        data = get_data(args)
        for variant in args.variants:
            run(args, variant, data, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

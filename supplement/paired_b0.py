# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: Matched training of the independent and reference B0 models.
# Reference model only: Ding et al. (MIT), imported via author_b0.py.
# https://github.com/DingXiaoH/RepVGG/blob/eae7c5204001eaf195bbe2ee72fb6a37855cce33/repvgg.py

"""Compare an independent B0 factorial ablation to the upstream full B0, from scratch."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.datasets import CIFAR10, CIFAR100

from mini100 import train as train_mini, write
from network import Classifier, FACTORIAL

SPECS={"c10":(10,32,50000),"c100":(100,32,50000),"tiny":(200,64,100000),"mini":(100,224,12800)}
EPOCHS=20
BATCH=256
SEEDS=(42,123)
OPTIONS=(*FACTORIAL,"author")
RUNS=Path("paired")

def make_net(data, variant):
    classes, side, _=SPECS[data]
    if variant=="author":
        import author_b0
        return author_b0.model(classes,side)
    net=Classifier("B0",variant)
    net.head=nn.Linear(net.head.in_features,classes)
    if side==32:
        for b in net.trunk[0].paths.values():
            b[0].stride=(1,1)
    return net

def arrays(data,train):
    if data=="tiny":
        file="data/tiny_"+("train" if train else "val")
        return np.load(file+"_x.npy",mmap_mode="c"), np.load(file+"_y.npy")
    ds=CIFAR10("data",train=train) if data=="c10" else CIFAR100("data",train=train)
    return ds.data, np.array(ds.targets,dtype=np.int64)

def pixels(data,device,train,stats=None):
    classes, side, count=SPECS[data]
    size=count if train else 10000
    images, labels=arrays(data,train)
    assert images.shape==(size,side,side,3) and images.dtype==np.uint8
    assert len(labels)==size and np.array_equal(np.bincount(labels),np.full(classes,size//classes))
    x=torch.from_numpy(images).to(device=device,dtype=torch.float32).div_(255)
    if train:
        sd,mu=torch.std_mean(x,dim=(0,1,2),unbiased=False)
        stats=(mu,sd)
    x.sub_(stats[0]).div_(stats[1])
    return x.permute(0,3,1,2),torch.from_numpy(labels).to(device),stats

def augment(x):
    n,_,side,_=x.shape
    axis=torch.arange(side,device=x.device)
    offsets=torch.randint(9,(2,n,1,1),device=x.device)
    flip=torch.rand(n,1,1,device=x.device)<.5
    cols=torch.where(flip,side-1-axis,axis)+offsets[1]
    rows=offsets[0]+axis[:,None]
    padded=nn.functional.pad(x,(4,4,4,4)).permute(0,2,3,1)
    return padded[torch.arange(n,device=x.device)[:,None,None],rows,cols].permute(0,3,1,2)

@torch.no_grad()
def evaluate(out,cfg,net,device,stats):
    net.eval()
    if cfg["variant"]=="author":
        import author_b0
        deploy=author_b0.convert(net)
    else:
        deploy=net.export()
    deploy.to(device=device,memory_format=torch.channels_last)
    write(out/"last.pt",net.state_dict())
    write(out/"deploy.pt",deploy.state_dict())
    x,y,_=pixels(cfg["dataset"],device,False,stats)
    def predict(model):
        return torch.cat([model(b) for b in x.split(BATCH)])
    a,b=predict(net),predict(deploy)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    pred,other=a.topk(5).indices,b.argmax(1)
    result=dict(**cfg,top1=int((pred[:,0]==y).sum()),top5=int((pred==y[:,None]).sum()),
                fused_top1=int((other==y).sum()),agreement=int((pred[:,0]==other).sum()),
                max_error=float((a-b).abs().max()))
    np.savez_compressed(out/"predictions.npz",target=y.cpu().numpy().astype("uint8"),
                        top5=pred.cpu().numpy().astype("uint8"),fused=other.cpu().numpy().astype("uint8"))
    write(out/"final.json",result)
    print("finished",result)

def run(data,variant,seed,index,matched=False):
    RUNS.mkdir(exist_ok=True)
    out=RUNS/f"{data}_{variant}_s{seed}"
    if data=="mini":
        import author_b0
        assert variant=="author"
        selection=Path(__file__).resolve().parents[1]/"results/supplement/selection.json"
        assert hashlib.sha256(selection.read_bytes()).hexdigest()=="8e0c2ff42a24108dc1eb3ead0eee10feb1675efe564c2a1f67010ee737eb6f98"
        return train_mini(index,reference=author_b0,seed_override=seed,out_override=out,
                          selection_path=selection,steps=6000,log_only=matched)
    out.mkdir()
    device=torch.device("cuda",index)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    net=make_net(data,variant).to(device,memory_format=torch.channels_last)
    x,y,stats=pixels(data,device,True)
    steps=math.ceil(len(y)/BATCH)*EPOCHS
    cfg=dict(dataset=data,variant=variant,seed=seed,epochs=EPOCHS,steps=steps,arch="B0",
             classes=SPECS[data][0],side=x.size(2),train=len(y),validation=10000,batch=BATCH,
             precision="FP32",device=index,torch=str(torch.__version__),lr=.1,momentum=.9,decay=.0001,
             mean=stats[0].tolist(),std=stats[1].tolist(),parameters=sum(p.numel() for p in net.parameters()))
    if variant=="author":
        import author_b0
        cfg["upstream"]=author_b0.COMMIT
    write(out/"config.json",cfg)
    print(cfg)
    opt=torch.optim.SGD([dict(params=[p for p in net.parameters() if p.ndim>1],weight_decay=1e-4),
                         dict(params=[p for p in net.parameters() if p.ndim==1])],lr=.1,momentum=.9,foreach=True)
    t0=time.perf_counter()
    history=[]
    step=0
    for ep in range(6 if matched else EPOCHS):
        torch.manual_seed(10000*(ep+1)+seed)
        order=torch.randperm(len(y),device=device)
        totals=torch.zeros(2,device=device)
        for idx in order.split(BATCH):
            lr=.05*(1+math.cos(math.pi*step/steps))
            for group in opt.param_groups:
                group["lr"]=lr
            opt.zero_grad(set_to_none=True)
            a=net(augment(x[idx]))
            loss=nn.functional.cross_entropy(a,y[idx])
            loss.backward()
            opt.step()
            totals[0]+=loss.detach()*len(idx)
            totals[1]+=(a.detach().argmax(1)==y[idx]).sum()
            step+=1
        loss_mean,acc=(totals/len(y)).tolist()
        row=dict(step=step,epoch=ep+1,lr=lr,loss=loss_mean,train_top1=acc,seconds=time.perf_counter()-t0)
        print(row)
        history.append(row)
        write(out/"history.json",history)
    if matched:
        assert step == 2346
        return
    assert step==steps
    del x,y
    evaluate(out,dict(**cfg,seconds=history[-1]["seconds"]),net,device,stats)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",choices=SPECS)
    p.add_argument("variant",choices=OPTIONS)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("index",type=int)
    p.add_argument("--matched",action="store_true",help="Stop at the shared training epoch; no validation")
    a=p.parse_args()
    if a.data=="mini" and a.variant!="author":
        p.error("For independent ImageNet runs, use mini100.py")
    if a.matched and (a.data not in ("tiny","mini") or a.variant not in ("author","full")):
        p.error("Matched logs exist only for Tiny ImageNet and custom ImageNet full B0")
    if a.matched:
        RUNS=Path("matched")
    run(a.data,a.variant,a.seed,a.index,a.matched)

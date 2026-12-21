# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: Initialization, gradient and numerical equivalence checks.
# Reference model only: Ding et al. (MIT), imported via author_b0.py.
# https://github.com/DingXiaoH/RepVGG/blob/eae7c5204001eaf195bbe2ee72fb6a37855cce33/repvgg.py

"""CPU preflight, before any fitting. Save evaluation labels separately for offline checks."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from paired_b0 import SPECS, SEEDS, make_net, arrays, pixels, augment
import author_b0

def canonical(net,ours):
    if ours:
        return [p for unit in net.trunk for p in unit.paths.values()]+[net.head]
    blocks=[net.stage0]+[b for stage in [net.stage1,net.stage2,net.stage3,net.stage4] for b in stage]
    return [p for b in blocks for p in (b.rbr_dense,b.rbr_1x1,b.rbr_identity) if p is not None]+[net.linear]

def check(data,seed):
    classes,side,_=SPECS[data]
    torch.manual_seed(seed)
    a=make_net(data,'full')
    torch.manual_seed(seed)
    b=make_net(data,'author')
    pairs=list(zip(canonical(a,True),canonical(b,False),strict=True))
    params=[]
    for ua,ub in pairs:
        for pa,pb in zip(ua.parameters(),ub.parameters(),strict=True):
            assert torch.equal(pa,pb)
            params.append((pa,pb))
    size=sum(p.numel() for p,_ in params)
    assert size==sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())
    x=torch.randn(3,3,side,side)
    target=torch.arange(3)
    pre,ref=a(x),b(x)
    torch.testing.assert_close(pre,ref)
    for y in [pre,ref]:
        nn.functional.cross_entropy(y,target).backward()
    gap=max((p.grad-q.grad).abs().max().item() for p,q in params)
    with torch.no_grad():
        a.eval()
        b.eval()
        y=a(x)
        z=b(x)
        da=a.export()(x)
        db=author_b0.convert(b)(x)
        torch.testing.assert_close(y,z)
        for out in (da,db):
            torch.testing.assert_close(y,out,rtol=1e-4,atol=1e-5)
    return dict(data=data,seed=seed,parameters=size,identical_init=True,grad_max=gap,
                train_max=float((pre-ref).detach().abs().max()),eval_max=float((y-z).abs().max()),
                independent_fold_max=float((da-y).abs().max()),upstream_fold_max=float((db-z).abs().max()))

def main():
    torch.set_num_threads(3)
    checks=[]
    labels={}
    for data,(nc,side,n) in SPECS.items():
        if data=='mini':
            y=np.repeat(np.arange(100),50)
        else:
            for train in (True,False):
                x,y=arrays(data,train)
                assert x.shape==(n if train else 10000,side,side,3)
                assert np.array_equal(np.bincount(y),np.full(nc,len(x)//nc))
                a=augment(torch.from_numpy(x[:3]).permute(0,3,1,2).float())
                assert a.shape==(3,3,side,side)
        labels[data]=y.astype('uint8')
        for seed in SEEDS:
            r=check(data,seed)
            print(r)
            checks.append(r)
    np.savez_compressed("truth.npz",**labels)
    Path("preflight.json").write_text(json.dumps(dict(checks=checks,upstream=author_b0.COMMIT,
        hashes=author_b0.HASHES,labels={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in labels.items()}),indent=2))
if __name__=="__main__":
    main()

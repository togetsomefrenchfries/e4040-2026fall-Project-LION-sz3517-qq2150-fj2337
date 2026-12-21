# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: Checkpoint transfer and matched-weight inference.
# Reference model only: Ding et al. (MIT), imported via author_b0.py.
# https://github.com/DingXiaoH/RepVGG/blob/eae7c5204001eaf195bbe2ee72fb6a37855cce33/repvgg.py

"""Check that both implementations can consume each other's learned full B0 weights.
Only local state dictionaries are read. Independent conversions are compared on CPU.
"""
import contextlib
import io
import json
from pathlib import Path
import torch
import numpy as np
from check_pair import canonical
from paired_b0 import arrays,make_net,SPECS,SEEDS
from mini100 import Images,write
import author_b0

def location(data,variant,seed):
    if data=="mini" and variant=="full":
        return Path(f"mini60/n128_full_s{seed}")
    return Path(f"paired/{data}_{variant}_s{seed}")

def examples(data, cfg):
    rng=np.random.default_rng(72863)
    indices=rng.choice(cfg["validation"],64,replace=False)
    if data=="mini":
        raw=json.loads((Path(__file__).resolve().parents[1]/"results/supplement/selection.json").read_text())
        ds=Images(raw,128,"val")
        x=torch.stack([ds[i][0] for i in indices])
        mu,sd=(.485,.456,.406),(.229,.224,.225)
    else:
        x=torch.from_numpy(arrays(data,False)[0][indices]).permute(0,3,1,2)
        mu,sd=cfg["mean"],cfg["std"]
    return ((x.float()/255-torch.tensor(mu)[None,:,None,None])/torch.tensor(sd)[None,:,None,None]).contiguous()

@torch.no_grad()
def check(data,variant,seed):
    parent=location(data,variant,seed)
    cfg=json.loads((parent/'final.json').read_text())
    x=examples(data,cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        a=make_net(data,"full")
        b=make_net(data,"author")
    ours=variant=='full'
    src,dst=(a,b) if ours else (b,a)
    src.load_state_dict(torch.load(parent/"last.pt",map_location="cpu",weights_only=True))
    # Match by block and branch; transfer trainable parameters and running BN buffers.
    copied=0
    for u,v in zip(canonical(src,ours),canonical(dst,not ours),strict=True):
        for t,w in zip(u.state_dict().values(),v.state_dict().values(),strict=True):
            assert t.shape==w.shape and t.dtype==w.dtype
            w.copy_(t)
            copied+=1
    assert copied==len(src.state_dict())==len(dst.state_dict())
    a.eval()
    b.eval()
    da=a.export()
    db=author_b0.convert(b)
    y,z,ya,zb=[torch.cat([m(part) for part in x.split(8)]) for m in (a,b,da,db)]
    assert all(t.isfinite().all() for t in (y,z,ya,zb))
    return dict(data=data,variant=variant,seed=seed,tensors=copied,n=len(x),
                max_error=float((y-z).abs().max()),matches=int((y.argmax(1)==z.argmax(1)).sum()),
                independent_fused_error=float((y-ya).abs().max()),author_fused_error=float((z-zb).abs().max()),
                fused_matches=int((ya.argmax(1)==zb.argmax(1)).sum()))

if __name__=="__main__":
    torch.set_num_threads(4)
    dest=Path("transfers.json")
    results=[]
    for data in SPECS:
        for variant in ['full','author']:
            for seed in SEEDS:
                if any((r["data"],r["variant"],r["seed"])==(data,variant,seed) for r in results):
                    continue
                if not (location(data,variant,seed)/"final.json").is_file():
                    continue
                r=check(data,variant,seed)
                results.append(r)
                print(r)
                write(dest,results)
    print(len(results),"available full-model checkpoints checked")

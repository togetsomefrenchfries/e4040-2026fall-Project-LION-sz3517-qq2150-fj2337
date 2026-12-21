# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: Reference model adapter and source integrity checks.
# Reference model only: Ding et al. (MIT), imported via author_b0.py.
# https://github.com/DingXiaoH/RepVGG/blob/eae7c5204001eaf195bbe2ee72fb6a37855cce33/repvgg.py
# https://github.com/DingXiaoH/RepVGG/blob/eae7c5204001eaf195bbe2ee72fb6a37855cce33/se_block.py

"""Adapter for the upstream MIT-licensed RepVGG model. Upstream files remain unmodified."""
from pathlib import Path
import sys
import hashlib
import torch
from torch import nn

COMMIT = "eae7c5204001eaf195bbe2ee72fb6a37855cce33"
HASHES = {
    'repvgg.py':'8d8c9698a97b5a8e497a0e6072f3235c24385a73c7d1cf3e42bf99a1b67b47c9',
    'se_block.py':'9ecc3e47c0c0c351c703a3e95018f65dc90915ca9797c976ee800da22474fdad',
    'LICENSE':'4867dd8b649487e737b1ef1abc1517a89bb0a6eac7d16bf0fa7d360ebe00f995',
}
UPSTREAM = Path(__file__).resolve().parent / "upstream"

def verify_files():
    for file, checksum in HASHES.items():
        if hashlib.sha256((UPSTREAM/file).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Upstream file mismatch: {file}")

def fetch():
    from urllib.request import urlopen
    UPSTREAM.mkdir(exist_ok=True)
    for file,checksum in HASHES.items():
        if (UPSTREAM/file).exists():
            continue
        with urlopen(f"https://raw.githubusercontent.com/DingXiaoH/RepVGG/{COMMIT}/{file}",timeout=45) as f:
            content=f.read()
        if hashlib.sha256(content).hexdigest()!=checksum:
            raise ValueError(file)
        (UPSTREAM/file).write_bytes(content)
    verify_files()

def model(classes,side):
    verify_files()
    sys.path.insert(0,str(UPSTREAM))
    try:
        import repvgg
        assert Path(repvgg.__file__).resolve() == UPSTREAM/'repvgg.py'
        net=repvgg.create_RepVGG_B0(deploy=False)
    finally:
        sys.path.pop(0)
    net.linear=nn.Linear(net.linear.in_features,classes)
    if side==32:
        net.stage0.rbr_dense.conv.stride=(1,1)
        net.stage0.rbr_1x1.conv.stride=(1,1)
    return net

@torch.no_grad()
def convert(net):
    import repvgg
    return repvgg.repvgg_model_convert(net.eval(),do_copy=True).eval()

if __name__=="__main__":
    fetch()

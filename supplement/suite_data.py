# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: CIFAR and Tiny ImageNet preparation.
# Sources: https://www.cs.toronto.edu/~kriz/cifar.html and https://cs231n.stanford.edu/tiny-imagenet-200.zip

"""Materialize the two additional official datasets offline. Does not touch ImageNet-1K."""
from pathlib import Path
import hashlib
import io
import json
import tarfile
import zipfile
import shutil

import numpy as np
from PIL import Image

def check(file, md5):
    with open(file,'rb') as f:
        h=hashlib.md5()
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    if h.hexdigest()!=md5:
        raise ValueError(file)

def cifar100():
    check('cifar-100-python.tar.gz','eb9058c3a382ffc7106e4002c42a8d85')

    out=Path("data/cifar-100-python")
    out.mkdir(parents=True,exist_ok=True)
    with tarfile.open("cifar-100-python.tar.gz") as t:
        for name in ['train','test','meta']:
            m=t.getmember('cifar-100-python/'+name)
            assert m.isfile()
            with t.extractfile(m) as fp,(out/name).open('wb') as dst:
                shutil.copyfileobj(fp,dst)

def tiny():
    check("tiny-imagenet-200.zip","90528d7ca1a48142e341f4ef8d21d0de")
    Path("data").mkdir(exist_ok=True)
    with zipfile.ZipFile('tiny-imagenet-200.zip') as z:
        root="tiny-imagenet-200/"
        ids=sorted(z.read(root+'wnids.txt').decode().split())
        assert len(set(ids))==len(ids)==200
        (Path('data')/'tiny_classes.json').write_text(json.dumps(ids))
        train=[(f'train/{k}/images/{k}_{j}.JPEG',i) for i,k in enumerate(ids) for j in range(500)]
        ann=z.read(root+'val/val_annotations.txt').decode().splitlines()
        val=sorted(('val/images/'+s.split()[0],ids.index(s.split()[1])) for s in ann)
        for tag,rows,count in [('train',train,500),('val',val,50)]:
            y=np.array([r[1] for r in rows],dtype=np.int64)
            assert len(set(r[0] for r in rows))==len(rows)==200*count
            assert np.all(np.bincount(y)==count)
            file='data/tiny_'+tag
            x=np.lib.format.open_memmap(file+'_x.npy',mode='w+',dtype='uint8',shape=(len(rows),64,64,3))
            for i,(name,_) in enumerate(rows):
                with Image.open(io.BytesIO(z.read(root+name))) as im:
                    assert im.size==(64,64)
                    x[i]=np.asarray(im.convert("RGB"))
            x.flush()
            np.save(file+'_y.npy',y)
            print(tag, x.shape, hashlib.sha256(y.tobytes()).hexdigest())
    print('data ready')

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("dataset", choices=("tiny","cifar100","cifar10"))
    args=p.parse_args()
    if args.dataset=="cifar10":
        from torchvision.datasets import CIFAR10
        CIFAR10("data",train=True,download=True)
        CIFAR10("data",train=False,download=False)
    elif args.dataset=="tiny":
        tiny()
    else:
        cifar100()

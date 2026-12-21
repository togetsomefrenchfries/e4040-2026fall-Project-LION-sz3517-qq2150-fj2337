# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: Restore the fixed ImageNet selection from local shards.
# Source: https://huggingface.co/datasets/dark-xet/imagenet-1k-wds/tree/58c00d716858f814f5b92241551d612ae292ca9c

"""Restore the selected photos from authorized local WebDataset shards. No network access."""
import argparse
from pathlib import Path
import json
import hashlib
import tarfile

ARCHIVE = Path(__file__).resolve().parents[1]/"results/supplement"
SPLIT = json.loads((ARCHIVE/"selection.json").read_text())
# Manifest names are the original shard number and the zero-based image index in that shard.
SOURCE = "https://huggingface.co/datasets/dark-xet/imagenet-1k-wds/tree/" + SPLIT["source"]["revision"]


def unpack(path, dest, split, shard, selected=None):
    photos, labels = {}, {}
    with tarfile.open(path,"r:") as tar:
        for item in tar:
            if not item.isfile() or "." not in item.name:
                continue
            key, ext = item.name.rsplit(".",1)
            if ext not in ("cls","jpg","jpeg","png"):
                continue
            bucket = labels if ext=="cls" else photos
            if key in bucket or not 0 < item.size < 32*1024**2:
                raise ValueError(item.name)
            bucket[key] = item
        if not photos or photos.keys()!=labels.keys():
            raise ValueError("Invalid shard "+str(path))
        for i,(key,item) in enumerate(photos.items()):
            name = f"{shard}_{i:05d}.jpg"
            if selected is not None and name not in selected:
                continue
            label = int(tar.extractfile(labels[key]).read())
            if not 0 <= label < 1000 or (selected is not None and selected[name]!=label):
                raise ValueError(f"Label mismatch in {path} at {i}")
            target = dest / split / f"{label:04d}" / name
            target.parent.mkdir(parents=True,exist_ok=True)
            content = tar.extractfile(item).read()
            if target.exists():
                if target.read_bytes()!=content:
                    raise ValueError(f"Different image already exists: {target}")
            else:
                target.write_bytes(content)


def check(dest, pilot):
    for split in ["train","val"]:
        for row in SPLIT["rows"]:
            for name in row[split]:
                target = dest/split/f"{row['label']:04d}"/name
                if not target.is_file() or target.stat().st_size==0:
                    raise FileNotFoundError(target)
        if pilot:
            paths = sorted((dest/split).glob("*/*.jpg"))
            h=hashlib.sha256()
            for p in paths:
                h.update(f"{p.parent.name}/{p.name}\n".encode())
            if len(paths)!=SPLIT["source"][split] or h.hexdigest()!=SPLIT["source"][split+"_sha256"]:
                raise ValueError("Unexpected pilot data: "+split)
    duplicates=json.loads((ARCHIVE/"duplicates.json").read_text())
    for digest,group in duplicates.items():
        for item in group:
            p=dest/item["split"]/f"{item['label']:04d}"/item["name"]
            if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
                raise ValueError(p)
    if pilot:
        (dest/"subset.json").write_text(json.dumps(SPLIT["source"],indent=2))
    print("Verified selected paths and duplicate hashes in", dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards",type=Path,help="Existing tar directory. Omit to verify extracted data.")
    p.add_argument("--pilot",action="store_true",help="Also restore all 1,000 classes used in the pilot")
    p.add_argument("--list",action="store_true",help="Print the pinned source and required shard names")
    args=p.parse_args()
    dest=Path("images")
    if args.list:
        print(SOURCE)
    for split,prefix,width in [("train","train",4),("val","validation",2)]:
        selected={name:r["label"] for r in SPLIT["rows"] for name in r[split]}
        for i in range(SPLIT["source"][split+"_shards"]):
            shard=str(i).zfill(width)
            name=f"imagenet1k-{prefix}-{shard}.tar"
            if args.list:
                print(name)
            elif args.shards:
                unpack(args.shards/name,dest,split,shard,None if args.pilot else selected)
    if not args.list:
        check(dest,args.pilot)


if __name__=="__main__":
    main()

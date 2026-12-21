# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: Training transforms and image augmentation.
# Design reference: Ding et al., sections 3-4, https://arxiv.org/pdf/2101.03697

"""Shared image transforms used by the CIFAR and pilot runs."""
import torch
from torch import nn
from torchvision import datasets, transforms

def make_datasets(args):
    normal = transforms.Normalize([.485, .456, .406], [.229, .224, .225])
    train = datasets.ImageFolder(args.data / "train", transforms.Compose([
        transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normal]))
    val = datasets.ImageFolder(args.data / "val", transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normal]))
    if len(train.classes) != 1000 or train.class_to_idx != val.class_to_idx:
        raise ValueError("Expected ImageNet-1K train/val with matching class folders")
    return train, val


def augment(x):
    # Symmetric zero padding in normalized space. Independent per-image crop & flip.
    indices = torch.arange(32, device=x.device)
    n = x.size(0)
    offsets = torch.randint(9, (2, n, 1, 1), device=x.device)
    flip = torch.rand(n, 1, 1, device=x.device) < .5
    cols = torch.where(flip, 31 - indices, indices) + offsets[1]
    rows = offsets[0] + indices[:, None]
    padded = nn.functional.pad(x, (4, 4, 4, 4)).permute(0, 2, 3, 1)
    return padded[torch.arange(n, device=x.device)[:, None, None], rows, cols].permute(0, 3, 1, 2)

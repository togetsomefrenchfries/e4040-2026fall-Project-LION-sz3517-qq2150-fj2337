# Team LION | Supplementary experiments | Separate from the core team work log.
# Date added: 2026-12-20 (ET) | Repository submitter: JinFangZhuo (fj2337).
# Written with OpenAI Codex assistance. Separate from the core student Keras project.
# Purpose: Independent RepVGG blocks, architectures, branch fusion and profiling.
# Design reference: Ding et al., sections 3-4, https://arxiv.org/pdf/2101.03697

"""AI-assisted independent study. Design reference: Ding et al., arXiv:2101.03697, §3 and Tables 2, 3, 6, 7."""
import copy

import torch
from torch import nn

# (output channels, repetitions). Every ImageNet stage downsamples at entry.
LAYOUT = {
    "compact": [(32, 2), (64, 2), (128, 2), (256, 2)],
    "A0": [(48, 1), (48, 2), (96, 4), (192, 14), (1280, 1)],
    "B0": [(64, 1), (64, 4), (128, 6), (256, 16), (1280, 1)],
}
FACTORIAL = ("plain", "no_1x1", "no_identity", "full")
VARIANTS = FACTORIAL + ("raw_identity", "post_bn", "branch_relu")


class Unit(nn.Module):
    def __init__(self, cin, cout, step, variant, compact, groups=1):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        # Keras retention 0.99 corresponds to PyTorch update fraction 0.01.
        def norm():
            return nn.BatchNorm2d(cout, eps=0.001, momentum=0.01) if compact else nn.BatchNorm2d(cout)

        self.paths = nn.ModuleDict()
        sizes = [3] if variant in ("plain", "no_1x1") else [3, 1]
        for k in sizes:
            op = nn.Conv2d(cin, cout, k, step, k // 2, groups=groups, bias=False)
            self.paths[str(k)] = nn.Sequential(op, nn.Identity() if variant == "post_bn" else norm())
        if cin == cout and step == 1 and variant not in ("plain", "no_identity"):
            self.paths["skip"] = norm() if variant not in ("raw_identity", "post_bn") else nn.Identity()
        self.after = norm() if variant == "post_bn" else nn.Identity()

    def forward(self, x):
        total = None
        for path in self.paths.values():
            term = path(x)
            if self.variant == "branch_relu":
                term = term.relu()
            total = term if total is None else total + term
        return self.after(total).relu()

    @torch.no_grad()
    def export(self):
        if self.training:
            raise ValueError("Set eval mode before using running moments")
        if self.variant == "branch_relu":
            raise ValueError("Cannot absorb branch nonlinearities into a convolution")
        main = self.paths["3"][0]
        conv = nn.Conv2d(main.in_channels, main.out_channels, 3, main.stride, 1,
                         groups=main.groups, device=main.weight.device, dtype=main.weight.dtype)
        w, b = conv.weight.zero_(), conv.bias.zero_()

        def affine(bn):
            if isinstance(bn, nn.Identity):
                return torch.ones_like(b), torch.zeros_like(b)
            gain = bn.weight * (bn.running_var + bn.eps).rsqrt()
            return gain, bn.bias - gain * bn.running_mean

        for name, path in self.paths.items():
            if name == "skip":
                scale, offset = affine(path)
                # Grouped kernels store only the channels local to each group.
                rows = torch.arange(b.numel(), device=b.device)
                w[rows, rows % w.size(1), 1, 1] += scale
            else:
                scale, offset = affine(path[1])
                view = w if name == "3" else w[:, :, 1:2, 1:2]
                view.addcmul_(path[0].weight, scale[:, None, None, None])
            b.add_(offset)
        gain, shift = affine(self.after)
        w.mul_(gain[:, None, None, None])
        b.mul_(gain).add_(shift)
        return nn.Sequential(conv, nn.ReLU()).eval()


class Classifier(nn.Module):
    def __init__(self, arch="compact", variant="full", groups=1):
        super().__init__()
        small = arch == "compact"
        if groups not in (1, 2, 4) or (small and groups != 1):
            raise ValueError("Groups 2/4 are only supported on the ImageNet layouts")
        layers, previous = [], 3
        for stage, (channels, count) in enumerate(LAYOUT[arch]):
            for i in range(count):
                down = i == 0 and (stage > 0 or not small)
                g = groups if len(layers) > 0 and len(layers) % 2 == 0 else 1
                layers.append(Unit(previous, channels, 2 if down else 1, variant, small, g))
                previous = channels
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(previous, 10 if small else 1000)
        if small:
            for op in self.modules():
                if isinstance(op, (nn.Conv2d, nn.Linear)):
                    nn.init.xavier_uniform_(op.weight)
                    if op.bias is not None:
                        nn.init.zeros_(op.bias)

    def forward(self, x):
        return self.head(self.trunk(x).mean(dim=(2, 3)))

    def export(self):
        return nn.Sequential(*(u.export() for u in self.trunk), nn.AdaptiveAvgPool2d(1),
                             nn.Flatten(), copy.deepcopy(self.head)).eval()


@torch.no_grad()
def profile(model, x):
    """Count weight multiplies, one MAC per convolution/linear coefficient per output site."""
    costs = []

    def collect(module, inputs, out):
        costs.append(module.weight.numel() * out.shape[2:].numel())

    hooks = [op.register_forward_hook(collect) for op in model.modules()
             if isinstance(op, (nn.Conv2d, nn.Linear))]
    try:
        model(x[:1])
    finally:
        for hook in hooks:
            hook.remove()
    return dict(params=sum(p.numel() for p in model.parameters()), macs=sum(costs))

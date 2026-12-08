"""Minimal LoRA (Hu et al., 2021): W' = W + (alpha/r) B A, B initialised to 0. Linear and 1x1 Conv1d layers."""
import math, re
import torch, torch.nn as nn, torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    def delta(self):
        return (self.B @ self.A) * self.scale


class LoRAConv1x1(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_channels)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_channels, r))

    def forward(self, x):
        return self.base(x) + F.conv1d(F.conv1d(x, self.A[:, :, None]), self.B[:, :, None]) * self.scale

    def delta(self):
        return ((self.B @ self.A) * self.scale)[:, :, None]


def _ok(m):
    return isinstance(m, nn.Linear) or (isinstance(m, nn.Conv1d) and m.kernel_size == (1,) and m.groups == 1 and m.stride == (1,))


def inject(model, r=8, alpha=16):
    for p in model.parameters():
        p.requires_grad_(False)
    todo = [(mod, cn, ch) for _, mod in model.named_modules() for cn, ch in mod.named_children() if _ok(ch)]
    for mod, cn, ch in todo:
        setattr(mod, cn, (LoRALinear if isinstance(ch, nn.Linear) else LoRAConv1x1)(ch, r, alpha))
    return len(todo)


def adapter_state(model):
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep}


@torch.no_grad()
def merge(model):
    """fold adapters into the frozen weights -> plain model, zero inference overhead"""
    for _, mod in list(model.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, (LoRALinear, LoRAConv1x1)):
                ch.base.weight.add_(ch.delta()); setattr(mod, cn, ch.base)
    return model

"""
Minimal, dependency-free LoRA (Hu et al., 2021) for the layer types used by MossFormer2 / SyncANet.

W' = W + (alpha/r) * B @ A   with A in R^{r x in}, B in R^{out x r}, B initialised to zero so the
adapted model starts exactly at the pretrained model. Supported base layers: nn.Linear and
dense (groups=1) 1x1 nn.Conv1d. Depthwise / long-kernel convolutions stay frozen.
"""
import math, re
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32, dropout=0.0):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.drop(x), self.A), self.B) * self.scale

    @torch.no_grad()
    def delta(self):
        return (self.B @ self.A) * self.scale


class LoRAConv1x1(nn.Module):
    def __init__(self, base: nn.Conv1d, r=16, alpha=32, dropout=0.0):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_channels))
        self.B = nn.Parameter(torch.zeros(base.out_channels, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):                         # x: (B, C, T)
        h = F.conv1d(self.drop(x), self.A[:, :, None])
        return self.base(x) + F.conv1d(h, self.B[:, :, None]) * self.scale

    @torch.no_grad()
    def delta(self):
        return ((self.B @ self.A) * self.scale)[:, :, None]


def _eligible(m):
    if isinstance(m, nn.Linear):
        return True
    return isinstance(m, nn.Conv1d) and m.kernel_size == (1,) and m.groups == 1 and m.stride == (1,)


def inject_lora(model, r=16, alpha=32, dropout=0.0, exclude=None, freeze_rest=True):
    """Wrap every eligible layer (not matching `exclude` regex) with a LoRA adapter. Returns #wrapped."""
    if freeze_rest:
        for p in model.parameters():
            p.requires_grad_(False)
    pat = re.compile(exclude) if exclude else None
    todo = []
    for name, mod in model.named_modules():
        for cname, child in mod.named_children():
            full = f"{name}.{cname}" if name else cname
            if _eligible(child) and not (pat and pat.search(full)):
                todo.append((mod, cname, child))
    for mod, cname, child in todo:
        cls = LoRALinear if isinstance(child, nn.Linear) else LoRAConv1x1
        setattr(mod, cname, cls(child, r, alpha, dropout).to(child.weight.device))
    return len(todo)


def lora_parameters(model):
    return [p for n, p in model.named_parameters() if p.requires_grad]


def count_params(model):
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tot, tr


def trainable_state_dict(model):
    """Only the trainable tensors (LoRA A/B and any new modules): the small file you ship."""
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}


def load_trainable_state_dict(model, sd):
    missing = model.load_state_dict(sd, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys[:5]
    return missing


@torch.no_grad()
def merge_lora(model):
    """Fold adapters into the base weights and unwrap -> same architecture as the original (zero overhead)."""
    n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, (LoRALinear, LoRAConv1x1)):
                child.base.weight.add_(child.delta().to(child.base.weight.dtype))
                setattr(mod, cname, child.base); n += 1
    return n

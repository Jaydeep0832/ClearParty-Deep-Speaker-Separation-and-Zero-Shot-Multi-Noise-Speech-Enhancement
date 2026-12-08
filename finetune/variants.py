"""
ClearParty-v3 architecture variants built on top of the pretrained ClearerVoice backbones.

SS  : MossFormer2-SS-16K  + LoRA(Linear / 1x1-Conv)  [+ TCN refiner]  [+ LS-scaled mixture consistency]
SE  : MossFormerGAN-SE-16K (SyncANet) + LoRA          [+ T-F residual refiner]

Refiners are zero-initialised residual branches, so every variant starts exactly at the pretrained
model and can only move away from it through training.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from .common import build_ss, build_se, se_forward_spec, se_istft
from . import lora as L


# ------------------------------------------------------------------ SS refiner (ClearParty Conv-TasNet TCN, 2nd stage)
class _TCNBlock(nn.Module):
    def __init__(self, ch, hid, dil):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, hid, 1), nn.PReLU(), nn.GroupNorm(1, hid),
            nn.Conv1d(hid, hid, 3, padding=dil, dilation=dil, groups=hid), nn.PReLU(), nn.GroupNorm(1, hid),
            nn.Conv1d(hid, ch, 1))

    def forward(self, x):
        return x + self.net(x)


class WaveRefiner(nn.Module):
    """[mixture, s1_hat, s2_hat] (RMS-normalised) -> additive residuals for s1/s2. ~0.6 M params."""
    def __init__(self, ch=128, hid=256, repeats=2, blocks=8, k=16, stride=8):
        super().__init__()
        self.enc = nn.Conv1d(3, ch, k, stride=stride, padding=(k - stride) // 2)
        self.norm = nn.GroupNorm(1, ch)
        self.tcn = nn.Sequential(*[_TCNBlock(ch, hid, 2 ** b) for _ in range(repeats) for b in range(blocks)])
        self.dec = nn.ConvTranspose1d(ch, 2, k, stride=stride, padding=(k - stride) // 2)
        nn.init.zeros_(self.dec.weight); nn.init.zeros_(self.dec.bias)

    def forward(self, x, est):                      # x (B,T), est (B,2,T)
        sc = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-5)           # (B,1)
        z = torch.cat([x[:, None], est], 1) / sc[:, :, None]
        T = z.shape[-1]
        h = self.tcn(self.norm(self.enc(z)))
        r = self.dec(h)[..., :T]
        return r * sc[:, :, None]


class SSModel(nn.Module):
    def __init__(self, base, refiner=None, mixture_consistency=False):
        super().__init__()
        self.base, self.refiner, self.mc = base, refiner, mixture_consistency

    def forward(self, x):                           # (B,T) -> (B,2,T)
        est = torch.stack(self.base(x), 1)
        if self.refiner is not None:
            est = est + self.refiner(x, est)
        if self.mc:
            est = ls_mixture_consistency(x, est)
        return est


def ls_mixture_consistency(x, est, eps=1e-8):
    """Least-squares re-scale of the estimates so that sum_i a_i*est_i ~ x, then spread the leftover equally
    (Wisdom et al., 2018). Differentiable, parameter-free."""
    G = est @ est.transpose(1, 2) + eps * torch.eye(est.shape[1], device=est.device)      # (B,C,C)
    b = (est * x[:, None]).sum(-1, keepdim=True)                                           # (B,C,1)
    a = torch.linalg.solve(G.float(), b.float()).to(est.dtype)
    est = est * a
    return est + (x[:, None] - est.sum(1, keepdim=True)) / est.shape[1]


def build_ss_variant(lora_rank=16, lora_alpha=32, refiner=False, mc=False, pretrained=True, device="cuda", lora_dropout=0.0):
    base = build_ss(pretrained=pretrained, device=device)
    n = L.inject_lora(base, lora_rank, lora_alpha, lora_dropout) if lora_rank > 0 else 0
    ref = WaveRefiner().to(device) if refiner else None
    m = SSModel(base, ref, mc).to(device)
    m.n_lora_layers = n
    return m


# ------------------------------------------------------------------ SE refiner (T-F residual)
class _Res2d(nn.Module):
    def __init__(self, ch, dt):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=(dt, 1), dilation=(dt, 1)), nn.InstanceNorm2d(ch, affine=True), nn.PReLU(ch),
                                 nn.Conv2d(ch, ch, 3, padding=1), nn.InstanceNorm2d(ch, affine=True), nn.PReLU(ch))

    def forward(self, x):
        return x + self.net(x)


class TFRefiner(nn.Module):
    """noisy + first-pass compressed spectra (B,4,T,F) -> additive complex residual (B,2,T,F)."""
    def __init__(self, ch=32, depth=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv2d(4, ch, 3, padding=1), nn.PReLU(ch))
        self.body = nn.Sequential(*[_Res2d(ch, 2 ** i) for i in range(depth)])
        self.out = nn.Conv2d(ch, 2, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, noisy, first):
        return self.out(self.body(self.inp(torch.cat([noisy, first], 1))))


class SEModel(nn.Module):
    """waveform (B,T) -> enhanced waveform (B,T); `spec()` exposes compressed (real, imag) for the loss."""
    def __init__(self, base, refiner=None):
        super().__init__()
        self.base, self.refiner = base, refiner

    def spec(self, x):
        return se_forward_spec(self.base, x, self.refiner)

    def forward(self, x):
        r, i, nf = self.spec(x)
        return se_istft(r.float(), i.float(), x.shape[-1]) / nf


def build_se_variant(lora_rank=16, lora_alpha=32, refiner=False, pretrained=True, device="cuda", lora_dropout=0.0):
    base = build_se(pretrained=pretrained, device=device)
    n = L.inject_lora(base, lora_rank, lora_alpha, lora_dropout) if lora_rank > 0 else 0
    ref = TFRefiner().to(device) if refiner else None
    m = SEModel(base, ref).to(device)
    m.n_lora_layers = n
    return m


def save_adapter(model, path, cfg):
    torch.save({"cfg": cfg, "state": L.trainable_state_dict(model)}, path)


def load_adapter(path, kind, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    if kind == "ss":
        m = build_ss_variant(cfg["rank"], cfg["alpha"], cfg["refiner"], cfg["mc"], True, device)
    else:
        m = build_se_variant(cfg["rank"], cfg["alpha"], cfg["refiner"], True, device)
    L.load_trainable_state_dict(m, ck["state"])
    return m.eval(), cfg

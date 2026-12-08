"""
Shared helpers for the ClearParty v3 (LoRA fine-tuning) pipeline.

* Model code (MossFormer2_SS_16K, MossFormerGAN_SE_16K) comes from the public ClearerVoice-Studio
  repository (Apache-2.0); it is NOT vendored here. Point CLEARPARTY_WORK at the folder that holds
  models/ClearerVoice-Studio-main (see finetune/README.md for the download commands).
* Everything runs on 16 kHz audio.
"""
import os, sys, types, math
import numpy as np
import torch
import torch.nn as nn

WORK = os.environ.get("CLEARPARTY_WORK", "/media/linux/New Volume/bin/clearparty_work")
CV_PKG = os.path.join(WORK, "models", "ClearerVoice-Studio-main", "clearvoice", "clearvoice")
SR = 16000


def _stub_clearvoice():
    """Import ClearerVoice sub-modules without executing clearvoice/__init__.py (it pulls heavy deps)."""
    if "clearvoice" not in sys.modules:
        m = types.ModuleType("clearvoice")
        m.__path__ = [CV_PKG]
        sys.modules["clearvoice"] = m


def _load_ckpt_into(model, ckpt_path, key):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck[key] if key in ck else ck
    own = model.state_dict()
    n_ok = 0
    for k in own:
        for cand in (k, k.replace("module.", ""), "module." + k):
            if cand in sd and sd[cand].shape == own[k].shape:
                own[k] = sd[cand]; n_ok += 1; break
    model.load_state_dict(own)
    return n_ok, len(own)


def build_ss(pretrained=True, device="cuda"):
    """MossFormer2_SS_16K (24 MossFormer2 layers, 512-d, ~55 M params)."""
    _stub_clearvoice()
    from clearvoice.models.mossformer2_ss.mossformer2 import MossFormer2_SS_16K
    a = types.SimpleNamespace(encoder_embedding_dim=512, mossformer_sequence_dim=512,
                              num_mossformer_layer=24, encoder_kernel_size=16, num_spks=2)
    m = MossFormer2_SS_16K(a).model
    if pretrained:
        n, tot = _load_ckpt_into(m, os.path.join(WORK, "models/MossFormer2_SS_16K/last_best_checkpoint.pt"), "model")
        print(f"[SS] loaded {n}/{tot} tensors")
    return m.to(device)


SE_ARGS = types.SimpleNamespace(win_type="hamming", win_len=400, win_inc=100, fft_len=400, mode="inference")


def build_se(pretrained=True, device="cuda"):
    """MossFormerGAN_SE_16K generator (SyncANet, 6 sync-attention blocks, 64 channels)."""
    _stub_clearvoice()
    from clearvoice.models.mossformer_gan_se.generator import MossFormerGAN_SE_16K
    m = MossFormerGAN_SE_16K(SE_ARGS).model
    if pretrained:
        n, tot = _load_ckpt_into(m, os.path.join(WORK, "models/MossFormerGAN_SE_16K/last_best_checkpoint.pt"), "model")
        print(f"[SE] loaded {n}/{tot} tensors")
    return m.to(device)


# ------------------------------------------------------------------ SE front-end (matches ClearerVoice)
def _win(device):
    return torch.hamming_window(400, periodic=True, device=device)


def se_stft(x):
    """x: (B,T) -> compressed (B,2,F,T') as the network expects, plus the complex spec."""
    spec = torch.stft(x, 400, 100, 400, window=_win(x.device), center=True, onesided=True, return_complex=True)
    mag, ph = spec.abs(), spec.angle()
    mag_c = mag ** 0.3
    return torch.stack([mag_c * torch.cos(ph), mag_c * torch.sin(ph)], 1), spec


def se_istft(real_c, imag_c, length):
    """compressed real/imag (B,F,T') -> waveform (B,length)"""
    c = torch.complex(real_c, imag_c)
    mag, ph = c.abs(), c.angle()
    mag = mag ** (1.0 / 0.3)
    spec = torch.complex(mag * torch.cos(ph), mag * torch.sin(ph))
    return torch.istft(spec, 400, 100, 400, window=_win(real_c.device), center=True, onesided=True, length=length)


def se_norm(x):
    return torch.sqrt(x.shape[-1] / (torch.sum(x ** 2, dim=-1) + 1e-8))


def se_forward_spec(model, x, refiner=None):
    """(B,T) waveform -> compressed predicted (real, imag), each (B,F,T'), and the input normalisation factor.
    Network layout is (B,2,T',F) in / (B,1,T',F) out, exactly as in ClearerVoice's decoder."""
    nf = se_norm(x)[:, None]
    inp, _ = se_stft(x * nf)                       # (B,2,F,T')
    inp = inp.permute(0, 1, 3, 2)                  # (B,2,T',F)
    out_r, out_i = model(inp)
    out = torch.cat([out_r, out_i], 1)             # (B,2,T',F)
    if refiner is not None:
        out = out + refiner(inp, out)
    return out[:, 0].permute(0, 2, 1), out[:, 1].permute(0, 2, 1), nf


def se_enhance(model, x, refiner=None):
    """Differentiable enhancement of (B,T) 16 kHz audio -> (B,T)."""
    r, i, nf = se_forward_spec(model, x, refiner)
    return se_istft(r, i, x.shape[-1]) / nf


def se_targets(clean, nf):
    """compressed (real, imag) of the clean speech under the input's normalisation, each (B,F,T')."""
    c, _ = se_stft(clean * nf)
    return c[:, 0], c[:, 1]

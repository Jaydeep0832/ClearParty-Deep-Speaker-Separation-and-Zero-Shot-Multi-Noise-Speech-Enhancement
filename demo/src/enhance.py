"""Speech enhancement with MossFormerGAN_SE_16K on arbitrarily long audio (CPU, windowed overlap-add)."""
import numpy as np
import torch

WIN, HOP, NFFT = 400, 100, 400


def _stft(x):
    w = torch.hamming_window(WIN, periodic=True, device=x.device)
    return torch.stft(x, NFFT, HOP, WIN, window=w, center=True, onesided=True, return_complex=True)


def _istft(spec, length):
    w = torch.hamming_window(WIN, periodic=True, device=spec.device)
    return torch.istft(spec, NFFT, HOP, WIN, window=w, center=True, onesided=True, length=length)


def forward_spec(model, x, nf):
    """x (B,T) -> compressed predicted (real, imag) (B,F,T') ; nf = input normalisation factor (B,1)"""
    spec = _stft(x * nf)
    mag, ph = spec.abs() ** 0.3, spec.angle()
    inp = torch.stack([mag * torch.cos(ph), mag * torch.sin(ph)], 1).permute(0, 1, 3, 2)   # (B,2,T',F)
    r, i = model(inp)
    return r[:, 0].permute(0, 2, 1), i[:, 0].permute(0, 2, 1)


def uncompress(r, i, length):
    c = torch.complex(r, i); mag, ph = c.abs() ** (1 / 0.3), c.angle()
    return _istft(torch.complex(mag * torch.cos(ph), mag * torch.sin(ph)), length)


def compressed_target(clean, nf):
    spec = _stft(clean * nf); mag, ph = spec.abs() ** 0.3, spec.angle()
    return mag * torch.cos(ph), mag * torch.sin(ph)


def norm_factor(x):
    return torch.sqrt(x.shape[-1] / (torch.sum(x ** 2, dim=-1, keepdim=True) + 1e-8))


@torch.no_grad()
def enhance(model, x, sr=16000, win_s=8.0, overlap_s=1.0):
    """x: 1-D float32 numpy (16 kHz). One global normalisation (as in ClearerVoice), 8 s windows,
    1 s linear cross-fade -> bounded memory for 1-2 minute files."""
    dev = next(model.parameters()).device
    xt = torch.from_numpy(np.asarray(x, np.float32))[None].to(dev)
    nf = norm_factor(xt)
    W, O = int(win_s * sr), int(overlap_s * sr)
    T = xt.shape[-1]
    if T <= W:
        r, i = forward_spec(model, xt, nf)
        return (uncompress(r, i, T) / nf)[0].cpu().numpy()
    out = np.zeros(T, np.float32); wsum = np.zeros(T, np.float32)
    start = 0
    while start < T:
        end = min(start + W, T); seg = xt[:, start:end]
        if seg.shape[-1] < 2 * HOP:
            break
        r, i = forward_spec(model, seg, nf)
        y = (uncompress(r, i, seg.shape[-1]) / nf)[0].cpu().numpy()
        w = np.ones(len(y), np.float32)
        if start > 0: w[:O] = np.linspace(0, 1, O, dtype=np.float32)[: len(y)]
        if end < T: w[-O:] = np.linspace(1, 0, O, dtype=np.float32)
        out[start:end] += y * w; wsum[start:end] += w
        if end == T:
            break
        start = end - O
    return out / np.maximum(wsum, 1e-6)

"""The two pre-existing ClearParty (v1) Conv-TasNet baselines, wrapped for 16 kHz evaluation."""
import os, sys
import numpy as np, torch, torch.nn as nn
import scipy.signal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _rs(x, a, b):
    g = np.gcd(a, b)
    return scipy.signal.resample_poly(x, b // g, a // g).astype(np.float32)


# ---- v1 enhancement checkpoint: architecture reconstructed from the training notebook (see evaluation/EVALUATION_REPORT.md)
class _DWS(nn.Module):
    def __init__(s, c, k, d):
        super().__init__()
        s.net = nn.Sequential(nn.PReLU(), nn.GroupNorm(1, c),
                              nn.Conv1d(c, c, k, dilation=d, padding=(k - 1) * d // 2, groups=c, bias=False),
                              nn.PReLU(), nn.GroupNorm(1, c))
        s.skip_conv = nn.Conv1d(c, 256, 1, bias=False); s.res_conv = nn.Conv1d(c, c, 1, bias=False)

    def forward(s, x):
        y = s.net(x); return s.res_conv(y) + x, s.skip_conv(y)


class NotebookDenoiser(nn.Module):
    def __init__(s):
        super().__init__()
        s.encoder = nn.Sequential(nn.Conv1d(1, 256, 20, stride=10, bias=False), nn.ReLU())
        s.layer_norm = nn.GroupNorm(1, 256); s.bottleneck = nn.Conv1d(256, 256, 1, bias=False)
        s.blocks = nn.ModuleList([_DWS(256, 3, 2 ** x) for _ in range(3) for x in range(8)])
        s.output_conv = nn.Conv1d(256, 256, 1, bias=False); s.mask_act = nn.Sigmoid()
        s.decoder = nn.ConvTranspose1d(256, 1, 20, stride=10, bias=False)

    def forward(s, x):
        enc = s.encoder(x.unsqueeze(1)); y = s.bottleneck(s.layer_norm(enc))
        skip = sum(b(y)[1] for b in s.blocks)
        return s.decoder(enc * s.mask_act(s.output_conv(skip))).squeeze(1)[..., :x.shape[-1]]


class V1Denoiser:
    """16 kHz in/out; internally 8 kHz exactly like the original app (chunked overlap-add)."""
    def __init__(self, device="cuda"):
        self.m = NotebookDenoiser().to(device).eval()
        ck = torch.load(os.path.join(REPO, "speech_enhancement/checkpoints/denoiser_best.pth"), map_location=device, weights_only=False)
        self.m.load_state_dict(ck["model_state_dict"], strict=True); self.dev = device

    @torch.no_grad()
    def __call__(self, x16):
        x8 = _rs(x16, 16000, 8000)
        y = self.m(torch.from_numpy(x8)[None].to(self.dev))[0].cpu().numpy()
        return _rs(y, 8000, 16000)[: len(x16)]


class V1Separator:
    """Conv-TasNet (tasnet_v2_epoch50) at 8 kHz; 16 kHz in/out; whole utterance (<=10 s) per pass."""
    def __init__(self, device="cuda"):
        sys.path.insert(0, os.path.join(REPO, "speaker_separation", "src"))
        for k in [k for k in sys.modules if k in ("model", "config", "utils")]:
            del sys.modules[k]
        from model import ConvTasNet
        self.m = ConvTasNet().to(device).eval()
        ck = torch.load(os.path.join(REPO, "speaker_separation/checkpoints/tasnet_v2_epoch50.pth"), map_location=device, weights_only=False)
        self.m.load_state_dict(ck.get("model_state_dict", ck), strict=True); self.dev = device

    @torch.no_grad()
    def __call__(self, x16):
        x8 = _rs(x16, 16000, 8000)
        y = self.m(torch.from_numpy(x8)[None].to(self.dev))[0].cpu().numpy()
        return [_rs(y[0], 8000, 16000)[: len(x16)], _rs(y[1], 8000, 16000)[: len(x16)]]

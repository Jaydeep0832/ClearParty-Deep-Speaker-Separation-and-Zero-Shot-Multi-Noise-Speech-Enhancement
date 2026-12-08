"""
Model zoo for the demo (all CPU):
  * MossFormerGAN_SE_16K  - speech enhancement (ClearerVoice-Studio, Apache-2.0), 3.1 M parameters
  * MossFormer2_SS_16K    - 2-speaker separation (ClearerVoice-Studio, Apache-2.0), 55.7 M parameters
  * Conv-TasNet + Wiener  - the original ClearParty v1 separator (8 kHz), kept as a baseline
Fine-tuned variants = pretrained weights + LoRA adapters (models/finetuned/*.pt), merged at load time.
"""
import os, types
import numpy as np
import torch, torch.nn as nn
from common import MODELS
import lora

SE_PRE = os.path.join(MODELS, "pretrained", "MossFormerGAN_SE_16K.pt")
SS_PRE = os.path.join(MODELS, "pretrained", "MossFormer2_SS_16K.pt")
SE_FT = os.path.join(MODELS, "finetuned", "se_lora_adapter.pt")
SS_FT = os.path.join(MODELS, "finetuned", "ss_lora_adapter.pt")
V1_SS = os.path.join(MODELS, "baseline", "convtasnet_v2_epoch50.pth")


def _load_adapter(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    lora.inject(model, ck["rank"], ck["alpha"])
    missing = model.load_state_dict(ck["adapter"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys[:3]
    lora.merge(model)
    return ck


def build_se(variant="finetuned", for_training=False, device="cpu"):
    from clearvoice_models.mossformer_gan_se.generator import MossFormerGAN_SE_16K
    m = MossFormerGAN_SE_16K(types.SimpleNamespace(fft_len=400, mode="inference")).model
    m.load_state_dict(torch.load(SE_PRE, map_location="cpu", weights_only=True))
    info = {"name": "MossFormerGAN_SE_16K", "variant": "pretrained (zero-shot)"}
    if variant == "finetuned" and not for_training:
        if os.path.exists(SE_FT):
            ck = _load_adapter(m, SE_FT); info["variant"] = f"fine-tuned (LoRA r={ck['rank']}, in-sample)"
        else:
            print("     [warn] fine-tuned SE adapter not found - using pretrained weights")
    return m.to(device).eval(), info


def build_ss(variant="finetuned", for_training=False, device="cpu"):
    from clearvoice_models.mossformer2_ss.mossformer2 import MossFormer2_SS_16K
    a = types.SimpleNamespace(encoder_embedding_dim=512, mossformer_sequence_dim=512, num_mossformer_layer=24,
                              encoder_kernel_size=16, num_spks=2)
    m = MossFormer2_SS_16K(a).model
    m.load_state_dict(torch.load(SS_PRE, map_location="cpu", weights_only=True))
    info = {"name": "MossFormer2_SS_16K", "variant": "pretrained (zero-shot)"}
    if variant == "finetuned" and not for_training:
        if os.path.exists(SS_FT):
            ck = _load_adapter(m, SS_FT); info["variant"] = f"fine-tuned (LoRA r={ck['rank']}, in-sample)"
        else:
            print("     [warn] fine-tuned SS adapter not found - using pretrained weights")
    return m.to(device).eval(), info


# ---------------------------------------------------------------- ClearParty v1 baseline (Conv-TasNet, 8 kHz)
class _DWS(nn.Module):
    def __init__(self, c, k, d):
        super().__init__()
        self.prelu1 = nn.PReLU(); self.norm1 = nn.GroupNorm(1, c)
        self.dconv = nn.Conv1d(c, c, k, dilation=d, padding=(k - 1) * d // 2, groups=c, bias=False)
        self.prelu2 = nn.PReLU(); self.norm2 = nn.GroupNorm(1, c)
        self.skip_conv = nn.Conv1d(c, 256, 1, bias=False); self.res_conv = nn.Conv1d(c, c, 1, bias=False)

    def forward(self, x):
        y = self.prelu2(self.norm2(self.dconv(self.prelu1(self.norm1(x)))))
        return self.res_conv(y) + x, self.skip_conv(y)


class _TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm = nn.GroupNorm(1, 256); self.bottleneck = nn.Conv1d(256, 256, 1, bias=False)
        self.blocks = nn.ModuleList([_DWS(256, 3, 2 ** x) for _ in range(3) for x in range(8)])
        self.output_conv = nn.Conv1d(256, 512, 1, bias=False)

    def forward(self, x):
        y = self.bottleneck(self.layer_norm(x)); s = 0
        for b in self.blocks:
            y, k = b(y); s = s + k
        B, _, K = x.shape
        return torch.relu(self.output_conv(s)).view(B, 2, 256, K)


class ConvTasNetV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module(); self.encoder.conv = nn.Conv1d(1, 256, 20, stride=10, bias=False)
        self.separator = _TCN()
        self.decoder = nn.Module(); self.decoder.deconv = nn.ConvTranspose1d(256, 1, 20, stride=10, bias=False)

    def forward(self, x):
        e = torch.relu(self.encoder.conv(x.unsqueeze(1))); m = self.separator(e)
        return torch.stack([self.decoder.deconv(e * m[:, c]).squeeze(1) for c in range(2)], 1)[..., :x.shape[-1]]


def build_v1_separator(device="cpu"):
    m = ConvTasNetV1()
    ck = torch.load(V1_SS, map_location="cpu", weights_only=False)
    m.load_state_dict(ck.get("model_state_dict", ck), strict=True)
    return m.to(device).eval(), {"name": "Conv-TasNet + Wiener (ClearParty v1)", "variant": "original project checkpoint"}

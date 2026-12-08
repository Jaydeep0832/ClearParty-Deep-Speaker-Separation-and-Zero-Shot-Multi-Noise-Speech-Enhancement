# ClearParty v3 – LoRA fine-tuning of SOTA backbones (results)

Background and architecture analysis: `docs/LITERATURE_REVIEW.md`. Code: this folder.
Model source (ClearerVoice-Studio, Apache-2.0) and data are downloaded to `$CLEARPARTY_WORK` (not vendored).

## Setup
| | Separation | Enhancement |
|---|---|---|
| Backbone | MossFormer2_SS_16K (55.7 M) | MossFormerGAN_SE_16K (3.1 M) |
| Adaptation | LoRA r16/α32 on all Linear + 1×1 Conv (221 layers, 3.3 M trainable) | LoRA r16/α32 (156 layers, 0.48 M trainable) + metric discriminator (PESQ labels) |
| Training data | LibriSpeech train-clean-100, on-the-fly Libri2Mix-style mixing | LibriSpeech + VoiceBank-DEMAND train, 1–4 stacked DEMAND/ESC-50 noises at 0–10 dB, 20 % 8 kHz band-limit |
| Steps | 400 × (2×4) × 3 s (best of 600) | 2000 × 2 × 3 s (best of 2500; plateau after 2000) |
| Loss | uPIT SI-SDR | 0.1 RI + 0.9 mag + 0.2 time + 0.05 GAN |
| Hardware | TITAN Xp 12 GB, fp32, activation checkpointing | same |

## Results (unseen speakers; held-out noise types)
**Separation** – 300 two-speaker mixtures from LibriSpeech test-clean (`ss_test`)

| System | SI-SDRi (dB) | PESQ-WB | PESQ-NB | STOI | sources > 10 dB |
|---|---|---|---|---|---|
| v1 Conv-TasNet (repo) | 9.44 | 1.71 | 2.39 | 0.885 | 52.7 % |
| MossFormer2 pretrained | 19.90 | 3.08 | 3.72 | 0.971 | 98.7 % |
| **MossFormer2 + LoRA (ours)** | **20.39** | **3.24** | **3.79** | **0.972** | **99.3 %** |

**Enhancement** (PESQ-WB / PESQ-NB / STOI / SI-SDR dB)

| Test set | Noisy | v1 | Pretrained | **LoRA + metric-GAN (ours)** |
|---|---|---|---|---|
| VoiceBank-DEMAND (824) | 1.97 / 2.95 / 0.921 / 8.4 | 1.32 | 3.35 / 3.96 / 0.957 / 19.8 | **3.40 / 4.03 / 0.958 / 19.8** |
| Multi-noise 300 (3–4 held-out noises, 0–10 dB) | 1.24 / 1.82 / 0.825 / 5.4 | 1.21 | 2.77 / 3.42 / 0.950 / 16.0 | **2.87 / 3.49 / 0.951 / 16.3** |
| Original 25 stress tests (8 kHz) | 1.32 / 1.61 / 0.779 / 5.2 | 1.53 | 2.40 / 2.80 / 0.921 / 14.2 | **2.57 / 2.93 / 0.925 / 14.4** |

Not done / negative: the TCN refiner (A2), LS mixture-consistency (A3) and T-F refiner (A4) variants were implemented
(`variants.py`) but not trained, so their effect is untested. PESQ-WB 3.5 on average is not reached on the compound-noise sets.

Reproduce: `python -m finetune.eval_ss --system adapter:<ckpt>` / `python -m finetune.eval_se --system adapter:<ckpt> --set vbdmd|multinoise|repo25`.

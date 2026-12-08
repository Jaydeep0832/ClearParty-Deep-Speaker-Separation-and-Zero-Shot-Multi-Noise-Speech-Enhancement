# ClearParty – Complete Project Context (v1 → v3)

Single reference document for the whole research project: problem, literature, original system and its audit,
proposed models, our development work, datasets, metrics, training, checkpoints, results, comparisons and limitations.
(The CPU presentation demo is documented separately in `demo/README.md` and is not covered here.)

All numbers in this document were **measured in this repository** unless they are explicitly marked as quoted from a
paper. Literature numbers are quoted from the papers' abstracts and refer to **their** datasets, so they are context,
not a head-to-head comparison.

---

## Contents
1. Problem statement
2. Literature review (condensed)
3. The original system (ClearParty v1) and its audit
4. Proposed system (ClearParty v3)
5. Unique development work
6. Datasets and data protocol
7. Evaluation metrics and protocol
8. Training details and learning curves
9. Checkpoints
10. Results
11. Comparison and interpretation
12. Limitations and honest notes
13. Future work
14. Reproduction and file map
15. References

---

## 1. Problem statement

A single microphone records `x(t) = Σ_i s_i(t) + Σ_j n_j(t)`. ClearParty addresses two monaural tasks:

| Task | Goal | Difficulty |
|---|---|---|
| **Speaker separation** (cocktail-party problem) | recover each of C = 2 overlapping talkers | permutation ambiguity (no fixed output order); talkers share the same frequency bands |
| **Multi-noise speech enhancement** | recover one clean voice from a *compound* of 3–4 simultaneous non-stationary noises at 0–10 dB SNR | noise overlaps speech spectrally; babble noise is itself speech-like |

Only one sensor is available, so spatial filtering (beamforming) is impossible; models must exploit the
spectro-temporal structure of speech.

---

## 2. Literature review (condensed; full version in `docs/LITERATURE_REVIEW.md`)

### 2.1 Speaker separation
| Stage | Key idea | Work |
|---|---|---|
| Permutation problem | train with the best output-to-speaker assignment per utterance (uPIT) | Kolbæk et al., 2017 [R11] |
| Time-domain end-to-end | learned 1-D conv encoder/decoder + mask in the learned basis, trained on SI-SDR; avoids phase reconstruction | **Conv-TasNet** [R1] (basis of ClearParty v1) |
| Long sequences | chunk the sequence; alternate intra-chunk and inter-chunk modelling (dual-path) | DPRNN [R2] |
| Transformers | dual-path Transformers; 22.3 dB SI-SNRi on WSJ0-2mix *(quoted)* | SepFormer [R3] |
| Gated single-head attention | joint local full attention + global linearised attention + convolution | **MossFormer** [R4] |
| + RNN-free recurrence | adds a dilated FSMN memory block with gated conv units and dense connections | **MossFormer2** [R5] (used in v3) |
| T-F complex mapping | full-band + sub-band + cross-frame attention; 23.5 dB SI-SDRi on WSJ0-2mix *(quoted)* | TF-GridNet [R6] |

### 2.2 Speech enhancement
* Magnitude masking discards phase → quality ceiling; **complex spectral mapping / complex masks** repair phase.
* **Power-law compression** |X|^0.3 balances loud and quiet T-F bins.
* Convolutional recurrent encoder–decoders: CRN → **FRCRN** (frequency recurrence with FSMN) [R8].
* Conformer/Transformer T-F models with a **metric discriminator** that predicts PESQ, so the generator optimises a
  perceptual score: **CMGAN**, 3.41 PESQ on VoiceBank+DEMAND *(quoted)* [R7]; MP-SENet (parallel magnitude/phase) [R9].
* **ClearerVoice-Studio** [R10] packages MossFormer-family models, including **MossFormerGAN_SE_16K** (used in v3).

### 2.3 Parameter-efficient fine-tuning
**LoRA** [R13]: freeze `W`, learn `W' = W + (α/r)·B·A` with `A ∈ R^{r×in}`, `B ∈ R^{out×r}`, `B = 0` at start
(so training starts exactly at the pretrained model); after training `BA` is merged into `W` → zero inference cost.
Fewer trainable parameters and optimizer states make large models trainable on a 12 GB GPU.

---

## 3. The original system (ClearParty v1) and its audit

### 3.1 v1 design
* **Separation:** Conv-TasNet (N=256, L=20, stride 10, 3×8 dilated depthwise-separable TCN blocks, 3.4 M params, 8 kHz),
  uPIT SI-SDR loss, + a spectral Wiener post-filter.
* **Enhancement:** Conv-TasNet denoiser trained on NOIZEUS (8 kHz); README headline numbers came from a pretrained
  MossFormerGAN used zero-shot on 25 stress tests.
* Extras: task auto-classifier, long-audio overlap-add engine, Whisper transcription, Streamlit/FastAPI UIs.

### 3.2 Audit findings (`evaluation/EVALUATION_REPORT.md`)
| # | Finding | Evidence |
|---|---|---|
| 1 | **Enhancement path in the app used random weights**: `denoiser_best.pth` keys did not match `speech_enhancement/src/model.py`; loading with `strict=False` silently loaded nothing | 222 missing + 222 unexpected keys; app output SI-SDR −7.4 dB (worse than input) |
| 2 | Task auto-router misclassified most inputs | 17.9 % accuracy (5/28); 22/25 noisy files routed to separation |
| 3 | README separation headline (+13.13 dB) came from **one 4-s sample**; the two "different" bundled mixtures were the same audio | measured +13.09–13.13 dB on that sample; checkpoint's own val SI-SDR 11.79 dB |
| 4 | On a fresh 300-mixture test, v1 separation gives **9.4 dB** SI-SDRi | §10.1 |
| 5 | Wiener post-filter *reduced* SI-SDR vs the raw network (13.17 vs 15.00 dB on the sample) | `evaluation/results/separation_bundled_samples.csv` |
| 6 | Long 2.8-min conversation: whole-file SI-SDRi ≈ +0.2 dB (speaker swaps between chunks); +7.5 dB on overlap windows; separated-audio WER 47 % vs 106 % unseparated | `evaluation/results/` |
| 7 | Fine-tuned `checkpoints_gpu_v2` was worse than epoch 50 | WER 84 % vs 47 % |
| 8 | Whisper path failed offline (`small.en` not cached) | `asr_error` in API test |

---

## 4. Proposed system (ClearParty v3)

### 4.1 Track 1 – Separation: **MossFormer2-SS-16K + LoRA**
```
mixture (B,T) @16 kHz
 └ Encoder Conv1d(1→512, k=16, stride 8) + ReLU
 └ MaskNet: LayerNorm → 1×1 Conv → + sinusoidal global position encoding
     24 × MossFormer2 layer =
        FLASH_ShareA_FFConvM : gated single-head attention (ScaleNorm, q/k dim 128, rotary positions,
                               local attention in groups of 256 frames + linear global attention,
                               conv-augmented projections with depthwise k=17)
        Gated_FSMN_Block_Dilated : "RNN-free recurrence" (dilated FSMN + gated conv units + dense links)
     PReLU → 1×1 Conv (512→1024) → split per speaker → tanh⊙sigmoid gate → 1×1 Conv → ReLU mask
 └ ŝ_i = ConvTranspose1d(encoder_out ⊙ mask_i),  i = 1,2
```
55.74 M parameters; 168 Linear layers hold 45.7 M of them — exactly the layer type LoRA adapts.
**LoRA r = 16, α = 32 on all 221 Linear and dense 1×1-Conv layers → 3.28 M trainable (5.6 %).**

### 4.2 Track 2 – Enhancement: **MossFormerGAN-SE-16K + LoRA + metric discriminator**
```
noisy (B,T) → RMS normalise → STFT (400/100, Hamming) → |X|^0.3 compression → (B,2,T',201)
 └ DenseEncoder (mag, real, imag → 64 ch, dilated dense net with FSMN)
 └ 6 × SyncANetBlock (TF-GridNet-style): frequency path + time path, each with gated u/v projections,
       FSMN memory, MossFormer attention (group = 201 bins / 256 frames), squeeze-excitation, residual
 └ MaskDecoder → magnitude mask × noisy magnitude (noisy phase)
 └ ComplexDecoder → complex residual (repairs phase)
 └ un-compress → iSTFT → de-normalise
Discriminator (training only): CNN + 2 Conformer blocks + attention pooling → predicted PESQ ∈ [0,1]
```
3.13 M parameters. **LoRA r = 16, α = 32 on 156 layers → 0.48 M trainable (13.3 %)**; the pretrained
discriminator is fine-tuned jointly with PESQ labels computed on every batch (MetricGAN-style).

### 4.3 Proposed architectural extensions (implemented in `finetune/variants.py`, **not yet trained**)
| ID | Change | Rationale |
|---|---|---|
| A2 | **Wave refiner**: 2nd-stage TCN (the ClearParty v1 Conv-TasNet design, ~0.6 M params) on [mixture, ŝ₁, ŝ₂], zero-initialised residual | removes residual cross-talk; reuses v1 ideas |
| A3 | **LS-scaled mixture consistency**: least-squares rescaling so Σŝ_i ≈ x, leftover split equally (cf. [R14]) | parameter-free constraint |
| A4 | **T-F refiner**: small residual 2-D conv net on [noisy, first-pass] compressed spectra, zero-initialised | iterative magnitude + phase refinement |

All refiners start as identity (zero-initialised output layer), so a variant can only improve on the pretrained model through training.

---

## 5. Unique development work (what this project built)

1. **Dependency-free LoRA library** (`finetune/lora.py`) for `nn.Linear` and dense 1×1 `nn.Conv1d`, with adapter-only
   save/load (13 MB / 2 MB files instead of 223 MB / 39 MB backbones) and `merge_lora` to fold adapters back into weights.
2. **Memory engineering for a 12 GB Pascal GPU**: fp16 produced NaNs and Pascal has no fast fp16, so training is fp32
   with **activation checkpointing** of the 48 FLASH/FSMN blocks (separation) and the 6 SyncANet blocks (enhancement);
   enhancement memory dropped from > 6 GB (OOM at batch 1 × 2 s) to 2.3 GB.
3. **Differentiable front-end re-implementation** of ClearerVoice's enhancement STFT / compression / normalisation
   (`finetune/common.py`) so the generator can be trained end-to-end, and an import shim that loads ClearerVoice model
   code without its heavy package initialisation.
4. **Data pipeline** (`finetune/data.py`): on-the-fly Libri2Mix-style mixing; compound-noise generator stacking 1–4
   noises with ±3 dB jitter at a target SNR; 8 kHz telephony band-limit augmentation; mixing of paired VoiceBank-DEMAND
   examples; deterministic fixed test sets written to disk.
5. **Leakage-free protocol**: DEMAND environments used by the VoiceBank-DEMAND test set are held out of training noise;
   ESC-50 fold 5 is held out; separation test speakers come from test-clean only.
6. **Evaluation harness** (`finetune/eval_ss.py`, `eval_se.py`, `evaluation/`): PIT-aligned SI-SDR(i), wide- and
   narrow-band PESQ, STOI, per-noise-count breakdowns, windowed long-file inference, and the v1 audit.
7. **Recovered the real v1 denoiser** by rebuilding its architecture from the training notebook (`finetune/baselines.py`),
   so v1 could be compared fairly.
8. **Resumable training** (`--init_adapter`, `--start_step`) for the 55.7 M-parameter separator.

---

## 6. Datasets and data protocol

| Dataset | Licence | Use |
|---|---|---|
| LibriSpeech train-clean-100 (251 speakers, 28 539 utt.) | CC BY 4.0 | training speech (both tracks) |
| LibriSpeech dev-clean | CC BY 4.0 | validation sets (`ss_val` 48 mixtures, `se_val` 60 items) |
| LibriSpeech test-clean (40 unseen speakers) | CC BY 4.0 | separation test set; multi-noise test speech |
| VoiceBank-DEMAND (11 572 train pairs, 824 test) | CC BY 4.0 | paired enhancement training (25 % of batches); standard enhancement benchmark |
| DEMAND (17 environments, 16 kHz) | CC BY 4.0 | noise; **TBUS, PCAFETER, DLIVING, OOFFICE, SPSQUARE held out** (test only) |
| ESC-50 (2 000 clips, 50 classes) | CC BY-NC 3.0 | non-stationary noise; **fold 5 held out** (test only) |

**Test sets**
| Name | Content | Size |
|---|---|---|
| `ss_test` | 2 different test-clean speakers, 'min' length ≤ 10 s, relative level 0–5 dB | 300 mixtures (600 sources, 25.4 min) |
| `se_multinoise_test` | test-clean speech + **3 or 4 simultaneous held-out noises**, SNR ∈ {0, 2.5, 5, 7.5, 10} dB, ≤ 8 s | 300 items (150 × 3 noises, 150 × 4 noises) |
| VoiceBank-DEMAND test | standard benchmark, unseen speakers, SNR 2.5–17.5 dB | 824 utterances |
| `repo25` | the project's original 25 stress tests (8 kHz, 3–4 noises), up-sampled to 16 kHz | 25 items |

Training speech never overlaps test speech; training noise never overlaps test noise categories.

---

## 7. Evaluation metrics and protocol
| Metric | Definition | Range / direction |
|---|---|---|
| **SI-SDR** | scale-invariant SDR, zero-mean: `10 log10(‖αs‖² / ‖αs − ŝ‖²)`, α = ⟨ŝ,s⟩/‖s‖² [R12] | dB, higher better |
| **SI-SDRi** | SI-SDR(output) − SI-SDR(mixture) | dB, higher better |
| **PESQ-WB** | ITU-T P.862.2 wide-band, 16 kHz (`pesq` package, official C code) | 1.04–4.64 |
| **PESQ-NB** | ITU-T P.862 narrow-band on an 8 kHz copy (telephone scale) | 1.0–4.5, always higher than WB for the same audio |
| **STOI** | short-time objective intelligibility [R21] | 0–1 |
| **WER** | Whisper word error rate vs reference transcripts (v1 audit) | lower better |

Separation outputs are matched to references by the permutation with the highest SI-SDR. All systems are evaluated on
the same fixed files with the same code. Enhancement inputs longer than 6 s are processed in 6 s windows (25 % overlap
discarded) for every system alike.

---

## 8. Training details and learning curves

| | Separation (SS) | Enhancement (SE) |
|---|---|---|
| Backbone | MossFormer2_SS_16K | MossFormerGAN_SE_16K |
| Trainable | LoRA r16/α32, 221 layers, 3.28 M | LoRA r16/α32, 156 layers, 0.48 M (+ discriminator) |
| Loss | negative uPIT SI-SDR | 0.1·L_RI + 0.9·L_mag (compressed spectra) + 0.2·L1 time + 0.05·L_GAN; discriminator: MSE to normalised PESQ |
| Optimiser | AdamW, lr 2e-4, wd 0.01, warm-up 100 + cosine, clip 5 | AdamW, lr 2e-4 (D: 1e-4), warm-up 200 + cosine, clip 5 |
| Batch | 2 × 3 s, grad-accumulation 4 (effective 8) | 2 × 3 s |
| Steps run | 600 (100 + resumed 500) | 2500 of 3000 (stopped: plateau) |
| Precision / memory | fp32 + activation checkpointing, 2.6 GB | fp32 + activation checkpointing |
| Speed (TITAN Xp) | ≈ 19 s / optimizer step | ≈ 4.9 s / step (incl. PESQ labels) |

**Validation curves**

Separation (`ss_val`, 32 dev-clean mixtures, SI-SDRi dB):
`step 0: 21.18 → 100: 21.50 → 200: 21.56 → 300: 21.60 → 400: 21.60 (best) → 500: 21.59 → 600: 21.58`

Enhancement (`se_val`, 40 dev-clean items with training-bank noise, PESQ-WB):
`step 0: 3.014 → 250: 3.052 → 500: 3.066 → 750: 3.076 → 1000: 3.079 → 1250: 3.089 → 1500: 3.097 → 1750: 3.099 → 2000: 3.103 (best) → 2250: 3.100 → 2500: 3.098`

Both curves plateau; the best-validation checkpoint is used for testing (never the test set).

---

## 9. Checkpoints

| File | Content | Config | Selected by |
|---|---|---|---|
| `finetune/checkpoints/ss_lora16_best.pt` (13.3 MB) | SS LoRA adapter (442 tensors, 3.28 M values) | rank 16, α 32, step 400 | best val SI-SDR 21.61 dB |
| `finetune/checkpoints/se_lora16_gan_best.pt` (2.0 MB) | SE LoRA adapter (312 tensors, 0.48 M values) | rank 16, α 32, step 2000 | best val PESQ-WB 3.103 |
| backbone `alibabasglab/MossFormer2_SS_16K` | HuggingFace, Apache-2.0 | 55.7 M params | – |
| backbone `alibabasglab/MossFormerGAN_SE_16K` (+ `.disc.pt`) | HuggingFace, Apache-2.0 | 3.1 M params | – |
| `speaker_separation/checkpoints/tasnet_v2_epoch50.pth` | v1 separator | Conv-TasNet 3.4 M | v1 |
| `speech_enhancement/checkpoints/denoiser_best.pth` | v1 denoiser (load with `finetune/baselines.NotebookDenoiser`) | epoch 16 | v1 |

Load an adapter: `from finetune.variants import load_adapter; model, cfg = load_adapter(path, "ss" | "se")`.

---

## 10. Results

### 10.1 Separation – `ss_test` (300 mixtures, 600 sources; mean ± std)
| System | SI-SDR (dB) | **SI-SDRi (dB)** | PESQ-WB | PESQ-NB | STOI | sources > 10 dB SI-SDRi |
|---|---|---|---|---|---|---|
| Mixture (input) | – | 0 | 1.15 | 1.60 | 0.718 | – |
| v1 Conv-TasNet (8 kHz) | 9.45 ± 4.03 | 9.44 ± 4.29 | 1.71 ± 0.31 | 2.39 ± 0.44 | 0.885 ± 0.072 | 52.7 % |
| MossFormer2-SS pretrained | 19.91 ± 3.32 | 19.90 ± 3.49 | 3.08 ± 0.43 | 3.72 ± 0.31 | 0.971 ± 0.025 | 98.7 % |
| **MossFormer2-SS + LoRA (ours)** | **20.40 ± 3.08** | **20.39 ± 3.11** | **3.24 ± 0.42** | **3.79 ± 0.31** | **0.972 ± 0.025** | **99.3 %** |

Gain of fine-tuning over pretrained: **+0.49 dB SI-SDRi, +0.165 PESQ-WB, +0.07 PESQ-NB**, lower variance.
Gain over v1: **+10.95 dB SI-SDRi, +1.54 PESQ-WB, +0.087 STOI.**

### 10.2 Enhancement – VoiceBank-DEMAND test (824 utterances)
| System | PESQ-WB | PESQ-NB | STOI | SI-SDR (dB) | files PESQ-WB ≥ 3.5 |
|---|---|---|---|---|---|
| Noisy input | 1.97 | 2.95 | 0.921 | 8.45 | – |
| v1 denoiser (real weights) | 1.32 | 1.70 | 0.789 | 5.72 | 0 % |
| MossFormerGAN pretrained | 3.353 | 3.961 | 0.957 | 19.77 | 48.5 % |
| **MossFormerGAN + LoRA + metric-GAN (ours)** | **3.399 ± 0.57** | **4.026** | **0.958** | **19.84** | **51.0 %** |

### 10.3 Enhancement – multi-noise test (300 items, 3–4 simultaneous held-out noises, 0–10 dB)
| System | PESQ-WB | PESQ-NB | STOI | SI-SDR (dB) | SI-SDR gain | PESQ-WB 3 noises / 4 noises |
|---|---|---|---|---|---|---|
| Noisy input | 1.24 | 1.82 | 0.825 | 5.35 | – | 1.24 / 1.23 |
| v1 denoiser | 1.21 | 1.57 | 0.750 | 3.28 | −2.07 | 1.22 / 1.21 |
| MossFormerGAN pretrained | 2.768 | 3.424 | 0.950 | 15.97 | +10.62 | 2.80 / 2.74 |
| **Ours** | **2.874 ± 0.51** | **3.493** | **0.951** | **16.25** | **+10.90** | **2.90 / 2.85** |

### 10.4 Enhancement – original 25 project stress tests (8 kHz source)
| System | PESQ-WB | PESQ-NB | STOI | SI-SDR (dB) | PESQ-WB 3 / 4 noises |
|---|---|---|---|---|---|
| Noisy input | 1.32 | 1.61 | 0.779 | 5.21 | 1.30 / 1.33 |
| v1 denoiser | 1.53 | 1.89 | 0.818 | 10.44 | 1.48 / 1.58 |
| MossFormerGAN pretrained | 2.395 | 2.800 | 0.921 | 14.15 | 2.30 / 2.48 |
| **Ours** | **2.573** | **2.929** | **0.925** | **14.42** | **2.51 / 2.63** |

### 10.5 Summary of improvements of v3 over the original project
| | v1 | **v3** | change |
|---|---|---|---|
| Separation SI-SDRi | 9.4 dB | **20.4 dB** | **+11.0 dB** |
| Separation PESQ-WB | 1.71 | **3.24** | +1.53 |
| Enhancement PESQ-WB (VoiceBank-DEMAND) | 1.32 | **3.40** | +2.08 |
| Enhancement PESQ-WB (3–4 noises) | 1.21 | **2.87** | +1.66 |
| Enhancement STOI (3–4 noises) | 0.750 | **0.951** | +0.20 |

---

## 11. Comparison and interpretation

**How our models perform**
* **Separation** is the strongest track: 20.4 dB SI-SDRi on unseen speakers, 99.3 % of sources above 10 dB,
  PESQ-NB 3.79 (inside the 3.5–4.0 band), PESQ-WB 3.24, STOI 0.972. LoRA adaptation to LibriSpeech-style mixtures
  added +0.49 dB and +0.17 PESQ-WB to an already strong pretrained model while training only 5.6 % of the parameters.
* **Enhancement** reaches PESQ-WB 3.40 / PESQ-NB 4.03 / STOI 0.958 on VoiceBank-DEMAND, 51 % of files ≥ 3.5 PESQ-WB.
  Fine-tuning gains are largest where the training condition applies — compound noise (+0.11 PESQ-WB on the multi-noise
  set, +0.18 on the 25 stress tests) — and small on VoiceBank-DEMAND (+0.05), which the backbone was already trained on.
* Difficulty ordering is consistent: VoiceBank-DEMAND (one noise, 2.5–17.5 dB) > multi-noise (3–4 noises, 0–10 dB) >
  25 stress tests (8 kHz band-limited source, which caps wide-band PESQ).

**Context from the literature (quoted, different datasets — not a head-to-head comparison)**
* VoiceBank-DEMAND PESQ: CMGAN 3.41 [R7]. Our 3.40 is in the same range.
* Two-speaker separation SI-SDRi on WSJ0-2mix: SepFormer 22.3 dB [R3], TF-GridNet 23.5 dB [R6]. Our 20.4 dB is on
  our own LibriSpeech test-clean mixtures (other speakers, recording conditions and level distribution), so the numbers
  are not directly comparable.

**Against the project target (PESQ 3.5–4)**
| Scale | Separation | Enh. VoiceBank-DEMAND | Enh. multi-noise | Enh. 25 tests |
|---|---|---|---|---|
| PESQ-NB (8 kHz) | **3.79 ✔** | **4.03 ✔** | 3.49 (≈) | 2.93 ✘ |
| PESQ-WB (16 kHz, stricter) | 3.24 ✘ | 3.40 (≈) | 2.87 ✘ | 2.57 ✘ |

---

## 12. Limitations and honest notes
* Fine-tuning gains over the pretrained backbones are modest (+0.05 to +0.18 PESQ-WB, +0.49 dB SI-SDRi); the large
  improvement over v1 comes mainly from adopting the SOTA backbones, which this project integrated, debugged and adapted.
* Proposed extensions A2–A4 are implemented but **untrained**; their effect is unknown.
* Wide-band PESQ 3.5 is not reached on average for compound noise at 0–10 dB SNR.
* Training budget was small (≈ 3 h per track on one 12 GB Pascal GPU, fp32); both curves had plateaued, so more steps
  with the same recipe are unlikely to help much — larger ranks, the refiners, or more diverse noise would.
* Separation was trained and tested on clean (noise-free) mixtures; noisy or reverberant mixtures (WHAM!/WHAMR!) are untested.
* The separation test set is our own Libri2Mix-style generation, not the official Libri2Mix metadata.
* The VoiceBank-DEMAND training set is also part of the backbone's original training data.

## 13. Future work
1. Train A2 (wave refiner) + A3 (mixture consistency) for separation and A4 (T-F refiner) for enhancement; ablate.
2. Rank / layer-subset ablation for LoRA (r ∈ {4, 8, 32}; attention-only vs all layers).
3. Noisy-reverberant separation (WHAM!/WHAMR!) and joint separation + enhancement.
4. Speaker-consistent long-audio separation (embedding-based stitching) — the v1 audit showed chunk-level speaker swaps.
5. Evaluate on the official Libri2Mix test metadata for a literature-comparable separation number.

---

## 14. Reproduction and file map
```
docs/LITERATURE_REVIEW.md          full literature review with verified references
docs/PROJECT_CONTEXT.md            this document
evaluation/                        v1 audit (run_full_evaluation.py, run_supplementary.py, EVALUATION_REPORT.md, results/)
finetune/
  common.py  data.py               model loading (ClearerVoice shim), SE front-end, datasets & test-set builders
  lora.py  variants.py             LoRA, refiners, mixture consistency, adapter save/load
  train_ss.py  train_se.py         training (LoRA, metric-GAN, activation checkpointing, resume)
  eval_ss.py  eval_se.py           evaluation (SI-SDR(i), PESQ-WB/NB, STOI)
  baselines.py                     v1 Conv-TasNet separator and the recovered v1 denoiser
  checkpoints/                     trained adapters
  results/                         all JSON results in this document
  README.md                        short results summary
```
Environment: Python 3.10, PyTorch 2.5.1 (CUDA 12.1), `pesq`, `pystoi`, `einops`, `rotary_embedding_torch`, `pyloudnorm`.
Backbone code: ClearerVoice-Studio (github.com/modelscope/ClearerVoice-Studio), pointed to by `CLEARPARTY_WORK`.

```bash
python -m finetune.train_ss --name ss_lora --rank 16 --steps 600 --bs 2 --accum 4 --seconds 3 --amp 0
python -m finetune.train_se --name se_lora_gan --rank 16 --steps 3000 --gan 1
python -m finetune.eval_ss --system adapter:finetune/checkpoints/ss_lora16_best.pt
python -m finetune.eval_se --system adapter:finetune/checkpoints/se_lora16_gan_best.pt --set vbdmd     # or multinoise / repo25
```

---

## 15. References (all verified via arXiv / Crossref)
* [R1] Y. Luo, N. Mesgarani. Conv-TasNet: Surpassing Ideal Time–Frequency Magnitude Masking for Speech Separation. IEEE/ACM TASLP 27(8):1256–1266, 2019. doi:10.1109/TASLP.2019.2915167
* [R2] Y. Luo, Z. Chen, T. Yoshioka. Dual-path RNN. arXiv:1910.06379
* [R3] C. Subakan et al. Attention is All You Need in Speech Separation (SepFormer). arXiv:2010.13154
* [R4] S. Zhao, B. Ma. MossFormer. arXiv:2302.11824
* [R5] S. Zhao et al. MossFormer2. arXiv:2312.11825
* [R6] Z.-Q. Wang et al. TF-GridNet. arXiv:2211.12433
* [R7] R. Cao, S. Abdulatif, B. Yang. CMGAN: Conformer-based Metric GAN for Speech Enhancement. arXiv:2203.15149
* [R8] S. Zhao et al. FRCRN. arXiv:2206.07293
* [R9] Y.-X. Lu, Y. Ai, Z.-H. Ling. MP-SENet. arXiv:2308.08926
* [R10] S. Zhao, Z. Pan, B. Ma. ClearerVoice-Studio. arXiv:2506.19398
* [R11] M. Kolbæk et al. Utterance-level Permutation Invariant Training. arXiv:1703.06284
* [R12] J. Le Roux et al. SDR – half-baked or well done? arXiv:1811.02508
* [R13] E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685
* [R14] S. Wisdom et al. Differentiable Consistency Constraints for Improved Deep Speech Enhancement. arXiv:1811.08521
* [R15] V. Panayotov et al. Librispeech. ICASSP 2015. doi:10.1109/ICASSP.2015.7178964
* [R16] J. Cosentino et al. LibriMix. arXiv:2005.11262
* [R17] C. Valentini-Botinhao et al. VoiceBank-DEMAND. SSW 2016. doi:10.21437/SSW.2016-24
* [R18] J. Thiemann, N. Ito, E. Vincent. DEMAND. Proc. Meetings on Acoustics 19, 2013. doi:10.1121/1.4799597
* [R19] K. J. Piczak. ESC-50. ACM MM 2015. doi:10.1145/2733373.2806390
* [R20] G. Wichern et al. WHAM!. arXiv:1907.01160
* [R21] C. H. Taal et al. STOI. ICASSP 2010. doi:10.1109/ICASSP.2010.5495701
* [R22] A. Radford et al. Whisper. arXiv:2212.04356
* Architecture background: W. Hua et al., Transformer Quality in Linear Time (arXiv:2202.10447); S. Zhang et al., FSMN (arXiv:1512.08301).

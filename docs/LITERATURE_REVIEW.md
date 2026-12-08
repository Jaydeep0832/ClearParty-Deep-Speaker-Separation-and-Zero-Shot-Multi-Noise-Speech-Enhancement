# Literature Review: Deep Networks for Speaker Separation and Multi-Noise Speech Enhancement

ClearParty v3 – background for the LoRA fine-tuning study. Every paper cited here was looked up (arXiv API /
Crossref) while writing this document; the numbers quoted from papers are the ones in their abstracts. Numbers
marked **(measured)** were produced in this repository (see `finetune/README.md` and `finetune/results/`).

---

## 1. Problem statement

A single microphone records `x(t) = Σ_i s_i(t) + Σ_j n_j(t)`.

* **Speaker separation (cocktail-party problem):** recover each talker `s_i` from the mixture (here C = 2,
  noise-free or with mild noise). It is *permutation ambiguous*: the network has no ground-truth order of outputs,
  so training must be permutation invariant.
* **Speech enhancement / denoising:** recover one clean `s` when `n = Σ_j n_j` is a *compound* of several
  simultaneous, non-stationary noises (the ClearParty "3–4 noises at 0–10 dB SNR" condition).

Both are monaural (1 microphone ≪ N sources), so spatial filtering is impossible; the model must use only the
spectro-temporal structure of speech.

## 2. How the field got here

### 2.1 Separation
| Stage | Idea | Representative work |
|---|---|---|
| Permutation problem | Frame-level labels are ambiguous; train with the best output-to-speaker assignment **per utterance** (uPIT) | Kolbæk et al., 2017 [R11] |
| Time-domain end-to-end | Replace STFT with a *learned* 1-D conv encoder/decoder, apply a mask in the learned basis, train directly on SI-SDR → no phase problem, low latency | **Conv-TasNet** [R1] |
| Long-sequence modelling | A 16 kHz utterance is ~10⁴–10⁵ frames; chop into chunks and alternate *intra-chunk* and *inter-chunk* modelling (dual-path) | DPRNN [R2] |
| Attention | Replace RNNs with Transformers inside the dual-path scheme; SepFormer reports 22.3 dB SI-SNRi on WSJ0-2mix | **SepFormer** [R3] |
| Gated single-head attention | One simple gated attention that mixes local-chunk full attention and global *linearised* attention, plus convolution; reaches the then-reported upper bound on WSJ0-3mix | **MossFormer** [R4] |
| + "RNN-free recurrence" | Add a feed-forward sequential memory network (FSMN) with gated conv units and dense connections to model fine-scale recurrent patterns; reported to surpass MossFormer on WSJ0-2/3mix, Libri2Mix, WHAM!/WHAMR! | **MossFormer2** [R5] |
| T-F domain again | Complex spectral mapping with full-band + sub-band + cross-frame attention; 23.5 dB SI-SDRi on WSJ0-2mix | TF-GridNet [R6] |

Training target throughout: scale-invariant SDR [R12],
`SI-SDR = 10 log10( ‖αs‖² / ‖αs − ŝ‖² ),  α = ⟨ŝ,s⟩/‖s‖²`, maximised under the best permutation.

### 2.2 Enhancement
* **Magnitude masking** (IRM/IBM) discards phase → perceptual ceiling. **Complex-ratio masks / complex spectral
  mapping** estimate real and imaginary parts, so phase is repaired as well.
* **Power-law compression** of the magnitude (|X|^0.3) balances loud and quiet T-F bins and became standard.
* **Convolutional recurrent encoder–decoders** (CRN → **FRCRN** [R8], which applies frequency recurrence with FSMN).
* **Conformer / Transformer T-F models with a metric discriminator**: **CMGAN** [R7] decouples magnitude and
  complex estimation and trains a discriminator to predict PESQ so the generator optimises a *perceptual* score
  (reported 3.41 PESQ on VoiceBank+DEMAND). **MP-SENet** [R9] estimates magnitude and wrapped phase in parallel.
* **ClearerVoice-Studio** [R10] packages MossFormer-family models for practical use, including the
  **MossFormerGAN_SE_16K** enhancement model used in this project.

## 3. The two backbones used in ClearParty v3 (read from the source code)

### 3.1 Track 1 – MossFormer2-SS-16K (55.7 M parameters, **measured** by instantiating the model)

```
mixture x (B,T) @16 kHz
  └─ Encoder  Conv1d(1→512, k=16, stride=8) + ReLU                      -> (B,512,T/8)
  └─ MaskNet
        LayerNorm → Conv1d(512→512, 1×1) → + sinusoidal global position encoding
        24 × MossFormer2 layer, each =
              FLASH_ShareA_FFConvM      gated single-head attention
                  · ScaleNorm, single head with query/key dim 128, rotary position embedding
                  · local full attention inside groups of 256 frames  +  linear (global) attention over all groups
                  · conv-augmented feed-forward projections (depthwise k=17 conv inside FFConvM)
              Gated_FSMN_Block_Dilated  "RNN-free recurrence": dilated FSMN with gated conv units + dense connections
        PReLU → Conv1d(512→512·2) → split per speaker → tanh(·)⊙σ(·) gate → 1×1 conv → ReLU mask
  └─ ŝ_i = ConvTranspose1d( encoder_output ⊙ mask_i )  (i = 1,2)
```
Why it works: the 8× down-sampled learned basis keeps sequence length tractable; local attention captures
fine detail, linearised global attention provides utterance-level context for *tracking who is who*, and the
FSMN supplies cheap recurrent memory. 168 `nn.Linear` layers hold 45.7 M of the 55.7 M parameters – i.e. the
network is dominated by exactly the layer type LoRA targets.

### 3.2 Track 2 – MossFormerGAN_SE_16K (3.13 M parameters, **measured**)

```
noisy x (B,T) → RMS-normalise → STFT (win 400, hop 100, Hamming) → |X|^0.3 compression → (B,2,T',201)
  └─ DenseEncoder   3 channels (mag,real,imag) → 64 channels (dilated dense net with FSMN layers)
  └─ 6 × SyncANetBlock   (TF-GridNet-style [R6] with MossFormer parts)
        frequency path:  gated u/v projections · FSMN · MossFormer attention (group = #freq bins) · SE layer · residual
        time path:       the same on the time axis (group 256)
  └─ MaskDecoder    sub-pixel conv → magnitude mask (learnable-slope PReLU output)  → mask ⊙ |X| with the NOISY phase
  └─ ComplexDecoder → residual (real, imag) added to the masked estimate
  └─ un-compress |.|^(1/0.3) → iSTFT → de-normalise
training-time only: Discriminator (CNN + 2 Conformer blocks + attention pooling) predicting PESQ(ŝ, s)∈[0,1]
loss = 0.1·L_RI + 0.9·L_mag + 0.2·L_time + 0.05·L_GAN         (MetricGAN-style, as in CMGAN [R7])
```
Magnitude masking gives a stable base, the complex residual repairs phase, and the metric discriminator
pushes the generator toward higher PESQ.

### 3.3 The ClearParty v1 baselines (kept for comparison)
Conv-TasNet [R1] with N=256 filters, L=20, 3×8 dilated depthwise-separable blocks (3.4 M parameters), 8 kHz.
Our evaluation showed the shipped enhancement checkpoint could not be loaded through the repository's own model
file (different layer names) – see `evaluation/EVALUATION_REPORT.md`.

## 4. Parameter-efficient adaptation: LoRA

Freeze the pretrained weight `W ∈ R^{out×in}` and learn a low-rank update
`W' = W + (α/r)·B A,  A ∈ R^{r×in}, B ∈ R^{out×r}`, `B = 0` at start, so the adapted model *is* the pretrained
model at step 0 [R13]. After training `BA` is merged into `W` → **no inference cost**. Properties relevant here:

* trainable parameters ≈ 2·r·(in+out) per layer – a few percent of the backbone;
* optimizer state and activation memory shrink, which is what lets a 55.7 M-parameter separator train on a 12 GB
  GPU (together with fp16 autocast and activation checkpointing);
* the small adapter file (a few MB) can be swapped per domain without storing a second copy of the backbone;
* original LoRA work targets Transformer attention/FFN matrices; MossFormer's projections are `Linear` and 1×1 `Conv1d`
  layers, so we adapt all of them (`finetune/lora.py`). Depth-wise / long-kernel convolutions and norms stay frozen.

## 5. Architectural changes studied in v3 (hypotheses → tested in `finetune/README.md`)

| ID | Change | Rationale | Where |
|---|---|---|---|
| A1 | LoRA on every Linear / 1×1-Conv | adapt to LibriSpeech-style mixtures / compound noise cheaply | both tracks |
| A2 | **Wave refiner** – 2nd-stage TCN (the ClearParty Conv-TasNet design) taking [mixture, ŝ₁, ŝ₂], zero-initialised residual | fix residual leakage the first stage leaves; re-uses v1 ideas | separation |
| A3 | **LS-scaled mixture consistency** (Σŝ_i = x after least-squares rescaling, cf. [R14]) | parameter-free constraint; removes energy that is not explained by any speaker | separation |
| A4 | **T-F refiner** – small residual 2-D conv net on [noisy, first-pass] compressed spectra, zero-initialised | iterative refinement of magnitude *and* phase | enhancement |
| A5 | Metric-discriminator fine-tuning with PESQ labels on **compound-noise** data | directly optimise the target metric in the target condition | enhancement |
| A6 | Telephony band-limit augmentation (8 kHz round trip) and held-out noise types | the project's original stress tests are 8 kHz; test on unseen noise categories | both |

## 6. Data and metrics

| Name | Use | Reference |
|---|---|---|
| LibriSpeech (train-clean-100 / dev-clean / test-clean) | clean speech, speaker mixtures (Libri2Mix-style mixing, own generation) | [R15], mixing protocol after [R16] |
| VoiceBank-DEMAND | standard SE benchmark (824 test utterances, unseen speakers & noise at 2.5–17.5 dB SNR) | [R17] |
| DEMAND | 17 real-world noise environments (16-channel); 5 environments held out for testing | [R18] |
| ESC-50 | 2 000 environmental clips; fold 5 held out | [R19] |
| WHAM! (not used here, cited for context) | noisy speaker mixtures | [R20] |

Metrics: SI-SDR / SI-SDRi [R12]; **PESQ** ITU-T P.862 (wide-band 16 kHz "PESQ-WB", narrow-band 8 kHz "PESQ-NB",
implemented by the `pesq` package); **STOI** [R21]; word-error-rate with Whisper [R22] for the end-to-end system.
Note that PESQ-NB scores are systematically higher than PESQ-WB for the same audio (different scale and band).

## 7. References (all verified)

* [R1] Y. Luo, N. Mesgarani. *Conv-TasNet: Surpassing Ideal Time–Frequency Magnitude Masking for Speech Separation.* IEEE/ACM TASLP 27(8):1256–1266, 2019. doi:10.1109/TASLP.2019.2915167 · arXiv:1809.07454
* [R2] Y. Luo, Z. Chen, T. Yoshioka. *Dual-path RNN: efficient long sequence modeling for time-domain single-channel speech separation.* arXiv:1910.06379 (ICASSP 2020)
* [R3] C. Subakan, M. Ravanelli, S. Cornell et al. *Attention is All You Need in Speech Separation.* arXiv:2010.13154 (ICASSP 2021)
* [R4] S. Zhao, B. Ma. *MossFormer: Pushing the Performance Limit of Monaural Speech Separation using Gated Single-Head Transformer with Convolution-Augmented Joint Self-Attentions.* arXiv:2302.11824
* [R5] S. Zhao, Y. Ma, C. Ni et al. *MossFormer2: Combining Transformer and RNN-Free Recurrent Network for Enhanced Time-Domain Monaural Speech Separation.* arXiv:2312.11825
* [R6] Z.-Q. Wang, S. Cornell, S. Choi et al. *TF-GridNet: Integrating Full- and Sub-Band Modeling for Speech Separation.* arXiv:2211.12433
* [R7] R. Cao, S. Abdulatif, B. Yang. *CMGAN: Conformer-based Metric GAN for Speech Enhancement.* arXiv:2203.15149
* [R8] S. Zhao, B. Ma, K. N. Watcharasupat et al. *FRCRN: Boosting Feature Representation using Frequency Recurrence for Monaural Speech Enhancement.* arXiv:2206.07293 (ICASSP 2022)
* [R9] Y.-X. Lu, Y. Ai, Z.-H. Ling. *Explicit Estimation of Magnitude and Phase Spectra in Parallel for High-Quality Speech Enhancement.* arXiv:2308.08926
* [R10] S. Zhao, Z. Pan, B. Ma. *ClearerVoice-Studio: Bridging Advanced Speech Processing Research and Practical Deployment.* arXiv:2506.19398 (code: github.com/modelscope/ClearerVoice-Studio, Apache-2.0)
* [R11] M. Kolbæk, D. Yu, Z.-H. Tan et al. *Multi-talker Speech Separation with Utterance-level Permutation Invariant Training of Deep Recurrent Neural Networks.* arXiv:1703.06284
* [R12] J. Le Roux, S. Wisdom, H. Erdogan, J. Hershey. *SDR – half-baked or well done?* arXiv:1811.02508 (ICASSP 2019)
* [R13] E. J. Hu, Y. Shen, P. Wallis et al. *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685 (ICLR 2022)
* [R14] S. Wisdom, J. R. Hershey, K. Wilson et al. *Differentiable Consistency Constraints for Improved Deep Speech Enhancement.* arXiv:1811.08521
* [R15] V. Panayotov, G. Chen, D. Povey, S. Khudanpur. *Librispeech: An ASR corpus based on public domain audio books.* ICASSP 2015. doi:10.1109/ICASSP.2015.7178964
* [R16] J. Cosentino, M. Pariente, S. Cornell et al. *LibriMix: An Open-Source Dataset for Generalizable Speech Separation.* arXiv:2005.11262
* [R17] C. Valentini-Botinhao, X. Wang, S. Takaki, J. Yamagishi. *Investigating RNN-based speech enhancement methods for noise-robust Text-to-Speech.* SSW 2016. doi:10.21437/SSW.2016-24
* [R18] J. Thiemann, N. Ito, E. Vincent. *The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND).* Proc. Meetings on Acoustics 19, 2013. doi:10.1121/1.4799597
* [R19] K. J. Piczak. *ESC: Dataset for Environmental Sound Classification.* ACM Multimedia 2015. doi:10.1145/2733373.2806390
* [R20] G. Wichern, J. Antognini, M. Flynn et al. *WHAM!: Extending Speech Separation to Noisy Environments.* arXiv:1907.01160
* [R21] C. H. Taal, R. C. Hendriks, R. Heusdens, J. Jensen. *A short-time objective intelligibility measure for time-frequency weighted noisy speech.* ICASSP 2010. doi:10.1109/ICASSP.2010.5495701
* [R22] A. Radford, J. W. Kim, T. Xu et al. *Robust Speech Recognition via Large-Scale Weak Supervision.* arXiv:2212.04356
* Also used for architecture background: W. Hua et al., *Transformer Quality in Linear Time* (arXiv:2202.10447, the FLASH attention that MossFormer builds on); S. Zhang et al., *Feedforward Sequential Memory Networks* (arXiv:1512.08301, FSMN).

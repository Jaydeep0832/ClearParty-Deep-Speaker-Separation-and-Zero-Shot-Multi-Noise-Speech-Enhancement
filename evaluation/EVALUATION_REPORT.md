# ClearParty – Evaluation Report (run 2026-12-07)

Hardware: NVIDIA TITAN Xp (12 GB), PyTorch 2.5.1+cu121, offline (no dataset or model downloads).
Reproduce: `python evaluation/run_full_evaluation.py && python evaluation/run_supplementary.py`
(raw tables in `evaluation/results/`). Metrics: SI-SDR (zero-mean, permutation-invariant for 2 talkers), PESQ narrow-band 8 kHz, STOI, WER (Whisper medium.en).

## What could and could not be tested
| Item | Status |
|---|---|
| Separation checkpoint `tasnet_v2_epoch50.pth` | Tested (loads strictly, 3.40 M params, epoch 50, stored val SI-SDR 11.79 dB) |
| Libri2Mix / 14,269-pair / 200-pair test sets cited in README | **Not available – claims not reproducible here** |
| Bundled separation samples | Only **one** distinct 4 s item (the two "Input Mixture" files differ by <0.0004 amplitude) |
| MossFormerGAN_SE_16K | **Model not runnable** (no `clearvoice`, no checkpoint, offline). Stored outputs of the 25 tests were re-scored instead |
| Conv-TasNet denoiser `denoiser_best.pth` | Tested after rebuilding the notebook architecture (see finding 1) |

## Task 1 – Speaker separation (Conv-TasNet + uPIT, 8 kHz)
**A. Bundled 4 s sample** (mixture SI-SDR 0.07 dB, PESQ 1.69, STOI 0.71)
| System | SI-SDR | SI-SDRi | PESQ | STOI |
|---|---|---|---|---|
| epoch-50, raw network | 15.00 | **+14.93** | 2.69 | 0.91 |
| epoch-50, app pipeline (+Wiener) | 13.17 | **+13.09** | 2.42 | 0.89 |
| fine-tuned `checkpoints_gpu_v2` epoch 5 (+Wiener) | 13.17 | +13.10 | 2.46 | 0.90 |
| shipped "Natural Wiener-Reconstructed" files | 13.20 | +13.13 | 2.41 | 0.89 |
| shipped "Separated Speaker 1/2 (Model Output)" files | -4.62 | -4.69 | 1.45 | 0.54 |

**B. 167.7 s two-speaker conversation (TTS voices David/Zira, full pipeline, GPU RTF 0.017)**
| Metric | epoch-50 | gpu_v2 epoch 5 |
|---|---|---|
| Whole-file PIT SI-SDR / SI-SDRi | 0.09 / +0.21 dB | -3.02 / -2.90 dB |
| Mean over 10 s windows SI-SDRi (std) | +0.68 (9.8) dB | -0.65 (9.5) dB |
| PESQ (mixture → output) | 3.36 → 2.70 | 3.36 → 2.26 |
| STOI (mixture → output) | 0.89 → 0.75 | 0.89 → 0.69 |
| **Overlap windows only** (both talkers active, 18×4 s) | SI-SDR 7.39, SI-SDRi **+7.50**, STOI 0.92 | – |
| Single-talker windows (23×4 s) | SI-SDR −33 dB (ill-posed: one reference is silent) | – |

**C. Diarised ASR (Whisper medium.en, WER on ground-truth script)**
| Condition | WER David | WER Zira | Mean |
|---|---|---|---|
| Clean reference tracks (ceiling) | 15.6% | 13.7% | 14.7% |
| Unseparated mixture | 109.9% | 102.4% | 106.1% |
| **Separated (epoch-50 + Wiener)** | 46.9% | 47.2% | **47.0%** |
| Separated (gpu_v2 epoch 5) | 79.7% | 89.2% | 84.4% |

## Task 2 – Multi-noise speech enhancement (25 stress tests, 3–4 simultaneous noises, SNR 0–10 dB)
| System | SI-SDR | SI-SDR gain | PESQ | STOI | Tests improved |
|---|---|---|---|---|---|
| Noisy input | 5.21 | – | 1.61 | 0.78 | – |
| **MossFormerGAN_SE_16K** (stored outputs, re-scored) | **14.20** | **+8.99 ± 0.85** | **2.79** (+1.18) | **0.92** (+0.14) | 25/25 |
| Conv-TasNet denoiser, raw | 10.43 | +5.22 ± 1.03 | 1.89 (+0.29) | 0.82 (+0.04) | 25/25 |
| Conv-TasNet denoiser + Wiener (app pipeline) | 10.01 | +4.80 ± 0.78 | 1.82 (+0.21) | 0.83 (+0.05) | 25/25 |
| Same denoiser through `src/model.py` as the app loads it | −7.39 | −12.6 | 1.19 | 0.54 | 0/25 |

Re-scoring the stored MossFormer outputs reproduces the committed CSV to within 0.003 dB / 0.000 PESQ / 0.000 STOI, so the benchmark numbers are internally consistent (87.18% = error-energy reduction as defined in `tools/run_mossformer_25_tests.py`).
By noise count (SI-SDR in → MossFormer): 3 noises 4.75 → 13.46, 4 noises 5.62 → 14.87.

## Auto task-routing and API
- `task_classifier.py` routing accuracy: **17.9% (5/28)**. Separation recall 2/3 (the 3-min conversation was routed to ENHANCEMENT); enhancement recall **3/25** (22 noisy mixtures routed to SEPARATION).
- FastAPI (`api_server.py`, real HTTP): `/api/system-status`, `/api/samples`, `/api/process` (separation, enhancement, 167 s upload) and `/` all returned 200 with correct outputs; GPU speed 20–59× real time.

## Findings (code/claims vs. measurements)
1. **Enhancement path in the app uses random weights.** `denoiser_best.pth` was saved from the notebook's model (keys `encoder.0…`, `blocks.N.net.*`); `speech_enhancement/src/model.py` has different names/structure (222 missing + 222 unexpected keys). `api_server.py`, `long_audio_engine.py` load with `strict=False`, so nothing is loaded silently. App output is worse than the input (SI-SDR −7.4 dB). The real checkpoint gives +4.8 dB.
2. **Auto-routing is broken** (finding above): in AUTO mode most noisy single-speaker audio is sent to separation.
3. **ASR fails offline / by default:** `transcribe_*` default to `small.en`, which is not cached (`asr_error: Connection reset`); `api_server` pre-loads `medium.en` but never passes it on. With `medium.en` ASR works (table C).
4. **README separation headline (+13.13 dB, PESQ 2.32, STOI 0.90) matches a single 4 s sample** (measured +13.09–13.13), not the 14,269-pair set; the checkpoint's own recorded validation SI-SDR is 11.79 dB. The Conv-TasNet baseline "65% attenuation" for enhancement is not reproduced (real denoiser: ≈5% by the same error-energy definition; SI-SDR gain +4.8 dB vs README +4.64 dB is consistent).
5. **Fine-tuned `checkpoints_gpu_v2` is not better** than epoch 50 and is clearly worse on the long conversation (WER 84% vs 47%).
6. **Long conversation is hard for the separator**: whole-file SI-SDRi ≈ +0.2 dB because most of it is one talker at a time and chunk-level speaker swaps hurt; during real overlap it achieves +7.5 dB.
7. The shipped "Separated Speaker 1/2 (Model Output)" sample WAVs do not correspond to the reference speakers (−4.6 dB SI-SDR).

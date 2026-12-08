# ClearParty – CPU Speech Demo (Enhancement + Two-Speaker Separation)

A self-contained, offline, CPU-only demo for the faculty review. It contains the models (pretrained and
fine-tuned), the 10 input recordings, all pre-computed outputs, and a one-click Windows launcher.

| Task | Model (name / version) | Size | What it produces |
|---|---|---|---|
| 1. Speech enhancement (single **and** multi-noise, one model) | **MossFormerGAN_SE_16K** – ClearerVoice-Studio (Alibaba Speech Lab, HF `alibabasglab/MossFormerGAN_SE_16K`), + our LoRA adapter | 3.1 M params | enhanced WAV, transcript, mel-spectrograms |
| 2. Two-speaker separation | **MossFormer2_SS_16K** – ClearerVoice-Studio (HF `alibabasglab/MossFormer2_SS_16K`), + our LoRA adapter | 55.7 M params | 2 separated WAVs, mel-spectrograms, 2 transcripts, input spectrogram |
| Baseline (comparison only) | ClearParty v1 Conv-TasNet + Wiener post-filter (8 kHz) | 3.4 M params | separation metrics |
| Transcription | OpenAI **Whisper small.en**, CTranslate2 int8 (`faster-whisper` 1.2.1, model `Systran/faster-whisper-small.en`) | 244 M params | text + WER |

MossFormerGAN-SE is the enhancement model already used in the ClearParty project (README "MossFormerGAN SOTA").
For separation the project's Conv-TasNet + Wiener is kept as the baseline; MossFormer2-SS (same ClearerVoice family)
is used as the main separator because it is the current state-of-the-art model of that toolkit
(on our 300-mixture LibriSpeech test it scored 19.9 dB SI-SDRi vs 9.4 dB for Conv-TasNet).

---

## 1. Run it on Windows (one click)

> **Git checkout vs ZIP:** the ZIP release contains all model weights. In the GitHub repository the large pretrained weights
> (`models/pretrained/`, >100 MB each) are not stored; `run_demo.bat` downloads them automatically on first run
> (`python download_models.py`, ~1.2 GB from HuggingFace). The fine-tuned LoRA adapters are included.


1. Install **Python 3.12 (64-bit)** from python.org – tick *"Add python.exe to PATH"*.
2. Unzip `speech_demo_presentation.zip` to a folder **without** special characters (e.g. `C:\demo`).
3. Double-click **`run_demo.bat`**.
   * First run only: creates `.venv` and installs the pinned CPU packages (~1.5 GB download, 5–15 min, needs internet).
   * Then choose:
     | Key | Action | Time |
     |---|---|---|
     | **1** (default after 30 s) | open the pre-computed report | instant |
     | **2** | **live CPU demo** – runs both models + Whisper on a 20 s excerpt of one file per task, then opens the report (with a "Live CPU run" section) | ~5–10 min |
     | **3** | full pipeline on CPU over all 10 files | ~1.5–3 h on a laptop |
4. The report `outputs\results_report.html` opens in the browser: tables, audio players, spectrograms and transcripts side by side.

Command-line equivalents (inside the venv):
```bat
.venv\Scripts\python src\run_pipeline.py --mode report                 :: rebuild the report only
.venv\Scripts\python src\run_pipeline.py --mode quick --excerpt 20     :: live excerpt demo
.venv\Scripts\python src\run_pipeline.py --mode full --model both      :: everything, pretrained + fine-tuned
.venv\Scripts\python src\finetune.py --task se --bs 1 --seconds 2 --steps 600   :: re-train the SE adapter (CPU: ~2.5 h)
.venv\Scripts\python src\finetune.py --task ss --bs 1 --seconds 3 --steps 300   :: re-train the SS adapter (CPU: ~2.5 h)
```

## 2. Folder structure
```
speech_demo_presentation/
├── run_demo.bat                 one-click launcher (venv + install + run + open report)
├── requirements.txt             pinned, CPU PyTorch 2.5.1+cpu (Python 3.12)
├── requirements-optional.txt    pesq (needs a C++ compiler on Windows) – optional
├── README.md  DEMO_SCRIPT.md    instructions / presentation talking points
├── data/
│   ├── metadata.json            provenance of every file, reference transcripts
│   ├── enhancement/             enh_01..03_single.wav, enh_04..05_multi.wav  (+ reference/ clean speech)
│   └── separation/              sep_01..05_mixture.wav                       (+ reference/ speaker1/2)
├── models/
│   ├── pretrained/              MossFormerGAN_SE_16K.pt, MossFormer2_SS_16K.pt, faster-whisper-small.en/
│   ├── finetuned/               se_lora_adapter.pt, ss_lora_adapter.pt, *_training_log.json
│   └── baseline/                convtasnet_v2_epoch50.pth (ClearParty v1)
├── src/
│   ├── run_pipeline.py          orchestrates enhancement → separation → ASR → metrics → plots → report
│   ├── enhance.py  separate.py  long-audio inference (windowing, cross-fade, speaker-order alignment)
│   ├── transcribe.py            Whisper small.en (CPU int8) + WER
│   ├── metrics.py  plots.py     PESQ / STOI / SI-SDR, spectrogram + mel-spectrogram PNGs
│   ├── finetune.py  lora.py     in-sample LoRA fine-tuning (CPU or GPU)
│   ├── models.py  common.py     model loading, adapters, paths, audio I/O
│   ├── make_report.py           HTML report
│   ├── build_data.py            how the 10 inputs were made from public corpora (author only)
│   └── clearvoice_models/       vendored model code from ClearerVoice-Studio (Apache-2.0, licence included)
└── outputs/
    ├── enhancement/  separation/  (+ pretrained/, baseline_v1/ sub-folders)   output WAVs
    ├── plots/  transcripts/                                                  PNGs, TXT
    ├── metrics.json  metrics_enhancement.csv  metrics_separation.csv
    └── results_report.html
```

## 3. The test data (10 files, 1–2 min each)
Built by `src/build_data.py` from public corpora, so every file has a clean reference and an exact transcript:
* **Speech:** LibriSpeech *test-clean* (CC BY 4.0) – real read English, speakers never used for training.
  Consecutive utterances of one speaker are joined (0.25 s gaps) into 81–99 s recordings.
* **Enhancement:** `enh_01` bus, `enh_02` cafeteria babble, `enh_03` public square (single noise, DEMAND);
  `enh_04` living room + office + ESC-50 events (3 noises), `enh_05` bus + cafeteria + square + events (4 noises).
  Overall SNR 5 dB for all five files.
* **Separation:** five fully overlapped two-speaker mixtures (3 female/male, 1 female/female, 1 male/male),
  relative level within ±2.5 dB.
* DEMAND (CC BY 4.0) environments and ESC-50 fold 5 (CC BY-NC 3.0) were **held out** from all model training.

## 4. Fine-tuning (what was done, and how to read the results)
| | Enhancement | Separation |
|---|---|---|
| Method | LoRA (rank 8, α 16) on all Linear and 1×1-Conv layers; backbone frozen | same |
| Trainable params | 0.24 M of 3.37 M | 1.64 M of 57.4 M |
| Data | **first 70 %** of each of the 5 files | **first 70 %** of each of the 5 files |
| Loss | 0.1·RI + 0.9·magnitude (compressed spectra) + 0.2·time-L1 (MossFormerGAN recipe without the GAN term) | negative permutation-invariant SI-SDR |
| Optimiser | AdamW, lr 2e-4, warm-up + cosine, grad-clip 5 | AdamW, lr 1e-4, warm-up + cosine, grad-clip 5 |
| Steps × batch × chunk | 600 × 1 × 2 s | 300 × 1 × 3 s |
| Shipped adapters trained on | workstation GPU (TITAN Xp): 13 min | workstation GPU: 10 min |
| Same script on CPU (8 threads, measured) | ≈ 16 s/step → ≈ 2.6 h | ≈ 29 s/step → ≈ 2.4 h |

**Transparency.** "fine-tuned" numbers on the whole files are **in-sample** (70 % of each file was seen in
training). The report therefore also gives every metric on the **held-out tail** (last 30 % of each file, never seen),
and the **pretrained (zero-shot)** numbers. The model weights were not tuned on any other part of these files.

## 5. Metrics
* **PESQ-WB** – ITU-T P.862.2 wide-band, 16 kHz (official C implementation via the `pesq` package). Range 1.04–4.64.
* **PESQ-NB** – ITU-T P.862 narrow-band on an 8 kHz copy (telephone scale, range 1.0–4.5; higher than WB for the same audio).
* **STOI** – short-time objective intelligibility (0–1). **SI-SDR / SI-SDRi** – scale-invariant SDR (and its improvement over the input).
* **WER** – word error rate of Whisper small.en against the LibriSpeech reference text (lower-cased, punctuation removed, numbers spelled out).
* Pre-computed PESQ is always in the report. If the optional `pesq` package cannot be installed on Windows, a live run skips PESQ and says so.

## 6. Run-time notes (CPU)
* Long files are processed in windows (8 s for enhancement, 6 s for separation) with cross-fades, so memory stays
  bounded for 1–2 min recordings (measured peak ≈ 4.2 GB RAM for the whole process, including both models). For separation each window's speakers are re-ordered to match the
  previous window, so speaker 1 stays speaker 1 for the whole file.
* Measured on this workstation (8 threads): MossFormerGAN-SE ≈ 5× real time, MossFormer2-SS ≈ 5× real time,
  Whisper small.en int8 ≈ 0.22× real time. A full 10-file CPU run is therefore ~1.5–3 h; that is why the report
  is pre-computed and the live option uses 20 s excerpts. The shipped outputs were computed with exactly this code on
  the workstation GPU (`--device cuda`). `python src/cpu_check.py` re-ran one full-length file per task on CPU: 81.8 s enhanced in 399 s (RTF 4.9), 88.6 s separated in 426 s (RTF 4.8), no memory errors, and the CPU outputs match the shipped GPU outputs to 72–75 dB SI-SDR, i.e. identical (`outputs/cpu_check.json`).

## 7. Troubleshooting
| Symptom | Fix |
|---|---|
| "Python 3.12 was not found" | install Python 3.12 64-bit, tick "Add to PATH", re-run |
| pip errors / time-outs | check internet/proxy; delete the `.venv` folder and run again |
| "optional pesq not installed" | harmless; for live PESQ install *Microsoft C++ Build Tools* then `.venv\Scripts\pip install pesq==0.0.4` |
| Audio does not play in the report | open the report in Chrome / Edge (Firefox also works); keep the folder structure intact |
| Out-of-memory on very small laptops | use option 2 (excerpt) or `--excerpt 10` |

## 8. Licences and credits
ClearerVoice-Studio model code and weights: Apache-2.0 (`src/clearvoice_models/LICENSE_...`).
Whisper: MIT. LibriSpeech, DEMAND: CC BY 4.0. ESC-50: CC BY-NC 3.0 (non-commercial; used only for evaluation noise).

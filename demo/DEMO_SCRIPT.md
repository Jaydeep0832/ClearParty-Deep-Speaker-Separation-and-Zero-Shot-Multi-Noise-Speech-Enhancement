# Demo talking points (5-7 min)
1. **Problem** - one microphone, two challenges: noisy speech (single and 3-4 simultaneous noises) and two people talking at once.
2. **Models** - MossFormerGAN-SE-16K (enhancement, 3.1 M params) and MossFormer2-SS-16K (separation, 55.7 M params), both from ClearerVoice-Studio; Whisper small.en for transcripts. The old ClearParty Conv-TasNet + Wiener is shown as the baseline.
3. **Data** - 10 files of 81-99 s built from LibriSpeech test-clean (unseen speakers, exact transcripts) plus held-out DEMAND / ESC-50 noise at 5 dB SNR.
4. **Fine-tuning** - LoRA adapters (only 0.24 M / 1.64 M trainable parameters) trained on the first 70 % of each file; the last 30 % is never seen and is reported separately. Be explicit: whole-file fine-tuned scores are in-sample.
5. **Results (Overview tab)** - enhancement PESQ-WB 1.76 -> 3.17, STOI 0.92 -> 0.97; separation SI-SDRi 22.2 dB (v1 baseline 10.7 dB), PESQ-WB 3.38, WER 3.9 %.
6. **Honest limits** - PESQ target 3.5 reached only on the bus file; babble and multi-noise at 5 dB stay at 2.5-3.4. Whisper is already robust, so enhancement improves quality/intelligibility rather than WER.
7. **Live** - option 2 of run_demo.bat runs both models on a 20 s excerpt on this laptop's CPU (~5 x real time).

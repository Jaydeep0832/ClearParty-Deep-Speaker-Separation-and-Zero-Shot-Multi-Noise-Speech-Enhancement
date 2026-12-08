"""Re-draw every spectrogram PNG from the WAV files (no model needed)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, OUT, SR, read_wav, load_meta
import plots

def main():
    meta = load_meta(); P = os.path.join(OUT, "plots")
    for e in meta["enhancement"]:
        n = e["file"].replace(".wav", "")
        x = read_wav(os.path.join(DATA, "enhancement", e["file"])); ref = read_wav(os.path.join(DATA, "enhancement", "reference", n + "_clean.wav"))
        plots.spectrogram(x, SR, f"{n}: noisy input", os.path.join(P, f"{n}_input_spec.png"))
        plots.mel_spectrogram(x, SR, f"{n}: noisy input (mel)", os.path.join(P, f"{n}_input_mel.png"))
        plots.mel_spectrogram(ref, SR, f"{n}: clean reference (mel)", os.path.join(P, f"{n}_clean_mel.png"))
        y = os.path.join(OUT, "enhancement", n + "_enhanced.wav")
        if os.path.exists(y): plots.mel_spectrogram(read_wav(y), SR, f"{n}: enhanced (mel)", os.path.join(P, f"{n}_enhanced_mel.png"))
        print("plotted", n)
    for e in meta["separation"]:
        n = e["file"].replace("_mixture.wav", ""); x = read_wav(os.path.join(DATA, "separation", e["file"]))
        plots.spectrogram(x, SR, f"{n}: two-speaker mixture", os.path.join(P, f"{n}_mixture_spec.png"))
        for k in (1, 2):
            y = os.path.join(OUT, "separation", f"{n}_speaker{k}.wav")
            if os.path.exists(y): plots.mel_spectrogram(read_wav(y), SR, f"{n}: separated speaker {k} (mel)", os.path.join(P, f"{n}_speaker{k}_mel.png"))
        print("plotted", n)

if __name__ == "__main__":
    main()

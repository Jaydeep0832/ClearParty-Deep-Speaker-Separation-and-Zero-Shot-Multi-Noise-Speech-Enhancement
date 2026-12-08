"""Spectrogram (linear-frequency, dB) and log-mel spectrogram PNGs (matplotlib, no librosa)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.signal


def _mel_fb(sr, n_fft, n_mels=80, fmin=0.0, fmax=None):
    fmax = fmax or sr / 2
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700.0); mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / sr); fb = np.zeros((n_mels, len(bins)))
    for m in range(1, n_mels + 1):
        l, c, r = pts[m - 1], pts[m], pts[m + 1]
        fb[m - 1] = np.maximum(0, np.minimum((bins - l) / (c - l + 1e-9), (r - bins) / (r - c + 1e-9)))
    return fb


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#94A3B8", "axes.labelcolor": "#334155",
                     "xtick.color": "#475569", "ytick.color": "#475569", "axes.titleweight": "bold", "axes.titlecolor": "#0F172A"})


def _save(img, extent, ylab, title, path, vmin=-80):
    """viridis = perceptually uniform, colour-blind-safe standard colormap"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=120)
    im = ax.imshow(img, origin="lower", aspect="auto", extent=extent, cmap="viridis", vmin=vmin, vmax=0, interpolation="nearest")
    ax.set_xlabel("Time (s)"); ax.set_ylabel(ylab); ax.set_title(title, fontsize=10, loc="left")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025); cb.set_label("dB", color="#334155"); cb.outline.set_visible(False)
    fig.tight_layout(); fig.savefig(path, facecolor="white"); plt.close(fig)


def spectrogram(x, sr, title, path):
    f, t, S = scipy.signal.stft(x, fs=sr, nperseg=512, noverlap=384)
    db = 20 * np.log10(np.abs(S) + 1e-8); db -= db.max()
    _save(db, [0, len(x) / sr, 0, f[-1] / 1000], "Frequency (kHz)", title, path)


def mel_spectrogram(x, sr, title, path, n_mels=80):
    _, t, S = scipy.signal.stft(x, fs=sr, nperseg=512, noverlap=384)
    mel = _mel_fb(sr, 512, n_mels) @ (np.abs(S) ** 2)
    db = 10 * np.log10(mel + 1e-10); db -= db.max()
    _save(db, [0, len(x) / sr, 0, n_mels], "Mel band", title, path)

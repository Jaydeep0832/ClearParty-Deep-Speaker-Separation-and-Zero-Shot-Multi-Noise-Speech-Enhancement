"""Two-speaker separation of long recordings (CPU): windowed inference with
   (1) least-squares level matching of each window to the mixture,
   (2) speaker-permutation alignment between consecutive windows on their overlap,
   (3) linear cross-fade."""
import numpy as np
import torch
import scipy.signal
from common import resample


def _ls_scale(mix, e1, e2):
    """scale the two estimates so that a*e1 + b*e2 ~ mix (fixes the network's arbitrary output gain)"""
    G = np.array([[e1 @ e1, e1 @ e2], [e2 @ e1, e2 @ e2]], np.float64) + 1e-6 * np.eye(2)
    a, b = np.linalg.solve(G, np.array([e1 @ mix, e2 @ mix], np.float64))
    return e1 * a, e2 * b


@torch.no_grad()
def separate(model, x, sr=16000, win_s=6.0, overlap_s=1.5):
    x = np.asarray(x, np.float32); T = len(x); dev = next(model.parameters()).device
    W, O = int(win_s * sr), int(overlap_s * sr)
    outs = [np.zeros(T, np.float32), np.zeros(T, np.float32)]; wsum = np.zeros(T, np.float32)
    prev = None; start = 0
    while start < T:
        end = min(start + W, T); seg = x[start:end]
        est = model(torch.from_numpy(seg)[None].to(dev))
        e1, e2 = est[0][0].cpu().numpy()[: len(seg)], est[1][0].cpu().numpy()[: len(seg)]
        e1, e2 = _ls_scale(seg.astype(np.float64), e1.astype(np.float64), e2.astype(np.float64))
        if prev is not None:                                   # keep speaker order consistent across windows
            n = min(O, len(seg)); p1, p2 = prev
            keep = np.dot(e1[:n], p1) + np.dot(e2[:n], p2); swap = np.dot(e1[:n], p2) + np.dot(e2[:n], p1)
            if swap > keep:
                e1, e2 = e2, e1
        w = np.ones(len(seg), np.float32)
        if start > 0: w[:O] = np.linspace(0, 1, O, dtype=np.float32)[: len(seg)]
        if end < T: w[-O:] = np.linspace(1, 0, O, dtype=np.float32)
        outs[0][start:end] += e1 * w; outs[1][start:end] += e2 * w; wsum[start:end] += w
        if end == T:
            break
        prev = (e1[-O:], e2[-O:]); start = end - O
    return [o / np.maximum(wsum, 1e-6) for o in outs]


@torch.no_grad()
def separate_v1(model, x16):
    """ClearParty v1 pipeline: 8 kHz, 4 s chunks 50 % overlap, sine window, correlation alignment, Wiener post-filter."""
    sig = resample(x16, 16000, 8000); n, hop = 32000, 16000; T = len(sig); dev = next(model.parameters()).device
    win = np.sin((np.arange(n) + 0.5) / n * np.pi).astype(np.float32); w2 = win ** 2
    pad = np.pad(sig, (hop, hop), mode="reflect"); L = len(pad)
    if L < n:
        pad = np.pad(pad, (0, n - L)); L = n
    o1, o2, wb = np.zeros(L, np.float32), np.zeros(L, np.float32), np.zeros(L, np.float32); prev = None
    for s in range(0, L - n + 1, hop):
        est = model(torch.from_numpy(pad[s:s + n])[None].to(dev))[0].cpu().numpy(); c1, c2 = est[0], est[1]
        if prev is not None:
            if np.dot(c1[:hop], prev[1][hop:]) + np.dot(c2[:hop], prev[0][hop:]) > np.dot(c1[:hop], prev[0][hop:]) + np.dot(c2[:hop], prev[1][hop:]):
                c1, c2 = c2, c1
        prev = (c1, c2); o1[s:s + n] += c1 * w2; o2[s:s + n] += c2 * w2; wb[s:s + n] += w2
    nrm = np.maximum(wb[hop:hop + T], 1e-6); s1, s2 = o1[hop:hop + T] / nrm, o2[hop:hop + T] / nrm
    nf, h = 512, 128
    _, _, X = scipy.signal.stft(sig, fs=8000, nperseg=nf, noverlap=nf - h)
    _, _, S1 = scipy.signal.stft(s1, fs=8000, nperseg=nf, noverlap=nf - h)
    _, _, S2 = scipy.signal.stft(s2, fs=8000, nperseg=nf, noverlap=nf - h)
    p1, p2 = np.abs(S1) ** 2, np.abs(S2) ** 2; tot = p1 + p2 + 1e-8
    _, y1 = scipy.signal.istft(p1 / tot * X, fs=8000, nperseg=nf, noverlap=nf - h)
    _, y2 = scipy.signal.istft(p2 / tot * X, fs=8000, nperseg=nf, noverlap=nf - h)
    return [resample(y1[:T], 8000, 16000)[: len(x16)], resample(y2[:T], 8000, 16000)[: len(x16)]]

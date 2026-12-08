"""Shared paths, audio I/O and console helpers (CPU only)."""
import os, sys, time, json
import numpy as np
import soundfile as sf
import scipy.signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
OUT = os.path.join(ROOT, "outputs")
SR = 16000

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")      # Windows: torch + ctranslate2 both ship OpenMP


def set_threads():
    import torch
    n = max(1, min(os.cpu_count() or 4, 8))
    torch.set_num_threads(n)
    return n


def read_wav(path, sr=SR):
    x, s = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if s != sr:
        g = np.gcd(s, sr)
        x = scipy.signal.resample_poly(x, sr // g, s // g).astype(np.float32)
    return x


def write_wav(path, x, sr=SR):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = np.asarray(x, np.float32)
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak > 0.99:
        x = x * (0.99 / peak)
    sf.write(path, x, sr, subtype="PCM_16")


def resample(x, a, b):
    if a == b:
        return np.asarray(x, np.float32)
    g = np.gcd(a, b)
    return scipy.signal.resample_poly(x, b // g, a // g).astype(np.float32)


def load_meta():
    return json.load(open(os.path.join(DATA, "metadata.json"), encoding="utf-8"))


class Step:
    """`with Step("Enhancing enh_01"):` prints a timed progress line."""
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        self.t = time.time(); print(f"  -> {self.msg} ...", flush=True); return self

    def __exit__(self, et, ev, tb):
        if et is None:
            print(f"     done in {time.time() - self.t:.1f} s", flush=True)
        return False


def banner(text):
    line = "=" * 70
    print(f"\n{line}\n  {text}\n{line}", flush=True)

"""
Public-data pipelines (all 16 kHz).

Speech : LibriSpeech (OpenSLR-12)  - train-clean-100 for training, dev-clean for validation, test-clean for test
         VoiceBank-DEMAND (Valentini et al.) - paired noisy/clean, standard SE benchmark
Noise  : DEMAND (17 environments) and ESC-50 (2000 environmental clips)
         Held out from training and used only for testing: DEMAND {TBUS, PCAFETER, DLIVING, OOFFICE, SPSQUARE}
         (the same five environment types used by the VoiceBank-DEMAND test set) and ESC-50 fold 5.

Separation mixtures are generated Libri2Mix-style (two different LibriSpeech speakers, 'min' mode, random
relative level 0-5 dB). Multi-noise mixtures stack k=1..4 simultaneous noises at 0-10 dB SNR (the ClearParty
"compound noise" condition).
"""
import os, glob, json, random, zipfile, tarfile
import numpy as np
import soundfile as sf
import scipy.signal
import torch
from torch.utils.data import Dataset
from .common import WORK, SR

DATA = os.path.join(WORK, "data")
HELD_OUT_DEMAND = ["TBUS", "PCAFETER", "DLIVING", "OOFFICE", "SPSQUARE"]
ESC_TEST_FOLD = 5


def resample(x, sr_in, sr_out=SR):
    if sr_in == sr_out:
        return x.astype(np.float32)
    g = np.gcd(int(sr_in), int(sr_out))
    return scipy.signal.resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def read_mono(path, sr=SR):
    x, s = sf.read(path, dtype="float32", always_2d=True)
    return resample(x.mean(1), s, sr)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


# ------------------------------------------------------------------ indexes
def _cached_index(name, builder):
    p = os.path.join(DATA, f"index_{name}.json")
    if os.path.exists(p):
        return json.load(open(p))
    idx = builder()
    json.dump(idx, open(p, "w"))
    return idx


def librispeech_index(subset):
    def build():
        files = sorted(glob.glob(os.path.join(DATA, "librispeech", "LibriSpeech", subset, "*", "*", "*.flac")))
        out = []
        for f in files:
            i = sf.info(f)
            out.append({"path": f, "spk": os.path.basename(f).split("-")[0], "dur": i.frames / i.samplerate})
        return out
    return _cached_index(f"libri_{subset}", build)


def noise_index():
    """{'train': [paths], 'test': [paths]} of 16 kHz noise files (DEMAND wavs, ESC-50 clips)."""
    def build():
        tr, te = [], []
        for f in sorted(glob.glob(os.path.join(DATA, "noise", "demand", "*", "*.wav"))):
            env = os.path.basename(os.path.dirname(f))
            (te if env in HELD_OUT_DEMAND else tr).append(f)
        for f in sorted(glob.glob(os.path.join(DATA, "noise", "esc50", "*", "audio", "*.wav"))):
            fold = int(os.path.basename(f).split("-")[0])
            (te if fold == ESC_TEST_FOLD else tr).append(f)
        return {"train": tr, "test": te}
    return _cached_index("noise", build)


# ------------------------------------------------------------------ separation
def make_ss_mixture(a, b, rng, db_range=(0.0, 5.0)):
    """two 1-D arrays of equal length -> (mix, s1, s2); relative level difference in dB; mixture peak < 0.95"""
    a = a / rms(a); b = b / rms(b)
    d = rng.uniform(*db_range) * rng.choice([-1, 1])
    a = a * 10 ** (d / 40); b = b * 10 ** (-d / 40)
    mix = a + b
    g = rng.uniform(0.05, 0.5) / (np.abs(mix).max() + 1e-8)
    return (mix * g).astype(np.float32), (a * g).astype(np.float32), (b * g).astype(np.float32)


class SSTrain(Dataset):
    """On-the-fly Libri2Mix-style mixing; `length` virtual samples per epoch."""
    def __init__(self, subset="train-clean-100", seconds=4.0, length=20000, seed=0):
        self.idx = [e for e in librispeech_index(subset) if e["dur"] >= seconds]
        self.by_spk = {}
        for e in self.idx:
            self.by_spk.setdefault(e["spk"], []).append(e)
        self.spks = sorted(self.by_spk)
        self.n, self.len, self.seed = int(seconds * SR), length, seed

    def __len__(self):
        return self.len

    def _crop(self, e, rng):
        info = sf.info(e["path"]); st = rng.randint(0, info.frames - int(self.n * info.samplerate / SR))
        x, s = sf.read(e["path"], start=st, frames=int(self.n * info.samplerate / SR), dtype="float32")
        return resample(x, s)[: self.n]

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1_000_003 + i + random.randrange(10 ** 9))
        s1, s2 = rng.sample(self.spks, 2)
        a, b = self._crop(rng.choice(self.by_spk[s1]), rng), self._crop(rng.choice(self.by_spk[s2]), rng)
        m, x1, x2 = make_ss_mixture(a, b, np.random.RandomState(rng.randrange(2 ** 31)))
        return torch.from_numpy(m), torch.from_numpy(np.stack([x1, x2]))


def build_ss_testset(n=300, subset="test-clean", max_seconds=10.0, seed=1234, out_name="ss_test"):
    """Fixed, reproducible mixtures written to disk (shared by every system we evaluate)."""
    out = os.path.join(DATA, out_name); os.makedirs(out, exist_ok=True)
    meta = os.path.join(out, "meta.json")
    if os.path.exists(meta):
        return json.load(open(meta))
    idx = librispeech_index(subset); rng = random.Random(seed); nprng = np.random.RandomState(seed)
    by = {}
    for e in idx: by.setdefault(e["spk"], []).append(e)
    spks = sorted(by); items = []
    for k in range(n):
        s1, s2 = rng.sample(spks, 2); e1, e2 = rng.choice(by[s1]), rng.choice(by[s2])
        a, b = read_mono(e1["path"]), read_mono(e2["path"])
        L = min(len(a), len(b), int(max_seconds * SR)); a, b = a[:L], b[:L]          # 'min' mode
        m, x1, x2 = make_ss_mixture(a, b, nprng)
        for tag, x in (("mix", m), ("s1", x1), ("s2", x2)):
            sf.write(os.path.join(out, f"{k:04d}_{tag}.wav"), x, SR, subtype="FLOAT")
        items.append({"id": k, "spk1": s1, "spk2": s2, "f1": os.path.basename(e1["path"]), "f2": os.path.basename(e2["path"]),
                      "seconds": L / SR})
    json.dump(items, open(meta, "w"))
    return items


def load_ss_test(out_name="ss_test"):
    out = os.path.join(DATA, out_name)
    items = json.load(open(os.path.join(out, "meta.json")))
    for it in items:
        k = it["id"]
        yield (sf.read(os.path.join(out, f"{k:04d}_mix.wav"), dtype="float32")[0],
               [sf.read(os.path.join(out, f"{k:04d}_s1.wav"), dtype="float32")[0],
                sf.read(os.path.join(out, f"{k:04d}_s2.wav"), dtype="float32")[0]])


# ------------------------------------------------------------------ enhancement
_NOISE_CACHE = {}
def _noise_clip(path, n, rng):
    x = _NOISE_CACHE.get(path)
    if x is None:
        x = read_mono(path)
        if len(_NOISE_CACHE) < 400:
            _NOISE_CACHE[path] = x
    if len(x) < n:
        x = np.tile(x, int(np.ceil(n / len(x))))
    st = rng.randint(0, len(x) - n)
    return x[st: st + n]


def make_multinoise(clean, noise_paths, k, snr_db, rng):
    """k simultaneous noises (equal-ish power, +-3 dB jitter) mixed to the requested overall SNR."""
    n = len(clean)
    ns = np.zeros(n, np.float32)
    for p in rng.sample(noise_paths, k):
        c = _noise_clip(p, n, rng)
        ns += c / rms(c) * 10 ** (rng.uniform(-3, 3) / 20)
    ns = ns / rms(ns) * rms(clean) / (10 ** (snr_db / 20))
    noisy = clean + ns
    g = rng.uniform(0.1, 0.9) / (np.abs(noisy).max() + 1e-8)
    return (noisy * g).astype(np.float32), (clean * g).astype(np.float32)


class SETrain(Dataset):
    """Clean speech (LibriSpeech + VoiceBank clean) + 1-4 stacked noises from the training noise bank.
    With prob `p_vb` a paired VoiceBank-DEMAND (noisy, clean) example is returned instead."""
    def __init__(self, seconds=4.0, length=20000, snr=(0.0, 10.0), p_vb=0.25, p_tele=0.2, seed=0):
        self.libri = [e for e in librispeech_index("train-clean-100") if e["dur"] >= seconds]
        self.noise = noise_index()["train"]
        vb_c = sorted(glob.glob(os.path.join(DATA, "vbdmd", "clean_trainset_28spk_wav", "*.wav")))
        self.vb = [(f.replace("clean_trainset", "noisy_trainset"), f) for f in vb_c]
        self.vb = [(n, c) for n, c in self.vb if os.path.exists(n)]
        self.n, self.len, self.snr, self.p_vb, self.p_tele, self.seed = int(seconds * SR), length, snr, p_vb, p_tele, seed

    def __len__(self):
        return self.len

    def _fix(self, x):
        if len(x) < self.n:
            x = np.pad(x, (0, self.n - len(x)), mode="wrap")
        return x

    def __getitem__(self, i):
        rng = random.Random(self.seed * 7919 + i + random.randrange(10 ** 9))
        if self.vb and rng.random() < self.p_vb:
            nf, cf = rng.choice(self.vb)
            noisy, clean = read_mono(nf), read_mono(cf)
            L = min(len(noisy), len(clean)); noisy, clean = noisy[:L], clean[:L]
            if L > self.n:
                st = rng.randint(0, L - self.n); noisy, clean = noisy[st:st + self.n], clean[st:st + self.n]
            noisy, clean = self._fix(noisy), self._fix(clean)
        else:
            e = rng.choice(self.libri)
            info = sf.info(e["path"]); fr = int(self.n * info.samplerate / SR)
            st = rng.randint(0, info.frames - fr)
            x, s = sf.read(e["path"], start=st, frames=fr, dtype="float32")
            clean = resample(x, s)[: self.n]; clean = clean / rms(clean) * rng.uniform(0.03, 0.15)
            k = rng.choices([1, 2, 3, 4], weights=[1, 2, 3, 3])[0]
            noisy, clean = make_multinoise(clean, self.noise, k, rng.uniform(*self.snr), rng)
        if rng.random() < self.p_tele:                         # telephony band-limit (8 kHz) robustness
            lo = lambda z: resample(resample(z, SR, 8000), 8000, SR)[: len(z)]
            noisy, clean = lo(noisy), lo(clean)
            noisy = np.pad(noisy, (0, self.n - len(noisy))) if len(noisy) < self.n else noisy
            clean = np.pad(clean, (0, self.n - len(clean))) if len(clean) < self.n else clean
        return torch.from_numpy(noisy[: self.n].copy()), torch.from_numpy(clean[: self.n].copy())


def build_se_multinoise_test(n=300, seed=4321, out_name="se_multinoise_test"):
    """300 fixed test items: LibriSpeech test-clean speech + 3-4 simultaneous HELD-OUT noises at SNR {0,2.5,5,7.5,10}."""
    out = os.path.join(DATA, out_name); os.makedirs(out, exist_ok=True)
    meta = os.path.join(out, "meta.json")
    if os.path.exists(meta):
        return json.load(open(meta))
    idx = librispeech_index("test-clean"); noise = noise_index()["test"]
    rng = random.Random(seed); items = []
    for k in range(n):
        e = rng.choice(idx); clean = read_mono(e["path"])[: int(8 * SR)]
        clean = clean / rms(clean) * 0.08
        nk = rng.choice([3, 4]); snr = rng.choice([0.0, 2.5, 5.0, 7.5, 10.0])
        noisy, clean = make_multinoise(clean, noise, nk, snr, rng)
        sf.write(os.path.join(out, f"{k:04d}_noisy.wav"), noisy, SR, subtype="FLOAT")
        sf.write(os.path.join(out, f"{k:04d}_clean.wav"), clean, SR, subtype="FLOAT")
        items.append({"id": k, "n_noises": nk, "snr_db": snr, "file": os.path.basename(e["path"])})
    json.dump(items, open(meta, "w"))
    return items


def load_se_pairs(kind):
    """yields (noisy, clean, meta) for kind in {'multinoise','vbdmd'}"""
    if kind == "multinoise":
        out = os.path.join(DATA, "se_multinoise_test")
        for it in json.load(open(os.path.join(out, "meta.json"))):
            k = it["id"]
            yield (sf.read(os.path.join(out, f"{k:04d}_noisy.wav"), dtype="float32")[0],
                   sf.read(os.path.join(out, f"{k:04d}_clean.wav"), dtype="float32")[0], it)
    elif kind == "vbdmd":
        for cf in sorted(glob.glob(os.path.join(DATA, "vbdmd", "clean_testset_wav", "*.wav"))):
            nf = cf.replace("clean_testset", "noisy_testset")
            yield read_mono(nf), read_mono(cf), {"file": os.path.basename(cf)}


# ------------------------------------------------------------------ small validation sets (dev-clean; used only for monitoring)
def build_ss_val(n=48, seconds=8.0):
    return build_ss_testset(n=n, subset="dev-clean", max_seconds=seconds, seed=99, out_name="ss_val")


def load_ss_val():
    yield from load_ss_test("ss_val")


def build_se_val(n=60, seed=77):
    """dev-clean speech + 1-4 noises from the TRAINING noise bank (in-distribution monitor set)."""
    out = os.path.join(DATA, "se_val"); os.makedirs(out, exist_ok=True)
    meta = os.path.join(out, "meta.json")
    if os.path.exists(meta):
        return json.load(open(meta))
    idx = librispeech_index("dev-clean"); noise = noise_index()["train"]
    rng = random.Random(seed); items = []
    for k in range(n):
        e = rng.choice(idx); clean = read_mono(e["path"])[: int(6 * SR)]; clean = clean / rms(clean) * 0.08
        nk = rng.choice([1, 2, 3, 4]); snr = rng.choice([0.0, 2.5, 5.0, 7.5, 10.0])
        noisy, clean = make_multinoise(clean, noise, nk, snr, rng)
        sf.write(os.path.join(out, f"{k:04d}_noisy.wav"), noisy, SR, subtype="FLOAT")
        sf.write(os.path.join(out, f"{k:04d}_clean.wav"), clean, SR, subtype="FLOAT")
        items.append({"id": k, "n_noises": nk, "snr_db": snr})
    json.dump(items, open(meta, "w"))
    return items


def load_se_val():
    out = os.path.join(DATA, "se_val")
    for it in json.load(open(os.path.join(out, "meta.json"))):
        k = it["id"]
        yield (sf.read(os.path.join(out, f"{k:04d}_noisy.wav"), dtype="float32")[0],
               sf.read(os.path.join(out, f"{k:04d}_clean.wav"), dtype="float32")[0], it)

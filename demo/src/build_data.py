"""
Builds the 10 demo input files from PUBLIC corpora (run once by the author; NOT needed to run the demo).

  Speech : LibriSpeech test-clean (CC BY 4.0, Panayotov et al., ICASSP 2015) - real read English speech,
           speakers never seen in training, with exact reference transcripts (used for WER).
  Noise  : DEMAND (CC BY 4.0, Thiemann et al., 2013) environments TBUS, PCAFETER, SPSQUARE, DLIVING, OOFFICE
           and ESC-50 fold 5 (CC BY-NC 3.0, Piczak 2015) environmental events.
           None of these noise recordings were used to train the shipped models.

Task 1 (enhancement): 5 files, one speaker each, 1-2 min of concatenated utterances (0.25 s gaps)
    enh_01..03  single noise  (bus / cafeteria / public square)        overall SNR 5 dB
    enh_04..05  multi-noise   (3 and 4 simultaneous noise sources)     overall SNR 5 dB
Task 2 (separation): 5 files, two different speakers fully overlapping for 1-2 min
    (3 female/male pairs, 2 same-gender pairs), relative level within +-2.5 dB.

Usage:  python src/build_data.py --librispeech <...>/LibriSpeech/test-clean --demand <...>/demand --esc <...>/ESC-50-master/audio
"""
import os, glob, json, random, argparse
import numpy as np
import soundfile as sf
import scipy.signal

SR = 16000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR); x = scipy.signal.resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def speaker_track(ls_root, spk, min_s=80.0, max_s=115.0, gap=0.25):
    """concatenate consecutive utterances of one speaker (chapter order) -> (audio, transcript, utt ids)"""
    parts, words, ids = [], [], []
    for ch in sorted(os.listdir(os.path.join(ls_root, spk))):
        d = os.path.join(ls_root, spk, ch)
        trans = dict(l.strip().split(" ", 1) for l in open(os.path.join(d, f"{spk}-{ch}.trans.txt")))
        for uid in sorted(trans):
            x = read(os.path.join(d, uid + ".flac"))
            if (sum(len(p) for p in parts) + len(x)) / SR > max_s:
                break
            parts += [x, np.zeros(int(gap * SR), np.float32)]; words.append(trans[uid]); ids.append(uid)
            if sum(len(p) for p in parts) / SR >= min_s:
                break
        if sum(len(p) for p in parts) / SR >= min_s:
            break
    y = np.concatenate(parts)
    return y / rms(y) * 0.05, " ".join(words), ids


def demand(dem_root, env, ch_index):
    fs = sorted(glob.glob(os.path.join(dem_root, env, "*.wav")))
    return read(fs[ch_index % len(fs)]), os.path.basename(fs[ch_index % len(fs)])


def esc_events(esc_root, n, rng):
    """non-stationary event track: random fold-5 ESC-50 clips dropped at random times"""
    fs = sorted(glob.glob(os.path.join(esc_root, "5-*.wav")))
    out = np.zeros(n, np.float32); used = []
    t = int(rng.uniform(0.5, 2.0) * SR)
    while t < n:
        f = rng.choice(fs); c = read(f); c = c / (rms(c) + 1e-8) * rng.uniform(0.5, 1.5)
        L = min(len(c), n - t); out[t:t + L] += c[:L]; used.append(os.path.basename(f))
        t += L + int(rng.uniform(1.0, 4.0) * SR)
    return out, used


def crop(x, n, rng):
    if len(x) < n:
        x = np.tile(x, int(np.ceil(n / len(x))))
    s = rng.randint(0, len(x) - n)
    return x[s:s + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--librispeech", required=True); ap.add_argument("--demand", required=True); ap.add_argument("--esc", required=True)
    ap.add_argument("--snr", type=float, default=5.0); ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    gender = {}
    for l in open(os.path.join(os.path.dirname(a.librispeech.rstrip("/")), "SPEAKERS.TXT")):
        if l.startswith(";"): continue
        f = [x.strip() for x in l.split("|")]
        if len(f) >= 3 and f[2] == "test-clean": gender[f[0]] = f[1]
    spks = sorted(os.listdir(a.librispeech)); rng.shuffle(spks)
    fem = [s for s in spks if gender.get(s) == "F"]; mal = [s for s in spks if gender.get(s) == "M"]
    meta = {"source": "LibriSpeech test-clean + DEMAND + ESC-50 (fold 5)", "sample_rate": SR, "snr_db": a.snr, "enhancement": [], "separation": []}

    # ---------------- Task 1: enhancement
    od = os.path.join(ROOT, "data", "enhancement"); os.makedirs(od, exist_ok=True)
    enh_spk = [fem.pop(), mal.pop(), fem.pop(), mal.pop(), fem.pop()]
    plan = [("single", [("DEMAND", "TBUS", 1)]), ("single", [("DEMAND", "PCAFETER", 2)]), ("single", [("DEMAND", "SPSQUARE", 3)]),
            ("multi", [("DEMAND", "DLIVING", 4), ("DEMAND", "OOFFICE", 5), ("ESC50", "events", 0)]),
            ("multi", [("DEMAND", "TBUS", 6), ("DEMAND", "PCAFETER", 7), ("DEMAND", "SPSQUARE", 8), ("ESC50", "events", 0)])]
    for k, (spk, (cond, srcs)) in enumerate(zip(enh_spk, plan), 1):
        clean, text, ids = speaker_track(a.librispeech, spk)
        n = len(clean); noise = np.zeros(n, np.float32); desc = []
        for kind, env, ch in srcs:
            if kind == "DEMAND":
                x, fn = demand(a.demand, env, ch); c = crop(x, n, rng); desc.append(f"DEMAND/{env}/{fn}")
            else:
                c, used = esc_events(a.esc, n, rng); desc.append(f"ESC-50 fold-5 events ({len(used)} clips)")
            noise += c / rms(c) * 10 ** (rng.uniform(-2, 2) / 20)
        noise = noise / rms(noise) * rms(clean) / 10 ** (a.snr / 20)
        noisy = clean + noise; g = 0.9 / max(np.abs(noisy).max(), 1e-6) if np.abs(noisy).max() > 0.9 else 1.0
        name = f"enh_{k:02d}_{cond}"
        sf.write(os.path.join(od, f"{name}.wav"), noisy * g, SR, subtype="PCM_16")
        os.makedirs(os.path.join(od, "reference"), exist_ok=True)
        sf.write(os.path.join(od, "reference", f"{name}_clean.wav"), clean * g, SR, subtype="PCM_16")
        meta["enhancement"].append({"file": f"{name}.wav", "condition": cond, "n_noises": len(srcs), "noises": desc, "snr_db": a.snr,
                                    "speaker": spk, "gender": gender.get(spk), "seconds": round(n / SR, 1), "utterances": ids, "reference_text": text})
        print(name, round(n / SR, 1), "s", cond, desc)

    # ---------------- Task 2: separation
    od = os.path.join(ROOT, "data", "separation"); os.makedirs(os.path.join(od, "reference"), exist_ok=True)
    pairs = [(fem.pop(), mal.pop()), (mal.pop(), fem.pop()), (fem.pop(), mal.pop()), (fem.pop(), fem.pop()), (mal.pop(), mal.pop())]
    for k, (s1, s2) in enumerate(pairs, 1):
        a1, t1, i1 = speaker_track(a.librispeech, s1); a2, t2, i2 = speaker_track(a.librispeech, s2)
        n = max(len(a1), len(a2)); a1 = np.pad(a1, (0, n - len(a1))); a2 = np.pad(a2, (0, n - len(a2)))
        d = rng.uniform(-2.5, 2.5); a1 *= 10 ** (d / 40); a2 *= 10 ** (-d / 40)
        mix = a1 + a2; g = 0.9 / np.abs(mix).max()
        name = f"sep_{k:02d}"
        sf.write(os.path.join(od, f"{name}_mixture.wav"), mix * g, SR, subtype="PCM_16")
        sf.write(os.path.join(od, "reference", f"{name}_speaker1.wav"), a1 * g, SR, subtype="PCM_16")
        sf.write(os.path.join(od, "reference", f"{name}_speaker2.wav"), a2 * g, SR, subtype="PCM_16")
        meta["separation"].append({"file": f"{name}_mixture.wav", "speaker1": s1, "speaker2": s2,
                                   "genders": f"{gender.get(s1)}+{gender.get(s2)}", "relative_level_db": round(2 * d / 2, 2),
                                   "seconds": round(n / SR, 1), "reference_text_speaker1": t1, "reference_text_speaker2": t2,
                                   "utterances_speaker1": i1, "utterances_speaker2": i2})
        print(name, round(n / SR, 1), "s", gender.get(s1), gender.get(s2))
    json.dump(meta, open(os.path.join(ROOT, "data", "metadata.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

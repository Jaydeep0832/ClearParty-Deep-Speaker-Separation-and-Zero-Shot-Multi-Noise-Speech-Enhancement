"""Evaluate speech-enhancement systems.
   python -m finetune.eval_se --system noisy|pretrained|v1|adapter:<path> --set vbdmd|multinoise|repo25"""
import os, sys, json, time, argparse, glob
import numpy as np, torch
import pandas as pd
import soundfile as sf
from . import data, metrics as M
from .common import SR, WORK
from .baselines import _rs

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_system(name, device="cuda"):
    if name == "noisy":
        return lambda x: x
    if name == "v1":
        from .baselines import V1Denoiser
        d = V1Denoiser(device); return lambda x: d(x)
    if name == "pretrained":
        from .variants import build_se_variant
        m = build_se_variant(0, refiner=False, pretrained=True, device=device).eval()
    elif name.startswith("adapter:"):
        from .variants import load_adapter
        m, _ = load_adapter(name.split(":", 1)[1], "se", device)
    else:
        raise ValueError(name)

    @torch.no_grad()
    def run(x):
        if len(x) > 6 * SR:                                        # >6 s: 6 s windows, 25% overlap discarded (GPU is shared)
            return _long(m, x, device, win=6 * SR)
        return m(torch.from_numpy(x)[None].to(device))[0].float().cpu().numpy()
    return run


def _long(m, x, device, win=10 * SR):
    stride = int(win * 0.75); give = (win - stride) // 2
    out = np.zeros_like(x); cur = 0; t = len(x)
    while cur + win <= t:
        y = m(torch.from_numpy(x[cur:cur + win])[None].to(device))[0].float().cpu().numpy()
        if cur == 0: out[:win - give] = y[:-give]
        else: out[cur + give:cur + win - give] = y[give:-give]
        cur += stride
    if cur < t:
        s = max(cur - give, 0); y = m(torch.from_numpy(x[s:])[None].to(device))[0].float().cpu().numpy()
        out[cur:] = y[cur - s:]
    return out


def load_set(which):
    if which == "repo25":                                           # the project's original 8 kHz stress tests (up-sampled)
        d = os.path.join(REPO, "speech_enhancement/results/25_tests_mossformer_enhancement/audio")
        man = pd.read_csv(os.path.join(REPO, "speech_enhancement/results/25_tests_mossformer_enhancement/master_benchmark_25_tests_mossformer.csv"))
        for _, q in man.iterrows():
            t, k = int(q.test_id), int(q.noise_count)
            noisy = sf.read(f"{d}/test_{t:02d}_mixture_{k}noises.wav", dtype="float32")[0]
            clean = sf.read(f"{d}/test_{t:02d}_clean.wav", dtype="float32")[0]
            yield _rs(noisy, 8000, 16000), _rs(clean, 8000, 16000), {"n_noises": k, "snr_db": float(q.target_snr_db)}
    else:
        yield from data.load_se_pairs(which)


def evaluate(system, which, n=None, device="cuda", tag=None, out_dir=None):
    run = get_system(system, device)
    ref, est, noisy, meta = [], [], [], []
    t0 = time.time(); dur = 0
    for k, (nz, cl, mt) in enumerate(load_set(which)):
        if n and k >= n: break
        e = run(nz)
        L = min(len(cl), len(e), len(nz)); ref.append(cl[:L]); est.append(e[:L]); noisy.append(nz[:L]); meta.append(mt); dur += L / SR
    el = time.time() - t0
    is8 = which == "repo25"
    sd = np.array([M.si_sdr(e, r) for e, r in zip(est, ref)]); sd_in = np.array([M.si_sdr(x, r) for x, r in zip(noisy, ref)])
    pw = np.array(M.pesq_many(ref, est, 16000, "wb")); pw_in = np.array(M.pesq_many(ref, noisy, 16000, "wb"))
    r8 = [_rs(r, 16000, 8000) for r in ref]
    pn = np.array(M.pesq_many(r8, [_rs(e, 16000, 8000) for e in est], 8000, "nb"))
    pn_in = np.array(M.pesq_many(r8, [_rs(x, 16000, 8000) for x in noisy], 8000, "nb"))
    st = np.array(M.stoi_many(ref, est, 16000)); st_in = np.array(M.stoi_many(ref, noisy, 16000))
    f = lambda a: [float(np.nanmean(a)), float(np.nanstd(a))]
    res = {"system": system, "set": which, "n": len(ref), "SI-SDR (dB)": f(sd), "SI-SDR input": f(sd_in), "SI-SDR gain (dB)": f(sd - sd_in),
           "PESQ-WB 16k": f(pw), "PESQ-WB input": f(pw_in), "PESQ-NB 8k": f(pn), "PESQ-NB input": f(pn_in),
           "STOI": f(st), "STOI input": f(st_in), "RTF": el / dur, "pct_PESQ-WB>=3.5": float(100 * np.mean(pw >= 3.5))}
    if which in ("multinoise", "repo25"):
        for kk in (3, 4):
            sel = np.array([m.get("n_noises") == kk for m in meta])
            if sel.any(): res[f"PESQ-WB ({kk} noises)"] = float(np.nanmean(pw[sel])); res[f"SI-SDR ({kk} noises)"] = float(sd[sel].mean())
    out_dir = out_dir or os.path.join(REPO, "finetune", "results"); os.makedirs(out_dir, exist_ok=True)
    tag = tag or system.replace(":", "_").replace("/", "_")[-50:]
    json.dump(res, open(os.path.join(out_dir, f"se_{which}_{tag}.json"), "w"), indent=2)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--system", required=True); ap.add_argument("--set", required=True)
    ap.add_argument("--n", type=int, default=None); ap.add_argument("--tag", default=None)
    a = ap.parse_args(); evaluate(a.system, a.set, a.n, tag=a.tag)

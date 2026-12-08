#!/usr/bin/env python3
"""
Supplementary evaluation:
  A. Real Conv-TasNet denoiser checkpoint (architecture reconstructed from the training notebook,
     because speech_enhancement/src/model.py does not match the shipped checkpoint keys).
  B. Overlap-aware analysis of the 167 s conversation (windows where both speakers are active).
  C. End-to-end HTTP test of the FastAPI app (api_server.py).
"""
import os, sys, json, time, subprocess, itertools, warnings
import numpy as np, pandas as pd, soundfile as sf, torch, torch.nn as nn
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "evaluation"))
RES = os.path.join(ROOT, "evaluation", "results")

# reuse metric helpers without re-running the main script
import importlib.util, types
src = open(os.path.join(ROOT, "evaluation", "run_full_evaluation.py")).read()
head = src.split("# ----------------------------------------------------------------------------- setup")[0]
M = types.ModuleType("metrics"); M.__file__ = os.path.join(ROOT, "evaluation", "run_full_evaluation.py"); exec(compile(head, "metrics", "exec"), M.__dict__)
sisdr, pesq_nb, stoi_, rd, err_reduction_pct, pit2 = M.sisdr, M.pesq_nb, M.stoi_, M.rd, M.err_reduction_pct, M.pit2
SR = 8000
import api_server as api
DEV = api.DEVICE
out = {}

# ------------------------------------------------------------------ A. real denoiser
class DWS(nn.Module):
    def __init__(s, c, k, d):
        super().__init__()
        s.net = nn.Sequential(nn.PReLU(), nn.GroupNorm(1, c),
                              nn.Conv1d(c, c, k, dilation=d, padding=(k - 1) * d // 2, groups=c, bias=False),
                              nn.PReLU(), nn.GroupNorm(1, c))
        s.skip_conv = nn.Conv1d(c, 256, 1, bias=False); s.res_conv = nn.Conv1d(c, c, 1, bias=False)
    def forward(s, x):
        y = s.net(x); return s.res_conv(y) + x, s.skip_conv(y)

class NotebookDenoiser(nn.Module):
    """Architecture exactly as defined in speech_enhancement/notebooks/Speech_Enhancement_NOIZEUS.ipynb"""
    def __init__(s):
        super().__init__()
        s.encoder = nn.Sequential(nn.Conv1d(1, 256, 20, stride=10, bias=False), nn.ReLU())
        s.layer_norm = nn.GroupNorm(1, 256); s.bottleneck = nn.Conv1d(256, 256, 1, bias=False)
        s.blocks = nn.ModuleList([DWS(256, 3, 2 ** x) for _ in range(3) for x in range(8)])
        s.output_conv = nn.Conv1d(256, 256, 1, bias=False); s.mask_act = nn.Sigmoid()
        s.decoder = nn.ConvTranspose1d(256, 1, 20, stride=10, bias=False)
    def forward(s, x):
        enc = s.encoder(x.unsqueeze(1)); y = s.bottleneck(s.layer_norm(enc))
        skip = sum(b(y)[1] for b in s.blocks)
        return s.decoder(enc * s.mask_act(s.output_conv(skip))).squeeze(1)[..., :x.shape[-1]]

net = NotebookDenoiser().to(DEV)
ck = torch.load(os.path.join(ROOT, "speech_enhancement", "checkpoints", "denoiser_best.pth"), map_location=DEV, weights_only=False)
r = net.load_state_dict(ck["model_state_dict"], strict=True); net.eval()
print("real denoiser loaded strictly:", r, "| train val SI-SDR in ckpt:", ck["val_sisdr"], "epoch", ck["epoch"])

man = pd.read_csv(os.path.join(ROOT, "speech_enhancement/results/25_tests_mossformer_enhancement/master_benchmark_25_tests_mossformer.csv"))
A = os.path.join(ROOT, "speech_enhancement/results/25_tests_mossformer_enhancement/audio")
rows = []
for _, q in man.iterrows():
    t, k = int(q.test_id), int(q.noise_count)
    clean = rd(f"{A}/test_{t:02d}_clean.wav"); mix = rd(f"{A}/test_{t:02d}_mixture_{k}noises.wav")
    moss = rd(f"{A}/test_{t:02d}_mossformer_enhanced.wav")
    with torch.no_grad():
        raw = net(torch.from_numpy(mix).float()[None].to(DEV))[0].cpu().numpy()
    wien = api.run_gpu_enhancement_core(mix, net)
    row = {"test_id": t, "noise_count": k, "target_snr_db": q.target_snr_db}
    for tag, est in (("in", mix), ("denoiser_raw", raw), ("denoiser_wiener", wien), ("mossformer", moss)):
        row.update({f"{tag}_sisdr": sisdr(est, clean), f"{tag}_pesq": pesq_nb(clean, est), f"{tag}_stoi": stoi_(clean, est),
                    f"{tag}_errred": err_reduction_pct(clean, mix, est)})
    rows.append(row)
E = pd.DataFrame(rows); E.to_csv(f"{RES}/enhancement_25_tests_real_denoiser.csv", index=False)
summ = {}
for tag in ("in", "denoiser_raw", "denoiser_wiener", "mossformer"):
    summ[tag] = {"SI-SDR": E[f"{tag}_sisdr"].mean(), "SI-SDR_gain": (E[f"{tag}_sisdr"] - E.in_sisdr).mean(),
                 "SI-SDR_gain_std": (E[f"{tag}_sisdr"] - E.in_sisdr).std(),
                 "PESQ": E[f"{tag}_pesq"].mean(), "PESQ_gain": (E[f"{tag}_pesq"] - E.in_pesq).mean(),
                 "STOI": E[f"{tag}_stoi"].mean(), "STOI_gain": (E[f"{tag}_stoi"] - E.in_stoi).mean(),
                 "error_energy_reduction_pct": E[f"{tag}_errred"].mean(),
                 "tests_improved_sisdr": int(((E[f"{tag}_sisdr"] - E.in_sisdr) > 0).sum())}
out["real_denoiser_25_tests"] = summ
out["real_denoiser_by_noise_count"] = E.groupby("noise_count")[["in_sisdr", "denoiser_raw_sisdr", "denoiser_wiener_sisdr", "mossformer_sisdr"]].mean().round(2).to_dict()
print(pd.DataFrame(summ).round(3).to_string())

d = os.path.join(ROOT, "speech_enhancement", "samples")
gt, cm = rd(f"{d}/Original Ground Truth Clean Speech.wav"), rd(f"{d}/Corrupted Mixture (Speech + Multiple Simultaneous Noises).wav")
with torch.no_grad():
    raw = net(torch.from_numpy(cm).float()[None].to(DEV))[0].cpu().numpy()
w = api.run_gpu_enhancement_core(cm, net)
out["real_denoiser_bundled_sample"] = {k: {"sisdr": sisdr(v, gt), "pesq": pesq_nb(gt, v), "stoi": stoi_(gt, v)}
                                       for k, v in (("input", cm), ("denoiser_raw", raw), ("denoiser_wiener", w))}
print(json.dumps(out["real_denoiser_bundled_sample"], indent=1))

# ------------------------------------------------------------------ B. overlap-aware conversation analysis
conv = os.path.join(ROOT, "audio", "conversational_3min")
mix = rd(f"{conv}/conversational_mixed_speakers_3min.wav")
rd_, rz_ = rd(f"{conv}/speaker1_david_reference_3min.wav"), rd(f"{conv}/speaker2_zira_reference_3min.wav")
n = min(len(mix), len(rd_), len(rz_)); mix, rd_, rz_ = mix[:n], rd_[:n], rz_[:n]
sep = api.get_separation_model()
e1, e2 = api.run_gpu_separation_core(mix, sep)
W = 4 * SR; cats = {"both_active": [], "single_active": []}
eps = 1e-8
for s in range(0, n - W + 1, W):
    sl = slice(s, s + W)
    pd_, pz_ = np.mean(rd_[sl] ** 2), np.mean(rz_[sl] ** 2)
    ref_pow = max(np.mean(rd_ ** 2), np.mean(rz_ ** 2))
    if pd_ < 0.01 * ref_pow and pz_ < 0.01 * ref_pow:
        continue
    refs = [rd_[sl], rz_[sl]]; ests = [e1[sl], e2[sl]]
    sc, _ = pit2(ests, refs, sisdr)
    base = float(np.mean([sisdr(mix[sl], r) for r in refs]))
    both = min(pd_, pz_) > 0.05 * max(pd_, pz_) and min(pd_, pz_) > 0.01 * ref_pow
    cats["both_active" if both else "single_active"].append({"sisdr": sc, "sisdri": sc - base,
                                                            "stoi": float(np.mean([stoi_(refs[p], ests[i]) for i, p in enumerate(pit2(ests, refs, sisdr)[1])]))})
out["conversation_overlap_aware"] = {k: {"n_windows_4s": len(v),
                                         "sisdr_mean": float(np.mean([x["sisdr"] for x in v])) if v else None,
                                         "sisdri_mean": float(np.mean([x["sisdri"] for x in v])) if v else None,
                                         "stoi_mean": float(np.mean([x["stoi"] for x in v])) if v else None}
                                     for k, v in cats.items()}
print(json.dumps(out["conversation_overlap_aware"], indent=1))

# ------------------------------------------------------------------ C. HTTP end-to-end test
port = 7861
env = dict(os.environ)
srv = subprocess.Popen([sys.executable, os.path.join(ROOT, "api_server.py"), "--port", str(port)], cwd=ROOT,
                       stdout=open(os.path.join(RES, "_server.log"), "w"), stderr=subprocess.STDOUT)
def curl(*a):
    p = subprocess.run(["curl", "-s", "-m", "300", *a], capture_output=True, text=True)
    try: return json.loads(p.stdout)
    except Exception: return {"raw": p.stdout[:300], "err": p.stderr[:200]}
api_res = {}
try:
    for _ in range(90):
        time.sleep(1)
        if srv.poll() is not None: break
        r = subprocess.run(["curl", "-s", "-m", "2", f"http://127.0.0.1:{port}/api/system-status"], capture_output=True, text=True)
        if r.stdout.startswith("{"): break
    base = f"http://127.0.0.1:{port}"
    api_res["system_status"] = curl(f"{base}/api/system-status")
    samples = curl(f"{base}/api/samples"); api_res["n_samples"] = len(samples) if isinstance(samples, list) else samples
    sep_id = next(s["id"] for s in samples if s["type"] == "SEPARATION"); enh_id = next(s["id"] for s in samples if s["type"] == "ENHANCEMENT")
    def slim(r):
        keep = {k: r.get(k) for k in ("task_executed", "duration_seconds", "latency", "asr_error", "detail", "raw", "err")}
        keep["classifier"] = (r.get("classification") or {}).get("task")
        keep["n_dialogue_events"] = len(r.get("dialogue", [])) if isinstance(r, dict) else None
        keep["output_keys"] = list((r.get("outputs") or {}).keys()); return keep
    api_res["process_sep_mode_SEPARATION_noASR"] = slim(curl("-F", f"sample_id={sep_id}", "-F", "mode=SEPARATION", "-F", "enable_asr=false", f"{base}/api/process"))
    api_res["process_enh_mode_ENHANCEMENT_noASR"] = slim(curl("-F", f"sample_id={enh_id}", "-F", "mode=ENHANCEMENT", "-F", "enable_asr=false", f"{base}/api/process"))
    api_res["process_enh_AUTO_noASR"] = slim(curl("-F", f"sample_id={enh_id}", "-F", "mode=AUTO", "-F", "enable_asr=false", f"{base}/api/process"))
    api_res["process_sep_with_ASR"] = slim(curl("-F", f"sample_id={sep_id}", "-F", "mode=SEPARATION", "-F", "enable_asr=true", f"{base}/api/process"))
    up = os.path.join(ROOT, "audio/conversational_3min/conversational_mixed_speakers_3min.wav")
    api_res["upload_3min_SEPARATION_noASR"] = slim(curl("-F", f"file=@{up}", "-F", "mode=SEPARATION", "-F", "enable_asr=false", f"{base}/api/process"))
    api_res["frontend_root_http"] = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", f"{base}/"], capture_output=True, text=True).stdout
finally:
    srv.terminate()
out["api_end_to_end"] = api_res
print(json.dumps(api_res, indent=1, default=str))

def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o
json.dump(clean(out), open(f"{RES}/supplementary.json", "w"), indent=2)
print("done")

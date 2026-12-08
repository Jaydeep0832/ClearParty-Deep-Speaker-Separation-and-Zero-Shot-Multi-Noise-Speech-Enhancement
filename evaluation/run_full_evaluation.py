#!/usr/bin/env python3
"""
ClearParty full evaluation harness.

Runs the repository's own inference code (api_server.py cores, long_audio_engine.py,
task_classifier.py, transcribe_engine.py) on the audio that ships with the repo and
reports objective metrics for both tasks.

    python evaluation/run_full_evaluation.py            # writes evaluation/results/

Metrics: SI-SDR / SI-SDRi (zero-mean, permutation-invariant for 2 speakers),
PESQ (narrow-band, 8 kHz), STOI, error-energy reduction ("noise attenuation" as
defined in tools/run_mossformer_25_tests.py), word error rate (Whisper).
"""
import os, sys, re, json, time, itertools, warnings
import numpy as np
import pandas as pd
import soundfile as sf
import scipy.signal
import torch

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "evaluation", "results")
os.makedirs(RES, exist_ok=True)

from pesq import pesq as _pesq
from pystoi import stoi as _stoi

SR = 8000
SEP_DIR = os.path.join(ROOT, "speaker_separation")
ENH_DIR = os.path.join(ROOT, "speech_enhancement")
SAMPLES = os.path.join(SEP_DIR, "samples")
BENCH = os.path.join(ENH_DIR, "results", "25_tests_mossformer_enhancement")
CONV = os.path.join(ROOT, "audio", "conversational_3min")


# ----------------------------------------------------------------------------- metrics
def rd(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == SR, f"{path}: expected {SR} Hz, got {sr}"
    return x


def align(*xs):
    n = min(len(x) for x in xs)
    return [np.asarray(x[:n], dtype=np.float64) for x in xs]


def sisdr(est, ref, eps=1e-8):
    est, ref = align(est, ref)
    est = est - est.mean(); ref = ref - ref.mean()
    t = (est @ ref) / (ref @ ref + eps) * ref
    return float(10 * np.log10((t @ t) / (((est - t) @ (est - t)) + eps) + eps))


def pesq_nb(ref, est):
    ref, est = align(ref, est)
    try:
        return float(_pesq(SR, ref, est, "nb"))
    except Exception:
        return float("nan")


def stoi_(ref, est):
    ref, est = align(ref, est)
    return float(_stoi(ref, est, SR, extended=False))


def err_reduction_pct(clean, mix, est):
    clean, mix, est = align(clean, mix, est)
    r = 1.0 - np.sum((est - clean) ** 2) / (np.sum((mix - clean) ** 2) + 1e-8)
    return float(100 * max(0.0, min(1.0, r)))


def pit2(ests, refs, fn):
    """best-permutation mean of fn(est_i, ref_p(i)) for two sources; returns (score, perm)"""
    best = None
    for perm in itertools.permutations(range(2)):
        s = np.mean([fn(ests[i], refs[p]) for i, p in enumerate(perm)])
        if best is None or s > best[0]:
            best = (float(s), perm)
    return best


def sep_metrics(mix, ests, refs, do_pesq=True):
    """Mixture baseline and separated-output metrics with a single shared permutation."""
    _, perm = pit2(ests, refs, sisdr)
    out = {}
    base = {k: np.mean([f(refs[p], mix) for p in range(2)]) for k, f in
            (("sisdr", lambda r, e: sisdr(e, r)), ("stoi", stoi_))}
    out["mix_sisdr"] = float(base["sisdr"]); out["mix_stoi"] = float(base["stoi"])
    out["sisdr"] = float(np.mean([sisdr(ests[i], refs[p]) for i, p in enumerate(perm)]))
    out["stoi"] = float(np.mean([stoi_(refs[p], ests[i]) for i, p in enumerate(perm)]))
    out["sisdri"] = out["sisdr"] - out["mix_sisdr"]
    if do_pesq:
        out["mix_pesq"] = float(np.mean([pesq_nb(refs[p], mix) for p in range(2)]))
        out["pesq"] = float(np.mean([pesq_nb(refs[p], ests[i]) for i, p in enumerate(perm)]))
    out["perm"] = list(perm)
    return out


# ----------------------------------------------------------------------------- WER
def norm_words(t):
    return re.sub(r"[^a-z0-9' ]+", " ", t.lower().replace("-", " ")).split()


def wer(ref, hyp):
    r, h = norm_words(ref), norm_words(hyp)
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return float(d[len(h)] / max(1, len(r)))


def load_truth_srt():
    import srt
    subs = list(srt.parse(open(os.path.join(CONV, "conversation_ground_truth_3min.srt"), encoding="utf-8").read()))
    by = {"David": [], "Zira": []}
    for s in subs:
        m = re.match(r"\[(\w+)\]:\s*(.*)", s.content, re.S)
        by[m.group(1)].append(m.group(2))
    return {k: " ".join(v) for k, v in by.items()}


# ----------------------------------------------------------------------------- setup
import api_server as api  # noqa: E402  (adds model dirs to sys.path)
from task_classifier import classify_audio_task  # noqa: E402

DEV = api.DEVICE
R = {"device": str(DEV), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
     "torch": torch.__version__}
print(f"Device: {DEV} ({R['gpu']})")


def load_strict(model, path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    sd = ck.get("model_state_dict", ck)
    res = model.load_state_dict(sd, strict=False)
    info = {"missing_keys": len(res.missing_keys), "unexpected_keys": len(res.unexpected_keys),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "epoch": ck.get("epoch") if isinstance(ck, dict) else None,
            "val_sisdr": ck.get("val_sisdr") if isinstance(ck, dict) else None,
            "ckpt_top_keys": [k for k in ck.keys()][:8] if isinstance(ck, dict) else None}
    model.eval()
    return info


# ----------------------------------------------------------------------------- 0. checkpoints
print("\n[0] checkpoint integrity")
from model import ConvTasNet  # speaker_separation/src/model.py
from src.model import ConvTasNetDenoiser  # speech_enhancement/src/model.py
ck = {}
sep = ConvTasNet().to(DEV)
ck["separation_tasnet_v2_epoch50"] = load_strict(sep, os.path.join(SEP_DIR, "checkpoints", "tasnet_v2_epoch50.pth"))
enh = ConvTasNetDenoiser().to(DEV)
ck["enhancement_denoiser_best"] = load_strict(enh, os.path.join(ENH_DIR, "checkpoints", "denoiser_best.pth"))
sep_ft = ConvTasNet().to(DEV)
ft_path = os.path.join(ROOT, "checkpoints_gpu_v2", "tasnet_epoch_05.pth")
have_ft = os.path.exists(ft_path)
if have_ft:
    ck["separation_gpu_v2_epoch05"] = load_strict(sep_ft, ft_path)
R["checkpoints"] = ck
for k, v in ck.items():
    print(f"  {k}: params={v['n_params']:,} missing={v['missing_keys']} unexpected={v['unexpected_keys']} "
          f"epoch={v['epoch']} val_sisdr={v['val_sisdr']}")
api.MODELS["sep"], api.MODELS["enh"] = sep, enh

# ----------------------------------------------------------------------------- 1. separation on bundled samples
print("\n[1] speaker separation: bundled 4 s samples")
t1, t2 = rd(f"{SAMPLES}/True Speaker 1 (Clean Reference).wav"), rd(f"{SAMPLES}/True Speaker 2 (Clean Reference).wav")
sep_rows = []
mix_files = {"Input Mixture (Both speakers talking)": "Both speakers talking",
             "Input Mixture (Two overlapping speakers)": "Two overlapping speakers"}
for fn, label in mix_files.items():
    mix = rd(f"{SAMPLES}/{fn}.wav")
    n = min(len(mix), len(t1), len(t2))
    recon_snr = sisdr(mix[:n], t1[:n] + t2[:n])
    for name, model in (("tasnet_v2_epoch50", sep), ("gpu_v2_epoch05", sep_ft if have_ft else None)):
        if model is None:
            continue
        s1, s2 = api.run_gpu_separation_core(mix, model)           # chunked + Wiener (the app pipeline)
        with torch.no_grad():
            raw = model(torch.from_numpy(mix).float()[None].to(DEV))[0].cpu().numpy()  # raw network, no Wiener
        for variant, ests in (("pipeline(+Wiener)", [s1, s2]), ("raw network", [raw[0], raw[1]])):
            m = sep_metrics(mix, ests, [t1, t2]); m.update(sample=label, model=name, variant=variant,
                                                           mixture_equals_sum_of_refs_sisdr=recon_snr)
            sep_rows.append(m)
# metrics of the stored output files shipped in the repo
mix0 = rd(f"{SAMPLES}/Input Mixture (Both speakers talking).wav")
stored = {"stored Wiener-reconstructed": ["Natural Wiener-Reconstructed Speaker 1 (Natural human voice)", "Natural Wiener-Reconstructed Speaker 2"],
          "stored 'Separated Speaker' files": ["Separated Speaker 1 (Model Output)", "Separated Speaker 2 (Model Output)"]}
for label, fs in stored.items():
    m = sep_metrics(mix0, [rd(f"{SAMPLES}/{f}.wav") for f in fs], [t1, t2])
    m.update(sample="Both speakers talking", model="(shipped files)", variant=label)
    sep_rows.append(m)
df_sep_s = pd.DataFrame(sep_rows)
df_sep_s.to_csv(f"{RES}/separation_bundled_samples.csv", index=False)
print(df_sep_s[["sample", "model", "variant", "mix_sisdr", "sisdr", "sisdri", "mix_pesq", "pesq", "mix_stoi", "stoi"]]
      .round(2).to_string(index=False))

# ----------------------------------------------------------------------------- 2. separation on 2.8-min conversation
print("\n[2] speaker separation: 167.7 s two-speaker conversation (long-audio pipeline)")
mix = rd(f"{CONV}/conversational_mixed_speakers_3min.wav")
ref_d, ref_z = rd(f"{CONV}/speaker1_david_reference_3min.wav"), rd(f"{CONV}/speaker2_zira_reference_3min.wav")
n = min(len(mix), len(ref_d), len(ref_z)); mix, ref_d, ref_z = mix[:n], ref_d[:n], ref_z[:n]
R["conversation"] = {"duration_s": n / SR,
                     "mixture_vs_sum_of_refs_sisdr_db": sisdr(mix, ref_d + ref_z)}
long_rows, conv_est = [], {}
for name, model in (("tasnet_v2_epoch50", sep), ("gpu_v2_epoch05", sep_ft if have_ft else None)):
    if model is None:
        continue
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.time()
    e1, e2 = api.run_gpu_separation_core(mix, model)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    el = time.time() - t0
    conv_est[name] = (e1, e2)
    ests, refs = [e1[:n], e2[:n]], [ref_d, ref_z]
    # whole-file PIT (tests cross-chunk speaker consistency)
    g_sisdr, perm = pit2(ests, refs, sisdr)
    mix_sisdr = float(np.mean([sisdr(mix, r) for r in refs]))
    # per-10 s windows with their own best permutation (tests per-window separation quality)
    W = 10 * SR; wins = []
    for s in range(0, n - W + 1, W):
        sl = slice(s, s + W)
        wm = float(np.mean([sisdr(mix[sl], r[sl]) for r in refs]))
        wp, _ = pit2([ests[0][sl], ests[1][sl]], [refs[0][sl], refs[1][sl]], sisdr)
        wins.append((wp, wp - wm))
    # PESQ / STOI on 8 s windows under the global permutation
    Wp = 8 * SR; pq, st_, mpq, mst = [], [], [], []
    for s in range(0, n - Wp + 1, Wp):
        sl = slice(s, s + Wp)
        for i, p in enumerate(perm):
            pq.append(pesq_nb(refs[p][sl], ests[i][sl])); st_.append(stoi_(refs[p][sl], ests[i][sl]))
        for r in refs:
            mpq.append(pesq_nb(r[sl], mix[sl])); mst.append(stoi_(r[sl], mix[sl]))
    long_rows.append({"model": name, "mix_sisdr_db": mix_sisdr, "global_pit_sisdr_db": g_sisdr,
                      "global_sisdri_db": g_sisdr - mix_sisdr,
                      "window10s_sisdr_mean": float(np.mean([w[0] for w in wins])),
                      "window10s_sisdri_mean": float(np.mean([w[1] for w in wins])),
                      "window10s_sisdri_std": float(np.std([w[1] for w in wins])),
                      "window10s_sisdri_min": float(np.min([w[1] for w in wins])),
                      "window10s_pct_windows_improved": float(100 * np.mean([w[1] > 0 for w in wins])),
                      "mix_pesq": float(np.nanmean(mpq)), "pesq": float(np.nanmean(pq)),
                      "mix_stoi": float(np.mean(mst)), "stoi": float(np.mean(st_)),
                      "inference_s": el, "rtf": el / (n / SR), "perm_david_zira": list(perm)})
df_long = pd.DataFrame(long_rows)
df_long.to_csv(f"{RES}/separation_conversation_3min.csv", index=False)
print(df_long.round(3).T.to_string(header=False))

# also exercise the CLI engine (long_audio_engine.py) end to end
import long_audio_engine as lae  # noqa: E402
tmp_out = os.path.join(RES, "_lae_out")
lae_res = lae.process_5min_separation(os.path.join(CONV, "conversational_mixed_speakers_3min.wav"), output_dir=tmp_out)
l1, l2 = rd(lae_res["s1_path"]), rd(lae_res["s2_path"])
lg, _ = pit2([l1[:n], l2[:n]], [ref_d, ref_z], sisdr)
R["long_audio_engine_cli"] = {"global_pit_sisdr_db": lg, "rtf": lae_res["rtf"],
                              "delta_vs_api_core_db": lg - long_rows[0]["global_pit_sisdr_db"]}
print("  long_audio_engine.py:", R["long_audio_engine_cli"])

# ----------------------------------------------------------------------------- 3. ASR / diarised transcript
print("\n[3] Whisper ASR + diarised transcript (medium.en, locally cached)")
import whisper  # noqa: E402
wm = whisper.load_model("medium.en", device=DEV)
truth = load_truth_srt()
tmpw = os.path.join(RES, "_asr"); os.makedirs(tmpw, exist_ok=True)


def asr(sig, tag):
    p = os.path.join(tmpw, f"{tag}.wav"); sf.write(p, sig, SR)
    return wm.transcribe(p, language="en", fp16=torch.cuda.is_available())["text"]


asr_rows = []
ref_hyp = {"David": asr(ref_d, "ref_david"), "Zira": asr(ref_z, "ref_zira")}
asr_rows.append({"condition": "clean reference tracks (ASR ceiling)",
                 "wer_david": wer(truth["David"], ref_hyp["David"]), "wer_zira": wer(truth["Zira"], ref_hyp["Zira"])})
mix_txt = asr(mix, "mixture")
asr_rows.append({"condition": "unseparated mixture (floor)",
                 "wer_david": wer(truth["David"], mix_txt), "wer_zira": wer(truth["Zira"], mix_txt)})
for name, (e1, e2) in conv_est.items():
    h1, h2 = asr(e1, f"{name}_s1"), asr(e2, f"{name}_s2")
    keep = wer(truth["David"], h1) + wer(truth["Zira"], h2)
    swap = wer(truth["David"], h2) + wer(truth["Zira"], h1)
    (hd, hz) = (h1, h2) if keep <= swap else (h2, h1)
    asr_rows.append({"condition": f"separated by {name} (+Wiener)", "wer_david": wer(truth["David"], hd),
                     "wer_zira": wer(truth["Zira"], hz)})
df_asr = pd.DataFrame(asr_rows); df_asr["wer_mean"] = df_asr[["wer_david", "wer_zira"]].mean(axis=1)
df_asr.to_csv(f"{RES}/asr_conversation_wer.csv", index=False)
print(df_asr.round(3).to_string(index=False))
del wm; torch.cuda.empty_cache()

# ----------------------------------------------------------------------------- 4. enhancement
print("\n[4] speech enhancement: 25 multi-noise stress tests")
man = pd.read_csv(f"{BENCH}/master_benchmark_25_tests_mossformer.csv")
A = f"{BENCH}/audio"
rows = []
for _, r in man.iterrows():
    t = int(r.test_id); k = int(r.noise_count)
    clean = rd(f"{A}/test_{t:02d}_clean.wav"); mixw = rd(f"{A}/test_{t:02d}_mixture_{k}noises.wav")
    moss = rd(f"{A}/test_{t:02d}_mossformer_enhanced.wav")
    t0 = time.time(); ours = api.run_gpu_enhancement_core(mixw, enh); el = time.time() - t0
    with torch.no_grad():
        ours_raw = enh(torch.from_numpy(mixw).float()[None].to(DEV))[0].cpu().numpy()
    row = {"test_id": t, "noise_count": k, "target_snr_db": r.target_snr_db, "duration_s": len(clean) / SR,
           "in_sisdr": sisdr(mixw, clean), "in_pesq": pesq_nb(clean, mixw), "in_stoi": stoi_(clean, mixw)}
    for tag, est in (("moss", moss), ("convtasnet", ours), ("convtasnet_raw", ours_raw)):
        row.update({f"{tag}_sisdr": sisdr(est, clean), f"{tag}_pesq": pesq_nb(clean, est),
                    f"{tag}_stoi": stoi_(clean, est), f"{tag}_errred": err_reduction_pct(clean, mixw, est)})
    row["convtasnet_rtf"] = el / (len(clean) / SR)
    # reproduction check vs the committed CSV (MossFormer)
    row.update(csv_moss_pesq=r.mossformer_pesq, csv_moss_stoi=r.mossformer_stoi, csv_moss_sisdr=r.mossformer_sisdr_db,
               csv_moss_atten=r.noise_attenuation_pct, csv_in_sisdr=r.input_sisdr_db)
    rows.append(row)
E = pd.DataFrame(rows); E.to_csv(f"{RES}/enhancement_25_tests_recomputed.csv", index=False)
for tag in ("moss", "convtasnet", "convtasnet_raw"):
    for m in ("sisdr", "pesq", "stoi"):
        E[f"{tag}_{m}_gain"] = E[f"{tag}_{m}"] - E[f"in_{m}"]
summ = {}
for tag, label in (("moss", "MossFormerGAN_SE_16K (stored outputs)"), ("convtasnet", "Conv-TasNet denoiser + Wiener (live, repo checkpoint)"),
                   ("convtasnet_raw", "Conv-TasNet denoiser raw (live)")):
    summ[label] = {"SI-SDR_out": E[f"{tag}_sisdr"].mean(), "SI-SDR_gain": E[f"{tag}_sisdr_gain"].mean(),
                   "SI-SDR_gain_std": E[f"{tag}_sisdr_gain"].std(), "PESQ_out": E[f"{tag}_pesq"].mean(),
                   "PESQ_gain": E[f"{tag}_pesq_gain"].mean(), "STOI_out": E[f"{tag}_stoi"].mean(),
                   "STOI_gain": E[f"{tag}_stoi_gain"].mean(), "error_energy_reduction_pct": E[f"{tag}_errred"].mean(),
                   "tests_with_SI-SDR_gain>0": int((E[f"{tag}_sisdr_gain"] > 0).sum())}
summ["input (noisy mixture)"] = {"SI-SDR_out": E.in_sisdr.mean(), "PESQ_out": E.in_pesq.mean(), "STOI_out": E.in_stoi.mean()}
R["enhancement_summary"] = summ
R["enhancement_reproduction_vs_committed_csv"] = {
    "mean_abs_diff_moss_sisdr_db": float((E.moss_sisdr - E.csv_moss_sisdr).abs().mean()),
    "mean_abs_diff_moss_pesq": float((E.moss_pesq - E.csv_moss_pesq).abs().mean()),
    "mean_abs_diff_moss_stoi": float((E.moss_stoi - E.csv_moss_stoi).abs().mean()),
    "mean_abs_diff_moss_errred_pct": float((E.moss_errred - E.csv_moss_atten).abs().mean()),
    "mean_abs_diff_input_sisdr_db": float((E.in_sisdr - E.csv_in_sisdr).abs().mean())}
by = E.groupby("noise_count").agg(n=("test_id", "count"), in_sisdr=("in_sisdr", "mean"), moss_sisdr=("moss_sisdr", "mean"),
                                  moss_pesq=("moss_pesq", "mean"), cts_sisdr=("convtasnet_sisdr", "mean"),
                                  cts_pesq=("convtasnet_pesq", "mean")).round(2)
by.to_csv(f"{RES}/enhancement_by_noise_count.csv")
print(pd.DataFrame(summ).round(3).to_string())
print("reproduction vs committed CSV:", {k: round(v, 3) for k, v in R["enhancement_reproduction_vs_committed_csv"].items()})
print(by.to_string())

print("\n[4b] enhancement bundled sample")
gt = rd(f"{ENH_DIR}/samples/Original Ground Truth Clean Speech.wav")
cm = rd(f"{ENH_DIR}/samples/Corrupted Mixture (Speech + Multiple Simultaneous Noises).wav")
shipped = rd(f"{ENH_DIR}/samples/Model Denoised Output (Clean Speech Restored).wav")
live = api.run_gpu_enhancement_core(cm, enh)
R["enhancement_bundled_sample"] = {k: {"sisdr": sisdr(v, gt), "pesq": pesq_nb(gt, v), "stoi": stoi_(gt, v)}
                                   for k, v in (("input", cm), ("shipped_output", shipped), ("live_convtasnet", live))}
print(json.dumps(R["enhancement_bundled_sample"], indent=1))

# ----------------------------------------------------------------------------- 5. task classifier
print("\n[5] acoustic-scene task classifier (routing accuracy)")
cls = []
def route(path, truth_label, tag):
    c = classify_audio_task(path); cls.append({"item": tag, "expected": truth_label, "predicted": c["task"],
                                               "confidence": c["confidence"], "correct": c["task"] == truth_label})
for fn in mix_files: route(f"{SAMPLES}/{fn}.wav", "SEPARATION", fn)
route(os.path.join(CONV, "conversational_mixed_speakers_3min.wav"), "SEPARATION", "3-min conversation mixture")
for _, r in man.iterrows():
    route(f"{A}/test_{int(r.test_id):02d}_mixture_{int(r.noise_count)}noises.wav", "ENHANCEMENT", f"noisy test {int(r.test_id):02d}")
C = pd.DataFrame(cls); C.to_csv(f"{RES}/task_classifier.csv", index=False)
R["task_classifier"] = {"n": len(C), "accuracy_pct": float(100 * C.correct.mean()),
                        "separation_recall_pct": float(100 * C[C.expected == "SEPARATION"].correct.mean()),
                        "enhancement_recall_pct": float(100 * C[C.expected == "ENHANCEMENT"].correct.mean())}
print(R["task_classifier"]); print(C[~C.correct][["item", "expected", "predicted"]].to_string(index=False))

# ----------------------------------------------------------------------------- dump
def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o
R["separation_bundled_samples"] = clean(df_sep_s.to_dict("records"))
R["separation_conversation"] = clean(df_long.to_dict("records"))
R["asr"] = clean(df_asr.to_dict("records"))
json.dump(clean(R), open(f"{RES}/summary.json", "w"), indent=2)
import shutil; shutil.rmtree(tmp_out, ignore_errors=True); shutil.rmtree(tmpw, ignore_errors=True)
print("\nDone. Results in", RES)

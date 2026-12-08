"""
Full demo pipeline (CPU): enhancement -> separation -> transcription -> metrics -> plots -> HTML report.

    python src/run_pipeline.py --mode full            # all 10 files (fine-tuned models)
    python src/run_pipeline.py --mode quick           # 1 file per task (live demo, a few minutes)
    python src/run_pipeline.py --mode report          # only rebuild outputs/results_report.html
    options: --model finetuned|pretrained|both   --skip-asr   --no-baseline
"""
import os, sys, json, time, argparse, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, OUT, SR, read_wav, write_wav, load_meta, banner, Step, set_threads
import metrics as M

TAIL = 0.70                    # metrics on [0.70, 1.0] of each file = segment never used for fine-tuning
QUICK = {"enhancement": ["enh_04_multi.wav"], "separation": ["sep_01_mixture.wav"]}


def load_results():
    p = os.path.join(OUT, "metrics.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"enhancement": {}, "separation": {}, "runs": []}


def save_results(R):
    os.makedirs(OUT, exist_ok=True)
    json.dump(R, open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8"), indent=2)
    import csv
    with open(os.path.join(OUT, "metrics_enhancement.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["file", "condition", "system", "PESQ_WB", "PESQ_NB", "STOI", "SI_SDR_dB", "WER", "tail_PESQ_WB", "tail_STOI", "tail_SI_SDR_dB"])
        for name, e in sorted(R["enhancement"].items()):
            for sysname, m in e["systems"].items():
                w.writerow([name, e["condition"], sysname, m["full"]["PESQ_WB"], m["full"]["PESQ_NB"], m["full"]["STOI"], m["full"]["SI_SDR"],
                            m.get("WER"), m["tail"]["PESQ_WB"], m["tail"]["STOI"], m["tail"]["SI_SDR"]])
    with open(os.path.join(OUT, "metrics_separation.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["file", "system", "speaker", "SI_SDR_dB", "SI_SDRi_dB", "PESQ_WB", "PESQ_NB", "STOI", "WER", "tail_SI_SDR_dB", "tail_STOI"])
        for name, e in sorted(R["separation"].items()):
            for sysname, m in e["systems"].items():
                for k in ("speaker1", "speaker2"):
                    s = m[k]; w.writerow([name, sysname, k, s["full"]["SI_SDR"], s["SI_SDRi"], s["full"]["PESQ_WB"], s["full"]["PESQ_NB"],
                                          s["full"]["STOI"], s.get("WER"), s["tail"]["SI_SDR"], s["tail"]["STOI"]])


def tail(x):
    return x[int(len(x) * TAIL):]


def run_enhancement(R, files, variants, asr, device="cpu"):
    import models, enhance, plots
    meta = {e["file"]: e for e in load_meta()["enhancement"]}
    from transcribe import transcribe, wer
    for variant in variants:
        with Step(f"Loading MossFormerGAN_SE_16K ({variant})"):
            model, info = models.build_se(variant, device=device)
        for f in files:
            e = meta[f]; name = f.replace(".wav", "")
            try:
                print(f"\n  [Enhancement] {name}  ({e['condition']}-noise, {e['seconds']} s, {variant})", flush=True)
                x = read_wav(os.path.join(DATA, "enhancement", f)); ref = read_wav(os.path.join(DATA, "enhancement", "reference", f.replace(".wav", "_clean.wav")))
                t = time.time(); y = enhance.enhance(model, x); rt = time.time() - t
                print(f"     enhanced in {rt:.1f} s (real-time factor {rt / (len(x) / SR):.2f})", flush=True)
                sub = "" if variant == "finetuned" else "pretrained/"
                write_wav(os.path.join(OUT, "enhancement", sub + f"{name}_enhanced.wav"), y)
                entry = R["enhancement"].setdefault(name, {"condition": e["condition"], "noises": e["noises"], "seconds": e["seconds"], "systems": {}})
                if "input (noisy)" not in entry["systems"]:
                    entry["systems"]["input (noisy)"] = {"full": M.all_metrics(x, ref), "tail": M.all_metrics(tail(x), tail(ref))}
                m = {"model": info, "full": M.all_metrics(y, ref), "tail": M.all_metrics(tail(y), tail(ref)), "seconds_cpu": round(rt, 1)}
                if variant == "finetuned":
                    with Step("Plotting spectrograms"):
                        plots.spectrogram(x, SR, f"{name}: noisy input", os.path.join(OUT, "plots", f"{name}_input_spec.png"))
                        plots.mel_spectrogram(x, SR, f"{name}: noisy input (mel)", os.path.join(OUT, "plots", f"{name}_input_mel.png"))
                        plots.mel_spectrogram(y, SR, f"{name}: enhanced (mel)", os.path.join(OUT, "plots", f"{name}_enhanced_mel.png"))
                        plots.mel_spectrogram(ref, SR, f"{name}: clean reference (mel)", os.path.join(OUT, "plots", f"{name}_clean_mel.png"))
                if asr:
                    with Step("Transcribing enhanced speech (Whisper small.en)"):
                        txt = transcribe(y)
                    m["transcript"] = txt; m["WER"] = round(wer(e["reference_text"], txt), 4)
                    os.makedirs(os.path.join(OUT, "transcripts"), exist_ok=True)
                    open(os.path.join(OUT, "transcripts", f"{name}_{variant}.txt"), "w", encoding="utf-8").write(txt + "\n")
                    if variant == "finetuned" and "WER" not in entry["systems"]["input (noisy)"]:
                        with Step("Transcribing the noisy input for comparison"):
                            tn = transcribe(x)
                        entry["systems"]["input (noisy)"]["WER"] = round(wer(e["reference_text"], tn), 4)
                        entry["systems"]["input (noisy)"]["transcript"] = tn
                entry["reference_text"] = e["reference_text"]
                entry["systems"][variant] = m
                f_ = m["full"]; print(f"     PESQ-WB {f_['PESQ_WB']}  STOI {f_['STOI']:.3f}  SI-SDR {f_['SI_SDR']:.2f} dB  WER {m.get('WER')}", flush=True)
                save_results(R)
            except Exception as ex:
                print(f"     [ERROR] {name}: {ex}"); traceback.print_exc(); R.setdefault("errors", []).append(f"{name}: {ex}")


def run_separation(R, files, variants, asr, baseline, device="cpu"):
    import models, separate, plots
    meta = {e["file"]: e for e in load_meta()["separation"]}
    from transcribe import transcribe, wer
    systems = list(variants) + (["baseline_v1"] if baseline else [])
    for variant in systems:
        with Step(f"Loading {'Conv-TasNet v1 baseline' if variant == 'baseline_v1' else 'MossFormer2_SS_16K (' + variant + ')'}"):
            model, info = models.build_v1_separator(device) if variant == "baseline_v1" else models.build_ss(variant, device=device)
        for f in files:
            e = meta[f]; name = f.replace("_mixture.wav", "")
            try:
                print(f"\n  [Separation] {name}  ({e['genders']}, {e['seconds']} s, {variant})", flush=True)
                x = read_wav(os.path.join(DATA, "separation", f))
                refs = [read_wav(os.path.join(DATA, "separation", "reference", f"{name}_speaker{k}.wav")) for k in (1, 2)]
                t = time.time()
                ests = separate.separate_v1(model, x) if variant == "baseline_v1" else separate.separate(model, x)
                rt = time.time() - t
                print(f"     separated in {rt:.1f} s (real-time factor {rt / (len(x) / SR):.2f})", flush=True)
                p = M.best_perm(ests, refs); ests = [ests[p.index(0)], ests[p.index(1)]]   # order outputs like the references
                sub = {"finetuned": "", "pretrained": "pretrained/", "baseline_v1": "baseline_v1/"}[variant]
                entry = R["separation"].setdefault(name, {"genders": e["genders"], "seconds": e["seconds"], "systems": {}})
                m = {"model": info, "seconds_cpu": round(rt, 1)}
                for k, (est, ref) in enumerate(zip(ests, refs), 1):
                    write_wav(os.path.join(OUT, "separation", sub + f"{name}_speaker{k}.wav"), est)
                    s = {"full": M.all_metrics(est, ref), "tail": M.all_metrics(tail(est), tail(ref))}
                    s["SI_SDRi"] = round(s["full"]["SI_SDR"] - M.si_sdr(x, ref), 3)
                    if asr and variant != "baseline_v1":
                        with Step(f"Transcribing speaker {k}"):
                            txt = transcribe(est)
                        s["transcript"] = txt; s["WER"] = round(wer(e[f"reference_text_speaker{k}"], txt), 4)
                        os.makedirs(os.path.join(OUT, "transcripts"), exist_ok=True)
                        open(os.path.join(OUT, "transcripts", f"{name}_speaker{k}_{variant}.txt"), "w", encoding="utf-8").write(txt + "\n")
                    m[f"speaker{k}"] = s
                    if variant == "finetuned":
                        plots.mel_spectrogram(est, SR, f"{name}: separated speaker {k} (mel)", os.path.join(OUT, "plots", f"{name}_speaker{k}_mel.png"))
                        plots.mel_spectrogram(ref, SR, f"{name}: reference speaker {k} (mel)", os.path.join(OUT, "plots", f"{name}_ref{k}_mel.png"))
                if variant == "finetuned":
                    plots.spectrogram(x, SR, f"{name}: two-speaker mixture", os.path.join(OUT, "plots", f"{name}_mixture_spec.png"))
                    plots.mel_spectrogram(x, SR, f"{name}: two-speaker mixture (mel)", os.path.join(OUT, "plots", f"{name}_mixture_mel.png"))
                entry["reference_text_speaker1"] = e["reference_text_speaker1"]; entry["reference_text_speaker2"] = e["reference_text_speaker2"]
                entry["systems"][variant] = m
                print(f"     SI-SDRi spk1 {m['speaker1']['SI_SDRi']:.2f} dB / spk2 {m['speaker2']['SI_SDRi']:.2f} dB   "
                      f"WER {m['speaker1'].get('WER')} / {m['speaker2'].get('WER')}", flush=True)
                save_results(R)
            except Exception as ex:
                print(f"     [ERROR] {name}: {ex}"); traceback.print_exc(); R.setdefault("errors", []).append(f"{name}: {ex}")



def run_live(R, excerpt_s, asr):
    """Live CPU demo: first `excerpt_s` seconds of one file per task, fine-tuned models. Results -> outputs/live/."""
    import models, enhance, separate, plots
    from transcribe import transcribe, wer
    meta = load_meta(); live = {"excerpt_seconds": excerpt_s, "time": time.strftime("%Y-%m-%d %H:%M")}
    n = int(excerpt_s * SR)
    e = next(m for m in meta["enhancement"] if m["file"] == QUICK["enhancement"][0]); name = e["file"].replace(".wav", "")
    x = read_wav(os.path.join(DATA, "enhancement", e["file"]))[:n]; ref = read_wav(os.path.join(DATA, "enhancement", "reference", e["file"].replace(".wav", "_clean.wav")))[:n]
    with Step("Loading MossFormerGAN_SE_16K (fine-tuned)"):
        model, _ = models.build_se("finetuned")
    with Step(f"Enhancing the first {excerpt_s:.0f} s of {name} on CPU"):
        t = time.time(); y = enhance.enhance(model, x); rt = time.time() - t
    write_wav(os.path.join(OUT, "live", f"{name}_excerpt_noisy.wav"), x); write_wav(os.path.join(OUT, "live", f"{name}_excerpt_enhanced.wav"), y)
    plots.mel_spectrogram(y, SR, f"LIVE: {name} enhanced (mel)", os.path.join(OUT, "plots", "live_enhanced_mel.png"))
    live["enhancement"] = {"file": name, "cpu_seconds": round(rt, 1), "input": M.all_metrics(x, ref), "output": M.all_metrics(y, ref)}
    if asr:
        with Step("Transcribing"):
            live["enhancement"]["transcript"] = transcribe(y)
    print(f"     PESQ-WB {live['enhancement']['output']['PESQ_WB']}  STOI {live['enhancement']['output']['STOI']:.3f}  ({rt:.0f} s CPU)")
    e = next(m for m in meta["separation"] if m["file"] == QUICK["separation"][0]); name = e["file"].replace("_mixture.wav", "")
    x = read_wav(os.path.join(DATA, "separation", e["file"]))[:n]
    refs = [read_wav(os.path.join(DATA, "separation", "reference", f"{name}_speaker{k}.wav"))[:n] for k in (1, 2)]
    with Step("Loading MossFormer2_SS_16K (fine-tuned)"):
        model, _ = models.build_ss("finetuned")
    with Step(f"Separating the first {excerpt_s:.0f} s of {name} on CPU"):
        t = time.time(); ests = separate.separate(model, x); rt = time.time() - t
    p = M.best_perm(ests, refs); ests = [ests[p.index(0)], ests[p.index(1)]]
    live["separation"] = {"file": name, "cpu_seconds": round(rt, 1)}
    write_wav(os.path.join(OUT, "live", f"{name}_excerpt_mixture.wav"), x)
    for k in (1, 2):
        write_wav(os.path.join(OUT, "live", f"{name}_excerpt_speaker{k}.wav"), ests[k - 1])
        plots.mel_spectrogram(ests[k - 1], SR, f"LIVE: {name} speaker {k} (mel)", os.path.join(OUT, "plots", f"live_speaker{k}_mel.png"))
        live["separation"][f"speaker{k}"] = {"SI_SDRi": round(M.si_sdr(ests[k - 1], refs[k - 1]) - M.si_sdr(x, refs[k - 1]), 2), **M.all_metrics(ests[k - 1], refs[k - 1])}
        if asr:
            with Step(f"Transcribing speaker {k}"):
                live["separation"][f"speaker{k}"]["transcript"] = transcribe(ests[k - 1])
    print(f"     SI-SDRi {live['separation']['speaker1']['SI_SDRi']} / {live['separation']['speaker2']['SI_SDRi']} dB  ({rt:.0f} s CPU)")
    R["live"] = live


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "quick", "report"], default="full")
    ap.add_argument("--model", choices=["finetuned", "pretrained", "both"], default="finetuned")
    ap.add_argument("--skip-asr", action="store_true"); ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--excerpt", type=float, default=20.0, help="seconds processed per task in --mode quick")
    ap.add_argument("--device", default="cpu", help="cpu (default). 'cuda' was used only to pre-compute the shipped results")
    a = ap.parse_args()
    t0 = time.time()
    if a.mode != "report":
        n = set_threads()
        if a.device != "cpu":
            import torch
            if not torch.cuda.is_available():
                print("  [note] CUDA not available -> running on CPU"); a.device = "cpu"
        banner(f"ClearParty speech demo - {a.mode} run on CPU ({n} threads)")
        if not M.HAVE_PESQ:
            print("  [note] the optional 'pesq' package is not installed -> PESQ is skipped in this live run;\n"
                  "         the report keeps the PESQ values that were pre-computed with the official ITU-T P.862 code.")
        meta = load_meta(); R = load_results(); R["errors"] = []
        variants = ["pretrained", "finetuned"] if a.model == "both" else [a.model]
        if a.mode == "quick":
            banner(f"LIVE CPU DEMO - first {a.excerpt:.0f} s of one file per task (full pre-computed results stay in the report)")
            run_live(R, a.excerpt, not a.skip_asr)
        else:
            enh = [e["file"] for e in meta["enhancement"]]; sep = [e["file"] for e in meta["separation"]]
            banner("TASK 1 / 2 - Speech enhancement (MossFormerGAN_SE_16K)")
            run_enhancement(R, enh, variants, not a.skip_asr, a.device)
            banner("TASK 2 / 2 - Two-speaker separation (MossFormer2_SS_16K)")
            run_separation(R, sep, variants, not a.skip_asr, baseline=not a.no_baseline, device=a.device)
        R["runs"].append({"mode": a.mode, "model": a.model, "device": a.device, "time": time.strftime("%Y-%m-%d %H:%M"), "wall_s": round(time.time() - t0, 1),
                          "pesq_available": M.HAVE_PESQ, "cpu_threads": n})
        save_results(R)
        if R["errors"]:
            print("\n  Some files failed:", *R["errors"], sep="\n   - ")
    banner("Building the HTML report")
    import make_report
    path = make_report.build()
    print(f"  report: {path}\n  total time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

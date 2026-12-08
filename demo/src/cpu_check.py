"""
CPU verification on FULL-LENGTH files (one per task):
  * runs the fine-tuned models on CPU, measures wall time, real-time factor and peak RAM,
  * compares the CPU output with the shipped (pre-computed) output -> outputs/cpu_check.json
    python src/cpu_check.py
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, OUT, SR, read_wav, set_threads, banner
import models, enhance, separate, metrics as M


def peak_ram_gb():
    try:
        import resource                                                         # Unix only
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6          # Linux: kB
    except Exception:
        return None


def main():
    n = set_threads(); res = {"cpu_threads": n}
    banner(f"CPU check on full-length files ({n} threads)")
    f = "enh_04_multi"; x = read_wav(os.path.join(DATA, "enhancement", f + ".wav"))
    m, _ = models.build_se("finetuned")
    t = time.time(); y = enhance.enhance(m, x); dt = time.time() - t
    ship = read_wav(os.path.join(OUT, "enhancement", f + "_enhanced.wav"))
    res["enhancement"] = {"file": f, "seconds_audio": round(len(x) / SR, 1), "cpu_seconds": round(dt, 1), "rtf": round(dt / (len(x) / SR), 2),
                          "si_sdr_cpu_vs_shipped_dB": round(M.si_sdr(y, ship), 1), "peak_ram_gb": peak_ram_gb()}
    print(res["enhancement"], flush=True)
    f = "sep_01"; x = read_wav(os.path.join(DATA, "separation", f + "_mixture.wav"))
    m, _ = models.build_ss("finetuned")
    t = time.time(); e = separate.separate(m, x); dt = time.time() - t
    ship = [read_wav(os.path.join(OUT, "separation", f"{f}_speaker{k}.wav")) for k in (1, 2)]
    p = M.best_perm(e, ship)
    res["separation"] = {"file": f, "seconds_audio": round(len(x) / SR, 1), "cpu_seconds": round(dt, 1), "rtf": round(dt / (len(x) / SR), 2),
                         "si_sdr_cpu_vs_shipped_dB": [round(M.si_sdr(e[i], ship[j]), 1) for i, j in enumerate(p)], "peak_ram_gb": peak_ram_gb()}
    print(res["separation"], flush=True)
    from transcribe import transcribe
    t = time.time(); transcribe(x[: 60 * SR]); dt = time.time() - t
    res["whisper_small_en_int8"] = {"seconds_audio": 60, "cpu_seconds": round(dt, 1), "rtf": round(dt / 60, 2)}
    print(res["whisper_small_en_int8"], flush=True)
    json.dump(res, open(os.path.join(OUT, "cpu_check.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

"""Objective metrics: SI-SDR, STOI (pystoi), PESQ ITU-T P.862.2 wide-band / P.862 narrow-band (`pesq`, optional)."""
import numpy as np
from common import resample

try:
    from pesq import pesq as _pesq
    HAVE_PESQ = True
except Exception:                          # the `pesq` package needs a C compiler on Windows -> optional
    HAVE_PESQ = False
from pystoi import stoi as _stoi


def _al(a, b):
    n = min(len(a), len(b)); return np.asarray(a[:n], np.float64), np.asarray(b[:n], np.float64)


def si_sdr(est, ref):
    est, ref = _al(est, ref); est = est - est.mean(); ref = ref - ref.mean()
    t = (est @ ref) / (ref @ ref + 1e-12) * ref
    return float(10 * np.log10((t @ t) / ((est - t) @ (est - t) + 1e-12) + 1e-12))


def stoi(est, ref, sr=16000):
    est, ref = _al(est, ref); return float(_stoi(ref, est, sr, extended=False))


def pesq_wb(est, ref, sr=16000):
    if not HAVE_PESQ: return None
    est, ref = _al(est, ref)
    try: return float(_pesq(sr, ref, est, "wb"))
    except Exception: return None


def pesq_nb(est, ref, sr=16000):
    if not HAVE_PESQ: return None
    est, ref = _al(est, ref)
    try: return float(_pesq(8000, resample(ref, sr, 8000), resample(est, sr, 8000), "nb"))
    except Exception: return None


def all_metrics(est, ref):
    return {"PESQ_WB": pesq_wb(est, ref), "PESQ_NB": pesq_nb(est, ref), "STOI": stoi(est, ref), "SI_SDR": si_sdr(est, ref)}


def best_perm(ests, refs):
    a = si_sdr(ests[0], refs[0]) + si_sdr(ests[1], refs[1]); b = si_sdr(ests[0], refs[1]) + si_sdr(ests[1], refs[0])
    return (0, 1) if a >= b else (1, 0)

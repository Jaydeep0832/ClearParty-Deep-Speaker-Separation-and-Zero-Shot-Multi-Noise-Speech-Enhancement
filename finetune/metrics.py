"""Objective metrics: SI-SDR / SI-SDRi, PESQ (wb 16 kHz & nb 8 kHz), STOI, with multiprocessing for PESQ."""
import itertools
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor


def si_sdr_t(est, ref, eps=1e-8):
    """torch, (...,T) -> (...) in dB, zero-mean."""
    est = est - est.mean(-1, keepdim=True); ref = ref - ref.mean(-1, keepdim=True)
    proj = (est * ref).sum(-1, keepdim=True) * ref / (ref.pow(2).sum(-1, keepdim=True) + eps)
    return 10 * torch.log10(proj.pow(2).sum(-1) / ((est - proj).pow(2).sum(-1) + eps) + eps)


def si_sdr(est, ref, eps=1e-8):
    est = np.asarray(est, np.float64); ref = np.asarray(ref, np.float64)
    n = min(len(est), len(ref)); est, ref = est[:n] - est[:n].mean(), ref[:n] - ref[:n].mean()
    t = (est @ ref) / (ref @ ref + eps) * ref
    return float(10 * np.log10((t @ t) / ((est - t) @ (est - t) + eps) + eps))


def _pesq_one(args):
    from pesq import pesq
    ref, est, sr, mode = args
    n = min(len(ref), len(est))
    try:
        return float(pesq(sr, ref[:n].astype(np.float32), est[:n].astype(np.float32), mode))
    except Exception:
        return float("nan")


def _stoi_one(args):
    from pystoi import stoi
    ref, est, sr = args
    n = min(len(ref), len(est))
    return float(stoi(ref[:n], est[:n], sr, extended=False))


_POOL = None
def pool(workers=12):
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(workers)
    return _POOL


def pesq_many(refs, ests, sr=16000, mode="wb"):
    return list(pool().map(_pesq_one, [(r, e, sr, mode) for r, e in zip(refs, ests)]))


def stoi_many(refs, ests, sr=16000):
    return list(pool().map(_stoi_one, [(r, e, sr) for r, e in zip(refs, ests)]))


def pit_assign(ests, refs):
    """2-source best permutation by SI-SDR. ests/refs: lists of np arrays. returns perm tuple."""
    best, bp = -1e9, (0, 1)
    for p in itertools.permutations(range(len(refs))):
        s = sum(si_sdr(ests[i], refs[j]) for i, j in enumerate(p))
        if s > best: best, bp = s, p
    return bp

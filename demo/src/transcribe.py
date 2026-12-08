"""Speech-to-text with Whisper small.en (OpenAI) running in CTranslate2 int8 on CPU (faster-whisper)."""
import os, re
import numpy as np
from common import MODELS

_MODEL = None
WHISPER_DIR = os.path.join(MODELS, "pretrained", "faster-whisper-small.en")


def get_model():
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel
        _MODEL = WhisperModel(WHISPER_DIR, device="cpu", compute_type="int8", cpu_threads=min(os.cpu_count() or 4, 8))
    return _MODEL


def transcribe(x16):
    """x16: float32 numpy @16 kHz -> text. Greedy-ish beam 5, no conditioning on previous text (avoids loops)."""
    x = np.asarray(x16, np.float32)
    peak = float(np.abs(x).max()) if len(x) else 0
    if peak > 0:
        x = x / peak * 0.9
    segs, _ = get_model().transcribe(x, language="en", beam_size=5, condition_on_previous_text=False, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


# ---------------------------------------------------------------- WER (with light text normalisation)
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num(n):
    if n < 20: return _ONES[n]
    if n < 100: return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000: return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _num(n % 100))
    if n < 10000 and 1100 <= n < 2000 and n % 100 != 0:          # years such as 1865 -> eighteen sixty five
        return _num(n // 100) + " " + _num(n % 100)
    if n < 1000000: return _num(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + _num(n % 1000))
    return str(n)


def normalize(t):
    t = t.lower().replace("-", " ").replace("’", "'")
    t = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", t)
    t = re.sub(r"\d+", lambda m: " " + _num(int(m.group())) + " ", t)
    t = re.sub(r"[^a-z' ]+", " ", t)
    t = re.sub(r"\b(mr|mrs|dr|st)\b", lambda m: {"mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint"}[m.group()], t)
    return t.replace("'", "").split()


def wer(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]; d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev = cur
    return d[len(h)] / max(1, len(r))

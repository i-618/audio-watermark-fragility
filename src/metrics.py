import numpy as np
import librosa
from pesq import pesq as _pesq

EPS = 1e-8


def to16k(x, sr):
    x = np.asarray(x, np.float32)
    return x if sr == 16000 else librosa.resample(x, orig_sr=sr, target_sr=16000)


def _align(a, b):
    n = min(len(a), len(b))
    return a[:n], b[:n]


def pesq_wb(ref, att, sr):
    """Wideband PESQ, NaN if it cannot be computed (too short, silent, degenerate)."""
    r, a = _align(to16k(ref, sr), to16k(att, sr))
    try:
        return float(_pesq(16000, r, a, "wb"))
    except Exception:
        return np.nan

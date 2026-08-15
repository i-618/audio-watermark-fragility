"""Small audio helpers shared by the probes, the attacks and the metrics.

These are deliberately trivial and deliberately central: every scheme comparison in
this repository depends on host and watermarked audio being the same length and
sample-aligned, and on bit accuracy meaning the same thing everywhere.
"""
from __future__ import annotations

import numpy as np


def align(a, b):
    """Truncate two signals to a common length.

    Several watermarking schemes pad, trim or resample internally, so `embed` can
    return audio a few samples longer or shorter than its input. The probes compare
    host and watermarked frame by frame, so an unaligned pair does not raise -- it
    silently produces wrong probe values. Align at every boundary.
    """
    n = min(len(a), len(b))
    return a[:n], b[:n]


def bit_acc(bits, true_bits) -> float:
    """Percentage of payload bits recovered. Chance is 50%, not 0%.

    A scheme that fails to detect returns 0.0, which is distinct from chance: it means
    'no payload recovered at all', whereas 50% means 'recovered, but no better than
    guessing'. Callers that treat non-detection as chance should substitute 50.0
    explicitly rather than relying on this.
    """
    if bits is None:
        return 0.0
    return 100.0 * float(np.mean(np.asarray(bits) == np.asarray(true_bits)))


def peak_normalize(y: np.ndarray) -> np.ndarray:
    """Scale to unit peak only if it would clip; otherwise leave the level alone."""
    p = float(np.max(np.abs(y))) + 1e-12
    return (y / p if p > 1 else y).astype(np.float32)


def load_host(path, sr) -> np.ndarray:
    """Load a clip as mono float32 at `sr`, peak-normalised only if it would clip."""
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return peak_normalize(y)

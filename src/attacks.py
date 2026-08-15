"""Signal-level attack primitives.

Only the band-sweep low-pass lives here. The other matched attacks are defined where they
are used: the band-stop notch in experiments/attack_grid.py, and the subtraction variants
in experiments/compute_fragility.py, which own the templates they fit.
"""
import numpy as np
import librosa


def lowpass(y, cut, sr):
    """Zero everything above `cut` Hz in the STFT, then invert. The band-sweep attack."""
    S = librosa.stft(np.ascontiguousarray(y), n_fft=1024, hop_length=256)
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    S[f > cut, :] = 0.0
    return librosa.istft(S, hop_length=256, length=len(y)).astype(np.float32)

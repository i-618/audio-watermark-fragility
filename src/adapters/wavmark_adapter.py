"""WavMark adapter (upstream licence: MIT).

Install:  pip install wavmark

WavMark tiles a fixed-length pattern across the signal and returns audio, not a residual,
so `embed` can come back a few samples off the host length -- hence the align() call.
`decode_watermark` returns None when it finds no pattern, which is distinct from decoding
a wrong payload; the caller treats that as non-detection rather than as chance.

`show_progress=False` matters: the default prints a bar per call, and the probes call
embed tens of times per clip.
"""
from __future__ import annotations

import numpy as np

from ..audio import align
from .base import WatermarkAdapter

DEVICE = "cuda"


class WavMarkWM(WatermarkAdapter):
    name = "wavmark"
    native_sr = 16000
    nbits = 16

    def __init__(self):
        import torch
        import wavmark

        self.wavmark = wavmark
        dev = DEVICE if torch.cuda.is_available() else "cpu"
        self.model = wavmark.load_model().to(dev)

    def random_msg(self, rng):
        return rng.integers(0, 2, self.nbits).astype(np.uint8)

    def msg_to_bits(self, msg):
        return np.asarray(msg, dtype=np.uint8)

    def bits_to_msg(self, bits):
        return np.asarray(bits, dtype=np.uint8)

    def embed(self, host, msg):
        wm, _ = self.wavmark.encode_watermark(self.model, host.astype(np.float32),
                                              np.asarray(msg), show_progress=False)
        return align(np.asarray(wm, dtype=np.float32), host)[0]

    def decode(self, audio):
        dec, _ = self.wavmark.decode_watermark(self.model, audio.astype(np.float32),
                                               show_progress=False)
        if dec is None:
            return False, None
        return True, np.asarray(dec, dtype=np.uint8)


def build():
    return WavMarkWM()

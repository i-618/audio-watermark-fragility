"""SilentCipher adapter (upstream licence: MIT).

Install:  pip install git+https://github.com/sony/silentcipher

Two things differ from the other schemes and both matter for comparability:

* It runs at **44.1 kHz**, not 16 kHz. Everything downstream reads `native_sr`, so nothing
  else needs to know, but a clip loaded at the wrong rate silently produces garbage
  rather than an error.
* Its payload is **five bytes, not a bit vector**. The probes and the fragility metric are
  defined over bits, so `msg_to_bits` unpacks MSB-first and `bits_to_msg` repacks. Keep
  the two exact inverses of each other, or bit accuracy stops meaning what it says.

SilentCipher scales its mark by per-frame RMS, which is why the matched attack for it is
RMS-adaptive subtraction rather than a fixed template.
"""
from __future__ import annotations

import numpy as np

from ..audio import align
from .base import WatermarkAdapter

DEVICE = "cuda"


def _bits_from_bytes(byts) -> np.ndarray:
    """Bytes -> flat MSB-first bit vector."""
    return np.unpackbits(np.asarray(byts, dtype=np.uint8))


def _bytes_from_bits(bits) -> list:
    """Exact inverse of _bits_from_bytes."""
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tolist()


class SilentCipherWM(WatermarkAdapter):
    name = "silentcipher"
    native_sr = 44100
    nbits = 40                      # 5 bytes

    def __init__(self):
        import torch
        import silentcipher

        dev = DEVICE if torch.cuda.is_available() else "cpu"
        self.model = silentcipher.get_model(model_type="44.1k", device=dev)

    def random_msg(self, rng):
        return rng.integers(0, 256, 5).astype(int).tolist()

    def msg_to_bits(self, msg):
        return _bits_from_bytes(msg)

    def bits_to_msg(self, bits):
        return _bytes_from_bits(bits)

    def embed(self, host, msg):
        enc, _ = self.model.encode_wav(host.astype(np.float32), self.native_sr, list(msg))
        enc = np.asarray(enc, dtype=np.float32).squeeze()
        return align(enc, host)[0]

    def decode(self, audio):
        res = self.model.decode_wav(np.asarray(audio, dtype=np.float32), self.native_sr,
                                    phase_shift_decoding=False)
        if not bool(res["status"]) or not res.get("messages"):
            return False, None
        return True, _bits_from_bytes(res["messages"][0])


def build():
    return SilentCipherWM()

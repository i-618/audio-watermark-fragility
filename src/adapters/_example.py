"""Worked template for adding a watermarking scheme.

Copy this to `<scheme>_adapter.py`, fill in the five methods, and point the scheme's
entry in `_SPEC` (src/adapters/__init__.py) at the module name.

Two rules that matter for correctness, both learned the hard way:

1. IMPORT THE UPSTREAM PACKAGE INSIDE __init__, NOT AT MODULE LEVEL.
   The registry imports every adapter module to see what is available. A module-level
   import of a heavy or missing dependency makes the whole registry fail instead of
   one scheme.

2. EMBED MUST RETURN AUDIO ALIGNED TO THE HOST.
   Several schemes pad, trim or resample internally. The probes compare host and
   watermarked frame by frame, so a one-sample offset silently corrupts every probe.
   Use `align()` and return the aligned signal.
"""
from __future__ import annotations

import numpy as np

from .base import WatermarkAdapter


class ExampleWM(WatermarkAdapter):
    name = "example"
    native_sr = 16000          # the rate the scheme requires; the loader resamples for you
    nbits = 16                 # payload length

    def __init__(self):
        # lazy: keeps the registry importable when this scheme is absent
        import example_watermark            # noqa: F401  (replace with the real package)
        self._pkg = example_watermark
        self._model = example_watermark.load_model()

    def random_msg(self, rng: np.random.Generator):
        return rng.integers(0, 2, self.nbits).astype(np.uint8)

    def msg_to_bits(self, msg) -> np.ndarray:
        return np.asarray(msg, dtype=np.uint8)

    def bits_to_msg(self, bits: np.ndarray):
        return np.asarray(bits, dtype=np.uint8)

    def embed(self, host: np.ndarray, msg) -> np.ndarray:
        y = self._pkg.encode(self._model, host.astype(np.float32), np.asarray(msg))
        # IMPORTANT: return audio the same length and alignment as `host`.
        from ..attacks import align          # or your own alignment helper
        return align(np.asarray(y, np.float32), host)[0]

    def decode(self, audio: np.ndarray):
        bits = self._pkg.decode(self._model, audio.astype(np.float32))
        if bits is None:
            return False, None                # not detected
        return True, np.asarray(bits, dtype=np.uint8)


def build():
    """Factory the registry calls. Keep this name."""
    return ExampleWM()

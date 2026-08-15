"""The watermark adapter contract, and the stub used when a scheme is not bundled.

Every watermarking scheme is reached through one small class implementing the
interface below. Nothing else in this repository knows anything scheme-specific,
so a scheme can be added, swapped or removed without touching the probes, the
attacks or the fragility metric.

WHY SCHEMES ARE NOT BUNDLED
The watermarking implementations belong to their authors and carry a range of
licences -- MIT, Apache-2.0, GPL-3.0, and in some cases none stated at all. This
repository therefore ships only the diagnostic and attack code, which is ours,
plus a thin adapter per scheme. You install the schemes you have the right to use
and point the adapter at them. The scheme table in README.md lists the status of each.

A scheme that is not installed produces a clear, actionable error at the point of
use rather than an ImportError deep in a stack trace, and the rest of the roster
keeps working.
"""
from __future__ import annotations

import numpy as np


class WatermarkAdapter:
    """Interface every scheme must implement.

    Attributes
    ----------
    name : str          identifier used in results files
    native_sr : int     sample rate the scheme expects, Hz
    nbits : int         payload length in bits
    """

    name: str = "unnamed"
    native_sr: int = 16000
    nbits: int = 16

    def random_msg(self, rng: np.random.Generator):
        """A random payload, as the scheme's own message type."""
        raise NotImplementedError

    def msg_to_bits(self, msg) -> np.ndarray:
        """Payload -> uint8 bit vector of length nbits."""
        raise NotImplementedError

    def bits_to_msg(self, bits: np.ndarray):
        """uint8 bit vector -> the scheme's message type."""
        raise NotImplementedError

    def embed(self, host: np.ndarray, msg) -> np.ndarray:
        """Watermark `host` (float32, mono, native_sr) with `msg`."""
        raise NotImplementedError

    def decode(self, audio: np.ndarray):
        """Return (detected: bool, bits: np.ndarray | None)."""
        raise NotImplementedError


class NotBundled(WatermarkAdapter):
    """Placeholder for a scheme this repository does not ship.

    Constructed lazily, so importing the registry never fails. The error only
    fires if you actually ask for the scheme, and it says exactly what to do.
    """

    def __init__(self, name, reason, install_hint, licence="unknown"):
        self.name = name
        self._reason = reason
        self._hint = install_hint
        self._licence = licence

    def _fail(self, *_a, **_k):
        raise RuntimeError(
            f"Watermark scheme '{self.name}' is not bundled with this repository.\n"
            f"  reason  : {self._reason}\n"
            f"  licence : {self._licence}\n"
            f"  to use  : {self._hint}\n"
            f"Then implement or enable its adapter in src/adapters/. See "
            f"src/adapters/_example.py for a worked template and README.md for the "
            f"adapter contract."
        )

    # every entry point fails identically, with the same actionable message
    random_msg = msg_to_bits = bits_to_msg = embed = decode = _fail

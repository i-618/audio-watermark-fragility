"""AWARE adapter (upstream licence: MIT).

Install:  pip install git+https://github.com/deepmark/aware

Optimisation-based: embedding runs a few hundred iterations per clip, so budget roughly
10 s/clip -- markedly slower than the feed-forward schemes.

Four integration details, each of which produces a wrong answer rather than an error if
you get it wrong:

* **Seed before `load()`.** AWARE ships no detector checkpoint; `load()` builds the
  detector network fresh from its config, so the watermark is only self-consistent against
  a FIXED network. Without the seed, two processes embed against different random networks
  and every cross-run comparison is meaningless.
* **`PatternEncoder` is callable, not `.encode()`.** `enc(bits)` maps the 20 payload bits
  to a bipolar pattern.
* **`embed` takes the sample rate**: `embed(x, sr, pattern)`.
* **Match the service's normalisation.** The core embedder returns a unit-scaled signal;
  the service multiplies by the host's peak. Skip it and the mark is inaudible but the
  residual the probes read is the wrong magnitude.

We call the core embedder directly rather than the service entry point, because the latter
applies a speech VAD that rejects music and singing -- two of the five content types.
"""
from __future__ import annotations

import numpy as np

from .base import WatermarkAdapter

AWARE_SEED = 1234


class AwareWM(WatermarkAdapter):
    name = "aware"
    native_sr = 16000
    nbits = 20                 # cards/config_full_length.yaml: watermark_length

    def __init__(self):
        import torch
        from aware.service import detect_watermark
        from aware.utils.models import load
        from aware.utils.watermark import PatternEncoder

        # Seed BEFORE load(): the detector net is constructed randomly from config.
        torch.manual_seed(AWARE_SEED)
        np.random.seed(AWARE_SEED)
        self.embedder, self.detector = load("AWARE")
        self._detect = detect_watermark
        self._enc = PatternEncoder(mode=self.embedder.pattern_mode)

    def random_msg(self, rng):
        return rng.integers(0, 2, self.nbits).astype(np.uint8)

    def msg_to_bits(self, msg):
        return np.asarray(msg, dtype=np.uint8).ravel()

    def bits_to_msg(self, bits):
        # For AWARE the message IS the 20-bit array, so this is the identity.
        return np.asarray(bits, dtype=np.uint8).ravel()

    def embed(self, host, msg):
        x = np.asarray(host, dtype=np.float32).ravel()
        pattern = self._enc(self.msg_to_bits(msg))          # callable, not .encode()
        wm = np.asarray(self.embedder.embed(x, self.native_sr, pattern),
                        dtype=np.float32).ravel()
        wm = float(np.max(x)) * wm                          # service normalisation
        n = len(host)
        return (wm[:n] if len(wm) >= n else np.pad(wm, (0, n - len(wm)))).astype(np.float32)

    def decode(self, audio):
        bits, conf = self._detect(np.asarray(audio, dtype=np.float32).ravel(),
                                  self.native_sr, self.detector)
        b = np.asarray(bits, dtype=np.uint8).ravel()
        if len(b) < self.nbits:
            b = np.pad(b, (0, self.nbits - len(b)))
        return bool(float(conf) >= 0.5), b[:self.nbits]


def build():
    return AwareWM()

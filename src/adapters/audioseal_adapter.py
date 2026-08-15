"""AudioSeal adapter (upstream licence: MIT).

Install:  pip install audioseal

AudioSeal exposes the watermark as an additive residual rather than a finished signal:
`get_watermark` returns the perturbation and you add it to the host yourself. That is
convenient here -- the residual is exactly what the probes read -- but it means the
generator does not clip or normalise for you.

The detector returns a presence probability and the message separately, so detection and
payload are independent readings. That split is the whole point of AudioSeal's row in the
roster: the Concentration-matched notch removes the probability while leaving the message
largely intact, and only the Estimability-matched subtraction takes the payload.
"""
from __future__ import annotations

import numpy as np

from .base import WatermarkAdapter

DEVICE = "cuda"


class AudioSealWM(WatermarkAdapter):
    name = "audioseal"
    native_sr = 16000
    nbits = 16

    def __init__(self):
        import torch
        from audioseal import AudioSeal

        self._torch = torch
        dev = DEVICE if torch.cuda.is_available() else "cpu"
        self.dev = dev
        self.gen = AudioSeal.load_generator("audioseal_wm_16bits").to(dev).eval()
        self.det = AudioSeal.load_detector("audioseal_detector_16bits").to(dev).eval()

    def random_msg(self, rng):
        return rng.integers(0, 2, self.nbits).astype(np.uint8)

    def msg_to_bits(self, msg):
        return np.asarray(msg, dtype=np.uint8)

    def bits_to_msg(self, bits):
        return np.asarray(bits, dtype=np.uint8)

    def embed(self, host, msg):
        torch = self._torch
        pt = torch.from_numpy(np.ascontiguousarray(host)).float().view(1, 1, -1).to(self.dev)
        m = torch.tensor([[int(b) for b in msg]], dtype=torch.int32, device=self.dev)
        with torch.no_grad():
            wm = self.gen.get_watermark(pt, message=m, sample_rate=self.native_sr)
        return (pt + wm).squeeze().cpu().numpy().astype(np.float32)

    def decode(self, audio):
        torch = self._torch
        tt = torch.from_numpy(np.ascontiguousarray(audio)).float().view(1, 1, -1).to(self.dev)
        with torch.no_grad():
            prob, m = self.det.detect_watermark(tt, sample_rate=self.native_sr)
        bits = np.array([int(b) for b in m.squeeze(0).tolist()], dtype=np.uint8)
        return float(prob) > 0.5, bits


def build():
    return AudioSealWM()

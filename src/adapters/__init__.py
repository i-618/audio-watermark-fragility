"""Scheme registry: maps a name to an adapter, with placeholders for what we cannot ship.

ADAPTERS is a dict of name -> zero-argument factory. Nothing is constructed at import
time, so an uninstalled scheme costs nothing until you ask for it:

    from src.adapters import ADAPTERS, available
    print(available())              # what actually works in this environment
    wm = ADAPTERS["aware"]()        # constructs; raises a clear error if not installed

To enable a scheme you have the right to use, drop its adapter into this directory and
replace its entry in _REGISTRY. See _example.py.
"""
from __future__ import annotations

import importlib

from .base import NotBundled, WatermarkAdapter  # noqa: F401
# Re-exported so experiment scripts can do a single import; they live in
# src/audio.py because they are ours and scheme-independent.
from ..audio import align, bit_acc, load_host, peak_normalize  # noqa: F401

# name -> (module providing a `build()` factory, licence, reason, install hint)
# Licence column records what we VERIFIED, never what we assumed. "unknown" means the
# upstream repository stated nothing we could confirm -- treat it as all-rights-reserved
# until the authors say otherwise. See the scheme table in README.md.
_SPEC = {
    "aware": ("aware_adapter", "MIT",
              "bundled adapter; upstream package installed separately",
              "pip install git+https://github.com/deepmark/aware"),
    "alignmark": (None, "Apache-2.0",
                  "adapter not written yet; upstream is permissively licensed",
                  "https://huggingface.co/haiyunli/AlignMark"),
    "dnn_awm": (None, "GPL-3.0",
                "copyleft: bundling it would relicense this repository",
                "clone github.com/kosta-pmf/dnn-audio-watermarking yourself"),
    "audioseal": ("audioseal_adapter", "MIT",
                  "bundled adapter; upstream package installed separately",
                  "pip install audioseal"),
    "wavmark": ("wavmark_adapter", "MIT",
                "bundled adapter; upstream package installed separately",
                "pip install wavmark"),
    "silentcipher": ("silentcipher_adapter", "MIT",
                     "bundled adapter; upstream package installed separately",
                     "pip install git+https://github.com/sony/silentcipher"),
    "timbre": (None, "GPL-3.0",
               "copyleft: bundling it would relicense this repository",
               "clone github.com/TimbreWatermarking/TimbreWatermarking yourself"),
    "voicemark": (None, "none stated", "no licence upstream: all rights reserved",
                  "https://huggingface.co/spaces/haiyunli/VoiceMark"),
    "wmcodec": (None, "none stated", "no licence upstream: all rights reserved",
                "https://github.com/zjzser/WMCodec"),
    "audiowmark": (None, "GPL-3.0 (upstream tool)",
                   "external binary, not a Python package",
                   "install the audiowmark binary and set AUDIOWMARK_BIN"),
}


def _factory(name):
    module, licence, reason, hint = _SPEC[name]

    def build():
        if module is None:
            return NotBundled(name, reason, hint, licence)
        try:
            mod = importlib.import_module(f".{module}", __package__)
        except Exception as e:                       # upstream package missing
            return NotBundled(name, f"{reason} ({type(e).__name__}: {e})", hint, licence)
        return mod.build()

    return build


ADAPTERS = {name: _factory(name) for name in _SPEC}


def licence_of(name):
    return _SPEC[name][1]


def available():
    """Names that actually construct in this environment. Never raises."""
    ok = []
    for name, make in ADAPTERS.items():
        try:
            inst = make()
            if not isinstance(inst, NotBundled):
                ok.append(name)
        except Exception:
            pass
    return sorted(ok)


def status():
    """One line per scheme: name, licence, and whether it works here."""
    out = []
    for name in sorted(_SPEC):
        try:
            works = not isinstance(ADAPTERS[name](), NotBundled)
        except Exception:
            works = False
        out.append((name, _SPEC[name][1], "available" if works else "not bundled"))
    return out

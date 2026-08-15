"""Dataset loaders shared by the experiment scripts.

Reads STANDARDIZED clips from data/manifest.csv (stratified per content type:
read speech / multi-speaker / music / singing / synthetic) so runs are reproducible.

Env:
  DATA_DIR    point at the dataset anywhere (e.g. a read-only mount) without
              copying the (large) clips into the repo. Relative -> under repo root.
              Default: <repo>/data.
  RESULTS_DIR let a parallel run write to a separate dir to avoid racing CSV merges.
              Relative -> under repo root. Default: <repo>/results.
"""
import os, sys, csv, numpy as np

from src.audio import load_host

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

_DD = os.environ.get("DATA_DIR", "")
DATADIR = (_DD if os.path.isabs(_DD) else os.path.join(ROOT, _DD)) if _DD else os.path.join(ROOT, "data")
CLIPDIR = os.path.join(DATADIR, "clips")
MANIFEST = os.path.join(DATADIR, "manifest.csv")

_RD = os.environ.get("RESULTS_DIR", "")
RESDIR = (_RD if os.path.isabs(_RD) else os.path.join(ROOT, _RD)) if _RD else os.path.join(ROOT, "results")
os.makedirs(RESDIR, exist_ok=True)
PAIRDIR = os.path.join(RESDIR, "pairs")


def _autobuild():
    """No manifest: build a LibriSpeech set, unless AUTO_FETCH=0.

    Downloading ~350 MB as a side effect of `run_probes` is a surprise, so it says so
    first. Read speech only, which does not reproduce five-content means.
    """
    if os.environ.get("AUTO_FETCH", "1") in ("0", "false", "False"):
        print(
            f"ERROR: no manifest at {MANIFEST}, and AUTO_FETCH=0.\n"
            "Build one with:  python -m experiments.build_librispeech\n"
            "or assemble the five corpora yourself -- see data/README.md and\n"
            "data/manifest.example.csv for the format.",
            flush=True,
        )
        sys.exit(1)

    print(f"No manifest at {MANIFEST}.", flush=True)
    print("Building a LibriSpeech (read speech) clip set. This is a working demo dataset,",
          flush=True)
    print("NOT the five-content set, so results will differ from published means.",
          flush=True)
    try:
        from src.dataset_builder import build
        build(DATADIR)
    except Exception as e:
        print(f"\nERROR: could not build the dataset ({type(e).__name__}: {e})\n"
              "Build it manually with:  python -m experiments.build_librispeech\n"
              "or assemble the corpora yourself -- see data/README.md.", flush=True)
        sys.exit(1)


def load_manifest():
    """-> dict dataset -> list of clip wav paths (in manifest order)."""
    if not os.path.exists(MANIFEST):
        _autobuild()
    by_ds = {}
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ds = r["dataset"]; p = os.path.join(CLIPDIR, ds, r["clip_id"] + ".wav")
            if os.path.exists(p):
                by_ds.setdefault(ds, []).append(p)
    return by_ds


def load_clip(path, sr, Ln):
    y = load_host(path, sr)                              # resample to model SR, mono, normalized
    if len(y) >= Ln:
        s = (len(y) - Ln) // 2; return y[s:s + Ln].astype(np.float32)
    return np.pad(y, (0, Ln - len(y))).astype(np.float32)

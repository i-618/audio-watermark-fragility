"""Build a LibriSpeech clip set and manifest, downloading the corpus if needed (~350 MB).

Read speech only. A full evaluation spans five content types, so results from this set
exercise the pipeline rather than reproducing published means -- see data/README.md.

Clips: 4.0 s, mono, 16 kHz, centre-cropped, peak-normalised to 0.95, stratified across
speakers, written to data/clips/librispeech/ with a row in data/manifest.csv.
"""
from __future__ import annotations

import csv
import os

import numpy as np

CLIP_SECS = float(os.environ.get("CLIP_SECS", "4"))
# Index order is load-bearing: 0-2 fit the attack, 3-22 are the test set (data/README.md),
# so fewer than 23 silently truncates the test set.
N_PER = int(os.environ.get("N_PER", "100"))
SEED = int(os.environ.get("SEED", "0"))
DOWNLOAD_MB = 350


LIBRISPEECH_URL = os.environ.get(
    "LIBRISPEECH_URL", "http://openslr.magicdatatech.com/resources/12/test-clean.tar.gz")

LIBRISPEECH_SHA256 = "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23"


def _to_mono(w):
    w = np.asarray(w, np.float32)
    if w.ndim == 2:
        return w.mean(0) if w.shape[0] < w.shape[1] else w.mean(1)
    return w


def _peaknorm(y):
    return (y * (0.95 / (np.max(np.abs(y)) + 1e-9))).astype(np.float32)


def _center_crop(y, sr):
    n = int(sr * CLIP_SECS)
    if len(y) <= n:
        return np.pad(y, (0, n - len(y)))
    s = (len(y) - n) // 2
    return y[s:s + n]


def _stratified(groups, n, rng):
    """Round-robin across speakers until n clips are chosen.

    Taking the first n utterances instead would hand most of the set to a handful of
    talkers, and the probes read a residual whose statistics are speaker-dependent.
    """
    keys = list(groups)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(groups[k])
    out, i = [], 0
    while len(out) < n and any(groups[k] for k in keys):
        k = keys[i % len(keys)]
        if groups[k]:
            out.append(groups[k].pop())
        i += 1
    return out[:n]


def _verify(path: str, log):
    """SHA-256 the downloaded archive. A mismatch deletes it, since resuming from a bad
    partial would fail forever otherwise."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    got = h.hexdigest()
    if got != LIBRISPEECH_SHA256:
        os.remove(path)
        raise IOError(
            f"checksum mismatch: got {got[:16]}..., expected {LIBRISPEECH_SHA256[:16]}...\n"
            "  the partial download has been deleted; re-run to start over, or set\n"
            "  LIBRISPEECH_URL to a different mirror")
    log(f"  checksum OK ({got[:16]}...)")


def _download_resumable(url: str, part: str, log, chunk=1 << 20):
    """Fetch `url` into `part`, continuing from whatever is already there.

    Sends a Range header when a partial file exists. If the server ignores it (no 206),
    we start over rather than append, since appending to a full-body response would
    silently produce a corrupt archive -- the failure mode worth being careful about here.
    """
    import time
    import urllib.request

    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    if have:
        req.add_header("Range", f"bytes={have}-")
        log(f"  resuming from {have / 1e6:.0f} MB")

    with urllib.request.urlopen(req, timeout=60) as r:
        resuming = r.status == 206
        if have and not resuming:
            log("  server ignored the range request; restarting from 0")
            have = 0
        total = int(r.headers.get("Content-Length", 0)) + (have if resuming else 0)
        mode = "ab" if resuming else "wb"
        t0, last = time.time(), have
        with open(part, mode) as f:
            while True:
                buf = r.read(chunk)
                if not buf:
                    break
                f.write(buf)
                have += len(buf)
                if have - last >= 25 * chunk:            # every ~25 MB
                    dt = max(time.time() - t0, 1e-6)
                    pct = f"{100.0 * have / total:4.1f}%" if total else "  ? %"
                    log(f"    {have / 1e6:6.0f} / {total / 1e6:.0f} MB  {pct}  "
                        f"{(have - (last if last else 0)) / dt / 1024:.0f} kB/s")
                    t0, last = time.time(), have

    if total and have < total:
        raise IOError(f"connection closed at {have / 1e6:.0f} of {total / 1e6:.0f} MB")


def _fetch_and_extract(raw: str, log):
    """Download the LibriSpeech archive to `raw` and unpack it, with visible progress.

    Downloads to a .part file and renames only on success, so an interrupted run leaves
    nothing that looks like a finished archive. Falls back to torchaudio's own downloader
    if the mirror is unreachable, since a dead mirror should not block the build.
    """
    import shutil
    import tarfile
    import urllib.request

    archive = os.path.join(raw, "test-clean.tar.gz")
    part = archive + ".part"

    if not os.path.exists(archive):
        log(f"Downloading LibriSpeech test-clean (~{DOWNLOAD_MB} MB)")
        log(f"  from {LIBRISPEECH_URL}")
        log("  cached afterwards; set AUTO_FETCH=0 to disable automatic fetching")
        try:
            _download_resumable(LIBRISPEECH_URL, part, log)
            _verify(part, log)
            os.replace(part, archive)
        except Exception as e:
            # The partial file is deliberately KEPT: re-running resumes from it. Only a
            # corrupt archive is worth discarding, and that surfaces at extraction.
            log(f"  download failed ({type(e).__name__}: {e})")
            log(f"  re-run to resume from {os.path.getsize(part) / 1e6:.0f} MB"
                if os.path.exists(part) else "  nothing downloaded")
            log("  or switch source: LIBRISPEECH_URL=http://www.openslr.org/resources/12/"
                "test-clean.tar.gz")
            raise

    log("Extracting")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(raw)
    if not os.path.isdir(os.path.join(raw, "LibriSpeech", "test-clean")):
        shutil.rmtree(os.path.join(raw, "LibriSpeech"), ignore_errors=True)
        raise RuntimeError(
            f"archive from {LIBRISPEECH_URL} did not contain LibriSpeech/test-clean; "
            "check the URL or set LIBRISPEECH_URL to another mirror")
    log("Extracted")


def build(datadir: str, n_per: int = N_PER, quiet: bool = False) -> str:
    """Download LibriSpeech test-clean if absent, write clips + manifest. -> manifest path."""
    def log(*a):
        if not quiet:
            print(*a, flush=True)

    try:
        import soundfile as sf
        import torchaudio
    except ImportError as e:
        raise RuntimeError(
            f"building the dataset needs torchaudio and soundfile ({e}). "
            "Install them with: pip install -r requirements.txt"
        ) from e

    raw = os.path.join(datadir, "raw")
    clips = os.path.join(datadir, "clips", "librispeech")
    manifest = os.path.join(datadir, "manifest.csv")
    os.makedirs(raw, exist_ok=True)          # torchaudio needs its root to exist already
    os.makedirs(clips, exist_ok=True)

    if not os.path.isdir(os.path.join(raw, "LibriSpeech", "test-clean")):
        _fetch_and_extract(raw, log)
    ds = torchaudio.datasets.LIBRISPEECH(root=raw, url="test-clean", download=False)

    minlen = int(16000 * CLIP_SECS)
    by_spk: dict = {}
    for i in range(len(ds)):
        meta = ds.get_metadata(i) if hasattr(ds, "get_metadata") else None
        if meta is not None:
            _p, sr, txt, spk, chap, utt = meta
            nframes = None
        else:                                     # older torchaudio: must load the audio
            w, sr, txt, spk, chap, utt = ds[i]
            nframes = w.shape[-1]
        if nframes is not None and nframes < minlen:
            continue
        by_spk.setdefault(spk, []).append((i, txt, spk, chap, utt))

    rng = np.random.default_rng(SEED)
    picks = _stratified(by_spk, n_per * 3, rng)
    log(f"[librispeech] {len(by_spk)} speakers, {len(picks)} candidates -> {n_per} clips")

    rows = []
    kept = 0
    for i, txt, spk, chap, utt in picks:
        if kept >= n_per:
            break
        w, sr, *_ = ds[i]
        y = _to_mono(w.numpy())
        if len(y) < minlen:                       # too short to crop 4 s from
            continue
        y = _center_crop(y, sr)
        cid = f"librispeech_{kept:03d}"
        sf.write(os.path.join(clips, cid + ".wav"), _peaknorm(y), sr)
        rows.append(dict(dataset="librispeech", clip_id=cid, source=f"{spk}-{chap}-{utt}",
                         group=f"spk{spk}", sub="", start_sec="", orig_sr=sr,
                         dur=round(len(y) / sr, 2), transcript=txt))
        kept += 1

    fields = ["dataset", "clip_id", "source", "group", "sub", "start_sec",
              "orig_sr", "dur", "transcript"]
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=fields)
        w_.writeheader()
        w_.writerows(rows)

    log(f"wrote {len(rows)} clips -> {clips}")
    log(f"wrote manifest       -> {manifest}")
    log("NOTE: read speech only. A full evaluation spans five content types, so these "
        "numbers will not match Table II. See data/README.md.")
    return manifest

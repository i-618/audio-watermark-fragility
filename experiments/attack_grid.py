import csv
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src.adapters import ADAPTERS, align, bit_acc          # noqa: E402
from src.attacks import lowpass                             # noqa: E402
from src.metrics import pesq_wb                             # noqa: E402
from src.dataio import load_manifest, load_clip             # noqa: E402
from experiments.compute_fragility import (                 # noqa: E402
    stft, istft, sub_template, sub_attack, fit_footprint_timbre, ALPHAS, SECS)

MODELS = os.environ.get("MODELS", "audioseal,wavmark,silentcipher,dnn_awm,aware").split(",")
N_PER_DS = int(os.environ.get("N_PER_DS", "4"))
TRAIN_PER_DS = int(os.environ.get("TRAIN_PER_DS", "3"))
TEST_OFFSET = int(os.environ.get("TEST_OFFSET", str(TRAIN_PER_DS)))
PESQ_STOP = float(os.environ.get("PESQ_STOP", "3.5"))
OUT = os.environ.get("OUT_CSV", "attack_grid.csv")
SUMMARY = os.environ.get("SUMMARY_CSV", "attack_grid_summary.csv")
SWEEP_CSV = os.environ.get("SWEEP_CSV", "attack_grid_sweep.csv")  # every swept point
NFFT = 1024
SPEECH = {"librispeech", "vctk", "synthetic"}

NOTCH_BW = [500, 1000, 1500, 2000, 3000, 4000]        # Hz, band-stop widths
LOWPASS_CUT = [6000, 4000, 3000, 2500, 2000, 1500]    # Hz, band-sweep cutoffs


def log(*a):
    print(*a, flush=True)


def notch(y, sr, center, bw):
    """Band-stop: zero STFT magnitude bins in [center-bw/2, center+bw/2], keep phase."""
    S = stft(y)
    mag, ph = np.abs(S), np.angle(S)
    freqs = np.fft.rfftfreq(NFFT, 1.0 / sr)
    kill = (freqs >= center - bw / 2) & (freqs <= center + bw / 2)
    mag = mag.copy()
    mag[kill, :] = 0.0
    return istft(mag * np.exp(1j * ph), len(y))


def peak_band(host, wmk, sr):
    """Centre the notch on the band carrying most watermark residual energy."""
    d = np.abs(np.abs(stft(wmk)) - np.abs(stft(host))).mean(1)
    return float(np.fft.rfftfreq(NFFT, 1.0 / sr)[int(np.argmax(d))])


def main():
    by_ds = load_manifest()
    rows, sweep_rows = [], []
    for key in MODELS:
        if key not in ADAPTERS:
            log(f"  {key}: not in ADAPTERS, skip")
            continue
        try:
            wm = ADAPTERS[key]()
        except Exception as e:
            log(f"  {key}: FAILED to load ({type(e).__name__}: {str(e)[:70]}), skip")
            continue
        sr = wm.native_sr
        Ln = int(sr * SECS)
        rng = np.random.default_rng(0)
        train = [(d, p) for d in by_ds for p in by_ds[d][:TRAIN_PER_DS]]
        test = [(d, p) for d in by_ds
                for p in by_ds[d][TEST_OFFSET:TEST_OFFSET + N_PER_DS]]

        # One-off fits, shared by every clip (this is the attacker's setup cost).
        Tfix, Tad = sub_template(wm, sr, [load_clip(p, sr, Ln) for _d, p in train], rng)
        g0 = G = None
        try:
            g0, G = fit_footprint_timbre(wm, sr, train, Ln, rng)
        except Exception as e:
            log(f"  {key}: footprint fit unavailable ({type(e).__name__})")

        log(f"\n=== {key}  sr={sr}  clips={len(test)} ===")
        t0 = time.time()
        for ci, (ds, p) in enumerate(test, 1):
            x = load_clip(p, sr, Ln)
            msg = wm.random_msg(rng)
            tb = wm.msg_to_bits(msg)
            host, y = align(x, wm.embed(x, msg))
            clean = bit_acc(wm.decode(y)[1], tb)
            ctr = peak_band(host, y, sr)

            # Each family: sweep, keep the most damaging point that stays transparent.
            fams = {
                "template_subtraction": [(a, lambda a=a: sub_attack(y, "fixed", a, Tfix, Tad))
                                         for a in ALPHAS],
                "rms_adaptive_subtraction": [(a, lambda a=a: sub_attack(y, "rms_adaptive", a, Tfix, Tad))
                                             for a in ALPHAS],
                "band_stop": [(bw, lambda bw=bw: notch(y, sr, ctr, bw)) for bw in NOTCH_BW],
                "band_sweep": [(c, lambda c=c: lowpass(y, c, sr)) for c in LOWPASS_CUT],
            }
            if G is not None:
                fams["estimation_subtraction"] = [
                    (a, lambda a=a: istft(
                        np.maximum(np.abs(stft(y)) - a * g0[:, None], 0.0)
                        * np.exp(1j * np.angle(stft(y))), len(y)))
                    for a in ALPHAS]

            # Record EVERY swept point. Selecting the strength that minimises bit-accuracy
            # needs the decoder, which the threat model denies the attacker (the
            # decoder is never called by the attack). That rule is an ORACLE upper bound and
            # is biased low -- a per-clip minimum over several strengths is a winner's curse.
            # The attacker-realizable rule is: take the STRONGEST attack that still measures
            # transparent, since PESQ needs only the two signals the attacker already holds.
            # Both are emitted so the difference is visible rather than assumed away.
            for fam, cands in fams.items():
                pts = []
                for order, (strength, fn) in enumerate(cands):
                    try:
                        att = align(fn(), y)[0]
                    except Exception:
                        continue
                    q = pesq_wb(y, att, sr)
                    det, bits = wm.decode(att)
                    a_ = bit_acc(bits, tb) if bits is not None else 50.0
                    pts.append({"order": order, "strength": strength, "bit_acc": a_,
                                "det": int(bool(det)), "pesq": float(q)})
                    if SWEEP_CSV:
                        sweep_rows.append({"model": key, "attack": fam, "dataset": ds,
                                           "clip_idx": ci, **pts[-1]})
                ok = [p for p in pts if np.isfinite(p["pesq"]) and p["pesq"] >= PESQ_STOP]
                if ok:
                    real = max(ok, key=lambda p: p["order"])       # strongest transparent
                    orac = min(ok, key=lambda p: p["bit_acc"])     # oracle lower bound
                    rec = {"bit_acc": real["bit_acc"], "det": real["det"],
                           "pesq": real["pesq"], "strength": real["strength"],
                           "oracle_bit_acc": orac["bit_acc"], "oracle_det": orac["det"]}
                else:
                    nan = float("nan")
                    rec = {"bit_acc": nan, "det": nan, "pesq": nan, "strength": nan,
                           "oracle_bit_acc": nan, "oracle_det": nan}
                rows.append({"model": key, "attack": fam, "dataset": ds, "clip_idx": ci,
                             "clean_acc": round(clean, 2), **rec})
            if ci % 5 == 0 or ci == len(test):
                el = time.time() - t0
                log(f"    {ci}/{len(test)}  {el/ci:.1f}s/clip  "
                    f"ETA {(el/ci)*(len(test)-ci)/60:.1f}m")

        with open(os.path.join(ROOT, "results", OUT), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if SWEEP_CSV and sweep_rows:
            with open(os.path.join(ROOT, "results", SWEEP_CSV), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(sweep_rows[0]))
                w.writeheader()
                w.writerows(sweep_rows)

    # summary grid
    import statistics as st
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[(r["model"], r["attack"])].append(r)
    summ = []
    for (m, a), rs in sorted(agg.items()):
        acc = [r["bit_acc"] for r in rs if np.isfinite(r["bit_acc"])]
        orc = [r["oracle_bit_acc"] for r in rs if np.isfinite(r.get("oracle_bit_acc", float("nan")))]
        summ.append({"model": m, "attack": a, "n": len(rs), "n_transparent": len(acc),
                     "bit_acc": round(st.mean(acc), 2) if acc else "",
                     "oracle_bit_acc": round(st.mean(orc), 2) if orc else "",
                     "det": round(st.mean([r["det"] for r in rs if np.isfinite(r["det"])]), 3) if acc else "",
                     "pesq": round(st.mean([r["pesq"] for r in rs if np.isfinite(r["pesq"])]), 3) if acc else ""})
    with open(os.path.join(ROOT, "results", SUMMARY), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    log(f"\n=== GRID: mean bit-acc at speech PESQ >= {PESQ_STOP} (lower = better removal) ===")
    atks = sorted({s["attack"] for s in summ})
    log("  %-14s " % "scheme" + "".join(f"{a[:13]:>15s}" for a in atks))
    for m in MODELS:
        cells = ""
        for a in atks:
            hit = [s for s in summ if s["model"] == m and s["attack"] == a]
            cells += f"{(str(hit[0]['bit_acc']) if hit and hit[0]['bit_acc'] != '' else '--'):>15s}"
        if any(s["model"] == m for s in summ):
            log(f"  {m:<14s} {cells}")
    log(f"\n-> results/{OUT}, results/{SUMMARY}")


if __name__ == "__main__":
    main()

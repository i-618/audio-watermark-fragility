"""The four pair-only structural probes. No attack is run; the decoder is never called.

Each probe is named for the structural quantity it measures, not the attack it predicts, so
the diagnosis is non-circular.

  Concentration   spectral concentration of the residual        -> band-stop notch
  Coherence       cross-band replication of the message         -> band-sweep
  Estimability    host-independent magnitude template           -> template subtraction
  Linearity       additivity of the embedding in payload bits   -> estimation subtraction

Writes results/paper_probes.csv (one row per scheme, with bootstrap 95% CI half-widths) and
results/paper_probes_per_clip.csv. Progress, elapsed and ETA go to results/paper_probes.log.

    MODELS=audioseal,wavmark python -m experiments.run_probes

Env: MODELS  N_PER_DS(20)  SKIP(3)  SECS(4)  M_RED(14)  K_BANDS(8)  KTOP(2)  M_AVG(3)
     C_CTX(3)  K_BITS(6)  BOOT(1000)
"""
import os, sys, csv, time, warnings, numpy as np
warnings.filterwarnings("ignore")
import librosa

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from src.adapters import ADAPTERS, align, available
from src.dataio import load_manifest, load_clip

RES = os.path.join(ROOT, "results"); os.makedirs(RES, exist_ok=True)
OUT = os.path.join(RES, os.environ.get("OUT_CSV", "paper_probes.csv"))
PERCLIP = os.path.join(RES, os.environ.get("PERCLIP_CSV", "paper_probes_per_clip.csv"))
BOOT = int(os.environ.get("BOOT", "1000"))          # bootstrap resamples for the per-model-mean CI
LOGF = open(os.path.join(RES, "paper_probes.log"), "a", encoding="utf-8")
def log(*a):
    m = " ".join(str(x) for x in a); print(m, flush=True); LOGF.write(m + "\n"); LOGF.flush()

MODELS = [m for m in os.environ.get("MODELS", ",".join(available())).split(",") if m]
N_PER_DS = int(os.environ.get("N_PER_DS", "20"))    # test clips per content type
SKIP = int(os.environ.get("SKIP", "3"))             # skip the attack-fitting clips (see data/README.md)
SECS = float(os.environ.get("SECS", "4"))
# Coherence params: M=14, K=8, ktop=2 -> chance 0.143
M_RED = int(os.environ.get("M_RED", "14")); K_BANDS = int(os.environ.get("K_BANDS", "8"))
KTOP = int(os.environ.get("KTOP", "2"))
# estimability params
M_AVG = int(os.environ.get("M_AVG", "3")); TNFFT, THOP = 1024, 256
# linearity params
C_CTX = int(os.environ.get("C_CTX", "3")); K_BITS = int(os.environ.get("K_BITS", "6"))
NFFT, HOP, EPS = 512, 128, 1e-8


# ------------------------------- concentration (per clip) -------------------------------
def concentration_clip(h, y, sr):
    r = (y - h).astype(np.float64); P = np.abs(np.fft.rfft(r)) ** 2
    bw = max(1, len(P) // 16)
    return float(max(P[i:i + bw].sum() for i in range(0, len(P) - bw, bw)) / (P.sum() + EPS))


# ------------------------- coherence (per clip, avg) --------------------------
def coherence_clip(wm, x, rng):
    X = []
    for _ in range(M_RED):
        msg = wm.random_msg(rng); h, y = align(x, wm.embed(x, msg))
        Z = librosa.stft(np.ascontiguousarray((y - h).astype(np.float32)), n_fft=NFFT, hop_length=HOP)
        X.append(np.abs(Z).mean(1))
    F = min(len(v) for v in X); X = np.array([v[:F] for v in X])           # [M,F]
    D = X - X.mean(0, keepdims=True)                                       # message-dependent variation
    sv = np.linalg.svd(D, compute_uv=False); s2 = sv ** 2
    msg_frac = float(s2[:KTOP].sum() / (s2.sum() + EPS))
    edges = np.linspace(0, F, K_BANDS + 1).astype(int)
    be = np.array([np.linalg.norm(D[:, edges[b]:edges[b + 1]]) for b in range(K_BANDS)])
    live = [b for b in range(K_BANDS) if be[b] > 1e-6 * be.max()]; U = {}
    for b in live:
        Ub, _, _ = np.linalg.svd(D[:, edges[b]:edges[b + 1]], full_matrices=False)
        U[b] = Ub[:, :min(KTOP, Ub.shape[1])]
    al = []
    for ii in range(len(live)):
        for jj in range(ii + 1, len(live)):
            Ui, Uj = U[live[ii]], U[live[jj]]; kk = min(Ui.shape[1], Uj.shape[1])
            al.append(float(np.sum((Ui[:, :kk].T @ Uj[:, :kk]) ** 2) / kk))
    return (float(np.mean(al)) if al else np.nan), msg_frac, len(live)


# --------------------- estimability (per model) ------------------------
def footprint(wm, x, sr, rng):
    """unit magnitude-residual footprint v[f] and unit host envelope he[f] (for host-projection)."""
    acc = None; he = None
    for _ in range(M_AVG):
        msg = wm.random_msg(rng); h, y = align(x, wm.embed(x, msg))
        H = np.abs(librosa.stft(np.ascontiguousarray(h.astype(np.float32)), n_fft=TNFFT, hop_length=THOP))
        Y = np.abs(librosa.stft(np.ascontiguousarray(y.astype(np.float32)), n_fft=TNFFT, hop_length=THOP))
        T = min(H.shape[1], Y.shape[1]); env = np.abs(Y[:, :T] - H[:, :T]).mean(1)
        acc = env if acc is None else acc + env
        if he is None: he = H.mean(1)
    v = acc / M_AVG
    return v / (np.linalg.norm(v) + EPS), he / (np.linalg.norm(he) + EPS)


def estimability(footprints):
    L = min(min(len(v) for v, _ in footprints), min(len(h) for _, h in footprints))
    M = np.array([v[:L] for v, _ in footprints]); HE = np.array([h[:L] for _, h in footprints])
    iu = np.triu_indices(len(footprints), 1)
    Hbar = HE.mean(0); Hbar = Hbar / (np.linalg.norm(Hbar) + EPS)
    R = M - np.outer(M @ Hbar, Hbar); Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + EPS)
    estimability_hp = float(np.mean((Rn @ Rn.T)[iu]))
    univ_raw = float(np.mean((M @ M.T)[iu]))
    return estimability_hp, univ_raw


# ----------------------------- linearity (per clip) ---------------------------
def linearity_clip(wm, x, rng):
    nbits = len(wm.msg_to_bits(wm.random_msg(rng)))
    K = min(K_BITS, nbits); positions = rng.choice(nbits, size=K, replace=False)
    per_bit = {int(i): [] for i in positions}
    for _ in range(C_CTX):
        base = wm.msg_to_bits(wm.random_msg(rng)).astype(np.uint8).copy()
        y0 = np.asarray(wm.embed(x, wm.bits_to_msg(base)), np.float32)
        for i in positions:
            fb = base.copy(); fb[i] ^= 1
            yi = np.asarray(wm.embed(x, wm.bits_to_msg(fb)), np.float32)
            n = min(len(y0), len(yi)); per_bit[int(i)].append(yi[:n] - y0[:n])
    cos_bits = []
    for deltas in per_bit.values():
        cc = []
        for a in range(len(deltas)):
            for b in range(a + 1, len(deltas)):
                u, v = deltas[a], deltas[b]; n = min(len(u), len(v))
                den = np.linalg.norm(u[:n]) * np.linalg.norm(v[:n])
                if den > EPS: cc.append(abs(float(np.dot(u[:n], v[:n]) / den)))
        if cc: cos_bits.append(float(np.mean(cc)))
    return (float(np.mean(cos_bits)) if cos_bits else np.nan), nbits


def _ci(vals, rng, kind="scalar", fps=None):
    """Bootstrap 95%-CI half-width of a per-model statistic over clips.
    kind='scalar': statistic is the clip-mean of vals.
    kind='univ'  : statistic is estimability recomputed on the resampled footprints."""
    n = len(vals) if kind == "scalar" else len(fps)
    if n < 2: return float("nan")
    boots = []
    for _ in range(BOOT):
        idx = rng.integers(0, n, n)
        if kind == "scalar":
            boots.append(float(np.nanmean(np.asarray(vals)[idx])))
        else:
            boots.append(estimability([fps[i] for i in idx])[0])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float((hi - lo) / 2.0)


def compute_row(key, jams, reds, mfs, lbs, bas, fps, nb, ntot, chance, bo_seed=7):
    """Per-model probe row from pooled per-clip quantities and footprints."""
    estimability_hp, univ_raw = estimability(fps)
    bo = np.random.default_rng(bo_seed)
    redmean = float(np.nanmean(reds))
    return dict(model=key, concentration=round(float(np.mean(jams)), 4),
                coherence=round(redmean, 4),
                estimability=round(estimability_hp, 4),
                linearity=round(float(np.nanmean(bas)), 4),
                concentration_ci=round(_ci(jams, bo), 4), coherence_ci=round(_ci(reds, bo), 4),
                estimability_ci=round(_ci(None, bo, kind="univ", fps=fps), 4), linearity_ci=round(_ci(bas, bo), 4),
                estimability_raw=round(univ_raw, 4),
                coherence_excess=round(redmean - chance, 4),
                msg_frac=round(float(np.mean(mfs)), 4),
                live_bands=round(float(np.mean(lbs)), 1), nbits=nb, n_clips=ntot)


def main():
    by_ds = load_manifest()
    # Seeds are tied to the clip index, not the loop position, so a subset of clips gives
    # the same per-clip values as the full run.
    idx_paths = list(enumerate([p for ds in by_ds for p in by_ds[ds][SKIP:SKIP + N_PER_DS]], 1))
    chance = KTOP / M_RED
    log(f"\n===== PROBES  models={len(MODELS)}  clips={len(idx_paths)}  "
        f"M_RED={M_RED} K={K_BANDS} ktop={KTOP} (coherence chance~{chance:.3f})  M_AVG={M_AVG} "
        f"C_CTX={C_CTX} K_BITS={K_BITS} =====")
    cols = ["model", "concentration", "coherence", "estimability", "linearity",
            "concentration_ci", "coherence_ci", "estimability_ci", "linearity_ci",                     # bootstrap 95%-CI half-widths
            "estimability_raw", "coherence_excess", "msg_frac", "live_bands", "nbits", "n_clips"]
    pcols = ["model", "clip_id", "concentration", "coherence", "linearity", "msg_frac"]
    out, perclip = [], []
    if os.path.exists(OUT):                                    # preserve other models' rows
        out = [r for r in csv.DictReader(open(OUT)) if r["model"] not in [m.strip() for m in MODELS]]
    if os.path.exists(PERCLIP):
        perclip = [r for r in csv.DictReader(open(PERCLIP)) if r["model"] not in [m.strip() for m in MODELS]]
    for key in MODELS:
        key = key.strip()
        if key not in ADAPTERS: log(f"  {key}: not in ADAPTERS, skip"); continue
        t0 = time.time()
        try:
            wm = ADAPTERS[key](); sr = wm.native_sr; Ln = int(sr * SECS); ntot = len(idx_paths)
            jams, reds, mfs, lbs, bas = [], [], [], [], []; fps = []; cids = []; gidxs = []; nb = None
            for li, (gj, p) in enumerate(idx_paths, 1):         # li = local progress counter; gj = global seed
                cid = os.path.splitext(os.path.basename(p))[0]; cids.append(cid); gidxs.append(gj)
                x = load_clip(p, sr, Ln)
                rng = np.random.default_rng(gj)
                msg = wm.random_msg(rng); h, y = align(x, wm.embed(x, msg)); jm = concentration_clip(h, y, sr); jams.append(jm)
                r, mf, lb = coherence_clip(wm, x, np.random.default_rng(1000 + gj))
                reds.append(r); mfs.append(mf); lbs.append(lb)                # keep NaN to stay clip-aligned
                fps.append(footprint(wm, x, sr, np.random.default_rng(3000 + gj)))
                ba, nb = linearity_clip(wm, x, np.random.default_rng(2000 + gj)); bas.append(ba)
                perclip.append(dict(model=key, clip_id=cid, concentration=round(jm, 4),
                                    coherence=("" if np.isnan(r) else round(r, 4)),
                                    linearity=("" if np.isnan(ba) else round(ba, 4)), msg_frac=round(mf, 4)))
                if li % 2 == 0 or li == ntot:
                    el = time.time() - t0; rate = el / li
                    log(f"    [{key}] {li}/{ntot}  {rate:.1f}s/clip  elapsed {el/60:.1f}m  ETA {rate*(ntot-li)/60:.1f}m")
            row = compute_row(key, jams, reds, mfs, lbs, bas, fps, nb, ntot, chance)
            out.append(row)
            log(f"  DONE {key}: concentration={row['concentration']:.3f}+-{row['concentration_ci']:.3f} "
                f"coherence={row['coherence']:.3f}+-{row['coherence_ci']:.3f} "
                f"estimability={row['estimability']:.3f}+-{row['estimability_ci']:.3f} "
                f"linearity={row['linearity']:.3f}+-{row['linearity_ci']:.3f}  ({time.time()-t0:.0f}s)")
            with open(OUT, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out)
            with open(PERCLIP, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=pcols); w.writeheader(); w.writerows(perclip)
        except Exception as e:
            log(f"  {key}: ERROR {type(e).__name__}: {e}")
    log(f"\nDONE -> {OUT}  ({len(out)} models);  per-clip -> {PERCLIP}")


if __name__ == "__main__":
    main()

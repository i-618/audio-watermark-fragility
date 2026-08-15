import os, sys, csv, time, warnings, numpy as np, librosa
warnings.filterwarnings("ignore")
def log(*a): print(*a, flush=True)

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from src.adapters import ADAPTERS, align, bit_acc
from src.metrics import pesq_wb
from src.dataio import load_manifest, load_clip

RESDIR = os.path.join(ROOT, "results"); FIGDIR = os.path.join(ROOT, "figures"); os.makedirs(FIGDIR, exist_ok=True)
NFFT, HOP, EPS = 1024, 256, 1e-8
SECS = float(os.environ.get("SECS", "4")); CHANCE = 50.0
TRAIN_PER_DS = int(os.environ.get("TRAIN_PER_DS", "3"))
N_PER_DS = int(os.environ.get("N_PER_DS", "10"))
ALPHAS = [1.0, 2.0, 4.0, 6.0, 8.0, 12.0]
# TIMBRE attack driver: "surrogate" = decoder-logit min-norm (needs wm.tw); "footprint" = ENCODER-ONLY
# Black-box footprint subtraction: fit g0,G decoder-free,
# per-clip decoder-free readout s_hat, subtract d=-(g0+G.(2s-1)) from every frame's magnitude.
TIMBRE_ATTACK = os.environ.get("TIMBRE_ATTACK", "surrogate")
FP_ALPHAS = [float(x) for x in os.environ.get("FP_ALPHAS", "0.5,1,1.5,2,3,4").split(",")]  # footprint over-subtraction knob
LAM_G = float(os.environ.get("LAM_G", "1e-2"))         # ridge for the g0/G footprint fit
R_READ = int(os.environ.get("R_READ", "1"))            # readout context repeats (per-bit cost = 2*R_READ embeds)
DROP_METHODS = set(m for m in os.environ.get("DROP_METHODS", "").split(",") if m)   # ablation: skip variants
PROG = int(os.environ.get("PROG", "10"))               # within-model progress log every PROG clips
# matched method(s) per model; latent/gap models try both subtraction variants. timbre uses the surrogate.
SUBTRACT = {"wavmark": ("fixed",), "silentcipher": ("rms_adaptive",), "audioseal": ("fixed",),
            "alignmark": ("fixed", "rms_adaptive"), "wmcodec": ("fixed", "rms_adaptive"),
            "dnn_awm": ("fixed", "rms_adaptive"),
            "voicemark": ("fixed", "rms_adaptive"), "aware": ("fixed", "rms_adaptive"),
            "audiowmark": ("fixed", "rms_adaptive")}
MODELS = os.environ.get("MODELS", ",".join(list(SUBTRACT) + ["timbre"])).split(",")
PLOT = os.environ.get("PLOT", "1") not in ("0", "", "false")        # WSL run sets PLOT=0 (no matplotlib)
FRAGCSV = os.path.join(RESDIR, os.environ.get("OUT_CSV", "fragility.csv"))
FRAGCLIP = os.path.join(RESDIR, os.environ.get("OUT_CLIP", "fragility_per_clip.csv"))   # per-clip, for bootstrap CIs
stft = lambda y: librosa.stft(np.ascontiguousarray(y), n_fft=NFFT, hop_length=HOP)
istft = lambda S, n: librosa.istft(S, hop_length=HOP, length=n).astype(np.float32)
frms = lambda m: np.sqrt((m ** 2).mean(0) + EPS)
_trapz = getattr(np, "trapezoid", None) or np.trapz       # np>=2.0 renamed trapz -> trapezoid (WSL venv)


def fragility(points, clean_acc):
    """points: list of (pesq, acc) under attack. Returns fragility in [0,1] (1=fragile)."""
    pts = [(4.64, clean_acc)] + points                            # include the clean (no-attack) point
    qh = np.clip([(q - 1.0) / 3.5 for q, _ in pts], 0, 1)
    den = max(clean_acc - CHANCE, 1e-6)
    ah = np.clip([(a - CHANCE) / den for _, a in pts], 0, 1)
    qs = np.linspace(0, 1, 51)
    astar = np.array([min([ah[i] for i in range(len(qh)) if qh[i] >= q], default=1.0) for q in qs])
    return float(1.0 - _trapz(astar, qs))


def sub_template(wm, sr, clips, rng):
    sF = sA = None; cnt = 0
    for x in clips:
        h, y = align(x, wm.embed(x, wm.random_msg(rng)))
        C, W = np.abs(stft(h)), np.abs(stft(y)); T = min(C.shape[1], W.shape[1])
        env = np.abs(W[:, :T] - C[:, :T]); rms = frms(C[:, :T])
        if sF is None: sF = np.zeros(C.shape[0]); sA = np.zeros(C.shape[0])
        sF += env.mean(1); sA += (env / (rms[None, :] + EPS)).mean(1); cnt += 1
    return sF / cnt, sA / cnt


def sub_attack(y, meth, a, Tfix, Tad):
    S = stft(y); mag, ph = np.abs(S), np.angle(S); Tt = mag.shape[1]
    sub = (a * Tfix)[:, None] * np.ones((1, Tt)) if meth == "fixed" else a * Tad[:, None] * frms(mag)[None, :]
    return istft(np.maximum(mag - sub, 0.0) * np.exp(1j * ph), len(y))


def fit_surrogate_timbre(wm, sr, train_paths, Ln, rng):
    logit = lambda y: np.asarray(wm.tw.decode_watermark(np.asarray(y, np.float32), sample_rate=sr,
                                                        return_logits=True)[1], np.float64)
    mm = lambda y: np.abs(stft(y)).mean(1)
    X, Y, cl = [], [], []
    for _ds, p in train_paths:
        x = load_clip(p, sr, Ln); c = logit(x); cl.append(c); mc = mm(x)
        for _ in range(10):
            msg = wm.random_msg(rng); h, y = align(x, wm.embed(x, msg))
            X.append(mm(y) - mc); Y.append(logit(y) - c)
    X, Y = np.asarray(X), np.asarray(Y); F = X.shape[1]
    M = np.linalg.solve(X.T @ X + 1e-3 * np.eye(F), X.T @ Y).T
    return M, np.mean(cl, 0), logit, mm


def fit_footprint_timbre(wm, sr, train_paths, Ln, rng):
    """ENCODER-ONLY (decoder-free) footprint basis: regress Delta-meanmag on +/-1 bits over the attacker's
    own audio. intercept = g0[F] (msg-independent carrier), slopes = G[F,nbits] (per-bit directions).
    """
    mm = lambda y: np.abs(stft(y)).mean(1)
    D, Sb = [], []
    for _ds, p in train_paths:
        x = load_clip(p, sr, Ln); mmx = mm(x)
        for _ in range(10):
            m = wm.random_msg(rng); h, y = align(x, wm.embed(x, m))
            D.append(mm(y) - mmx); Sb.append(2.0 * np.asarray(m, np.float64) - 1.0)
    D, Sb = np.asarray(D), np.asarray(Sb); nb = Sb.shape[1]
    A = np.concatenate([np.ones((len(Sb), 1)), Sb], 1)                 # [N, 1+nbits]
    coef = np.linalg.solve(A.T @ A + LAM_G * np.eye(1 + nb), A.T @ D)
    return coef[0], coef[1:].T                                         # g0[F], G[F, nbits]


def readout_timbre(wm, sr, y, G, rng):
    """Decoder-free idempotency readout of the target's bits s_hat (0/1): for each bit, re-embed y with the
    bit forced to 1 vs 0 and pick whichever leaves the smaller footprint along G[:,k] (already present)."""
    mm = lambda z: np.abs(stft(z)).mean(1)
    mm_y = mm(y); nb = G.shape[1]; s_hat = np.zeros(nb, np.uint8)
    ctxs = [np.asarray(wm.random_msg(rng), np.uint8) for _ in range(R_READ)]
    for k in range(nb):
        c1 = c0 = 0.0
        for ctx in ctxs:
            m1 = ctx.copy(); m1[k] = 1; m0 = ctx.copy(); m0[k] = 0
            c1 += abs((mm(align(wm.embed(y, m1), y)[0]) - mm_y) @ G[:, k])
            c0 += abs((mm(align(wm.embed(y, m0), y)[0]) - mm_y) @ G[:, k])
        s_hat[k] = 1 if c1 < c0 else 0
    return s_hat


def main():
    by_ds = load_manifest(); dsets = list(by_ds)
    # TEST_OFFSET decouples the test window from the fit size, so a fit-pair sweep (sample-efficiency)
    # holds the SAME held-out test clips while only #pairs varies. Default = TRAIN_PER_DS (back-compat).
    TEST_OFFSET = int(os.environ.get("TEST_OFFSET", str(TRAIN_PER_DS)))
    train_paths = [(ds, p) for ds in by_ds for p in by_ds[ds][:TRAIN_PER_DS]]
    test_paths = [(ds, p) for ds in by_ds for p in by_ds[ds][TEST_OFFSET:TEST_OFFSET + N_PER_DS]]
    rows = {}; clip_rows = []
    if os.path.exists(FRAGCSV):                                # RESUME: keep models already computed
        for r in csv.DictReader(open(FRAGCSV)):
            rows[r["model"]] = {k: float(r[k]) for k in r if k != "model"}
        log(f"resume: {len(rows)} models already in fragility.csv ({list(rows)})")
    for key in MODELS:
        if key not in ADAPTERS:
            log(f"  {key}: SKIP (not in ADAPTERS)"); continue
        if key in rows:
            log(f"  {key}: already done, skip"); continue
        t0 = time.time(); wm = ADAPTERS[key](); sr = wm.native_sr; Ln = int(sr * SECS); rng = np.random.default_rng(0)
        is_timbre = (key == "timbre")
        is_footprint = is_timbre and TIMBRE_ATTACK == "footprint"
        alphas = FP_ALPHAS if is_footprint else ALPHAS
        if is_footprint:
            g0, G = fit_footprint_timbre(wm, sr, train_paths, Ln, rng)
            log(f"    {key}: encoder-only footprint basis g0{g0.shape} G{G.shape} "
                f"(decoder-free; readout 2*{R_READ}*{G.shape[1]} embeds/clip)")
        elif is_timbre:
            if not hasattr(wm, "tw"):
                log(f"  {key}: no .tw, skip"); continue
            M, c, logit, mm = fit_surrogate_timbre(wm, sr, train_paths, Ln, rng)
            def atk(y, a):
                S = stft(y); mag, ph = np.abs(S), np.angle(S); W = mag.mean(1) + EPS
                d = (W[:, None] * M.T) @ np.linalg.solve((M * W[None, :]) @ M.T + 1e-2 * np.eye(M.shape[0]),
                                                          -(logit(y) - c))
                return istft(np.maximum(mag + a * d[:, None], 0.0) * np.exp(1j * ph), len(y))
        else:
            Tfix, Tad = sub_template(wm, sr, [load_clip(p, sr, Ln) for _d, p in train_paths], rng)
            meths = tuple(m for m in SUBTRACT[key] if m not in DROP_METHODS)   # DROP_METHODS for ablation
        per_ds = {d: [] for d in dsets}; ntot = len(test_paths)
        for ci, (ds, p) in enumerate(test_paths, 1):
            x = load_clip(p, sr, Ln); msg = wm.random_msg(rng); tb = wm.msg_to_bits(msg)
            h, y = align(x, wm.embed(x, msg)); _, b0 = wm.decode(y); clean = bit_acc(b0, tb)
            if is_footprint:                                       # per-clip decoder-free readout + fixed shift
                s_hat = readout_timbre(wm, sr, y, G, rng); d_fp = -(g0 + G @ (2.0 * s_hat.astype(float) - 1.0))
                Sy = stft(y); magy, phy = np.abs(Sy), np.angle(Sy)
            pts = []
            for a in alphas:
                if is_footprint:
                    att_fp = istft(np.maximum(magy + a * d_fp[:, None], 0.0) * np.exp(1j * phy), len(y))
                    cands = [align(att_fp, y)[0]]
                elif is_timbre:
                    cands = [align(atk(y, a), y)[0]]
                else:
                    cands = [align(sub_attack(y, m, a, Tfix, Tad), y)[0] for m in meths]
                # Emit EVERY (method, alpha) as its own frontier point. The metric is
                # a*(q)=min accuracy over ALL attacks with quality>=q, so every candidate must be visible;
                # pre-selecting one per alpha by accuracy discards high-quality points and can wrongly LOWER
                # fragility for any method whose quality/removal trade-off differs across the swept variants.
                for att in cands:
                    acc = bit_acc(wm.decode(att)[1], tb); pq = pesq_wb(y, att, sr)
                    pts.append((pq, acc))
            fr = fragility(pts, clean); per_ds[ds].append(fr)
            # per-clip dump for bootstrap CIs; clean_acc disambiguates "more fragile" from "weaker embedding"
            clip_rows.append([key, ds, ci, round(fr, 4), round(clean, 4)])
            if ci % PROG == 0 or ci == ntot:                               # progress log for the long run
                el = time.time() - t0; rate = el / ci; eta = rate * (ntot - ci)
                log(f"    {key:13} {ci:3}/{ntot} clips  {rate:.1f}s/clip  elapsed {el/60:.1f}m  "
                    f"ETA {eta/60:.1f}m")
        rows[key] = {d: float(np.mean(per_ds[d])) if per_ds[d] else np.nan for d in dsets}
        rows[key]["overall"] = float(np.nanmean([v for d in dsets for v in per_ds[d]]))
        log(f"  {key:13} fragility {rows[key]['overall']:.2f}  "
            + " ".join(f"{d[:4]}:{rows[key][d]:.2f}" for d in dsets) + f"  ({time.time()-t0:.0f}s)")

    # ---- write csv (all models: resumed + new) ----
    with open(FRAGCSV, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model"] + dsets + ["overall"])
        for k in rows: w.writerow([k] + [round(rows[k][d], 3) for d in dsets] + [round(rows[k]["overall"], 3)])
    # ---- append per-clip fragility (header once); each runner appends its own models ----
    if clip_rows:
        newfile = not os.path.exists(FRAGCLIP)
        with open(FRAGCLIP, "a", newline="") as f:
            w = csv.writer(f)
            if newfile: w.writerow(["model", "dataset", "clip_idx", "fragility", "clean_acc"])
            w.writerows(clip_rows)
        log(f"  per-clip fragility -> {FRAGCLIP} (+{len(clip_rows)} rows)")
    if not PLOT:
        log(f"DONE (no plot) -> {FRAGCSV}"); return

    # ---- heatmap ----
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    order = sorted(rows, key=lambda k: -rows[k]["overall"])
    cols = dsets + ["overall"]; Mtx = np.array([[rows[k][c] for c in cols] for k in order])
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(order) + 1.5))
    # cividis: perceptually-uniform + colorblind-safe (CVD-engineered). dark=robust(0), light=fragile(1).
    im = ax.imshow(Mtx, cmap="cividis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[:7] for c in cols], rotation=30, ha="right")
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    for i in range(len(order)):
        for j in range(len(cols)):
            ax.text(j, i, f"{Mtx[i,j]:.2f}", ha="center", va="center", fontsize=8,
                    color="black" if Mtx[i, j] > 0.55 else "white")   # light cells (high) -> black text
    ax.set_title("Watermark fragility (1=removed transparently, 0=robust)\nthreshold-free; energy/magnitude attacks")
    fig.colorbar(im, ax=ax, fraction=0.046, label="fragility")
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, "fragility_heatmap.png"), dpi=130)
    log(f"DONE -> results/fragility.csv, figures/fragility_heatmap.png")


if __name__ == "__main__":
    main()

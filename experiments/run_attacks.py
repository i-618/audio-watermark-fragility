import os, sys, csv, time, warnings, numpy as np, librosa, soundfile as sf
warnings.filterwarnings("ignore")
def log(*a): print(*a, flush=True)

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from src.adapters import ADAPTERS, align, bit_acc
from src.metrics import pesq_wb
from src.dataio import load_manifest, load_clip

RESDIR = os.path.join(ROOT, "results")
PAIRDIR = os.path.join(RESDIR, os.environ.get("PAIRDIR_NAME", "break_pairs"))
OUTCSV = os.path.join(RESDIR, os.environ.get("OUT_CSV", "break_pairs.csv"))
TRAIN_PER_DS = int(os.environ.get("TRAIN_PER_DS", "3"))   # stratified template fit (3 x 5 datasets = 15)
N_PER_DS = int(os.environ.get("N_PER_DS", "20"))          # stratified test clips per dataset (x5 datasets)
NFFT, HOP, EPS = 1024, 256, 1e-8
SECS = float(os.environ.get("SECS", "4"))
# (methods to TRY, alpha grid gentle->harsh) per model. Core 4 use their known matched method; the gap
# models try BOTH subtraction variants so each clip-set self-classifies: removed -> break row;
# never removed -> robustness ANCHOR (we keep the best dent, like VoiceMark). Probes predict the latent
# marks (AlignMark, WMCodec) resist magnitude subtraction -> anchors; we verify rather than assume.
GRID = [2, 4, 6, 8, 12]
BREAKS = {"wavmark": (("fixed",), GRID),
          "silentcipher": (("rms_adaptive",), GRID),
          "audioseal": (("fixed",), GRID),
          "alignmark": (("fixed", "rms_adaptive"), GRID),
          "wmcodec": (("fixed", "rms_adaptive"), GRID),
          "dnn_awm": (("fixed", "rms_adaptive"), GRID),
          "voicemark": (("fixed", "rms_adaptive"), GRID),
          "aware": (("fixed", "rms_adaptive"), GRID)}
TRUST = 70.0
MODELS = os.environ.get("MODELS", ",".join(BREAKS)).split(",")

stft = lambda y: librosa.stft(np.ascontiguousarray(y), n_fft=NFFT, hop_length=HOP)
istft = lambda S, n: librosa.istft(S, hop_length=HOP, length=n).astype(np.float32)
frms = lambda mag: np.sqrt((mag ** 2).mean(0) + EPS)


def fit_template(wm, sr, clips, rng):
    sF = sA = None; cnt = 0
    for x in clips:
        h, y = align(x, wm.embed(x, wm.random_msg(rng)))
        C, W = np.abs(stft(h)), np.abs(stft(y)); T = min(C.shape[1], W.shape[1])
        C, W = C[:, :T], W[:, :T]; env = np.abs(W - C); rms = frms(C)
        if sF is None: sF = np.zeros(C.shape[0]); sA = np.zeros(C.shape[0])
        sF += env.mean(1); sA += (env / (rms[None, :] + EPS)).mean(1); cnt += 1
    return sF / cnt, sA / cnt


def attack(y, method, alpha, Tfix, Tad):
    S = stft(y); mag, ph = np.abs(S), np.angle(S); Tt = mag.shape[1]
    sub = (alpha * Tfix)[:, None] * np.ones((1, Tt)) if method == "fixed" \
        else alpha * Tad[:, None] * frms(mag)[None, :]
    return istft(np.maximum(mag - sub, 0.0) * np.exp(1j * ph), len(y))


def main():
    by_ds = load_manifest()
    # STRATIFIED across all 5 datasets (diverse 500-clip set), NOT the first-N-in-order (= all librispeech)
    train_paths = [(ds, p) for ds in by_ds for p in by_ds[ds][:TRAIN_PER_DS]]
    test_paths = [(ds, p) for ds in by_ds for p in by_ds[ds][TRAIN_PER_DS:TRAIN_PER_DS + N_PER_DS]]
    log(f"train {len(train_paths)} ({TRAIN_PER_DS}/content type), test {len(test_paths)} "
        f"over {len(by_ds)} content types")
    rows = []
    os.makedirs(PAIRDIR, exist_ok=True)
    for key in MODELS:
        if key not in BREAKS:
            log(f"  {key}: SKIP (no break config)"); continue
        methods, grid = BREAKS[key]
        t0 = time.time(); wm = ADAPTERS[key](); sr = wm.native_sr; Ln = int(sr * SECS)
        rng = np.random.default_rng(0)
        train = [load_clip(p, sr, Ln) for _ds, p in train_paths]
        Tfix, Tad = fit_template(wm, sr, train, rng)
        d = os.path.join(PAIRDIR, key); os.makedirs(d, exist_ok=True)
        accs, dets, nbrk = [], [], 0; per_ds = {}
        ntot = len(test_paths); PROG = int(os.environ.get("PROG", "10"))
        for ci, (ds, p) in enumerate(test_paths, 1):
            cid = os.path.splitext(os.path.basename(p))[0]
            x = load_clip(p, sr, Ln); msg = wm.random_msg(rng); tb = wm.msg_to_bits(msg)
            h, y = align(x, wm.embed(x, msg))
            removed, dent = [], None                               # removed: (alpha,meth,att,acc,det); dent=best fallback
            for meth in methods:
                for alpha in grid:                                # gentle -> harsh; stop at first removal per method
                    att = align(attack(y, meth, alpha, Tfix, Tad), y)[0]
                    det, b = wm.decode(att); acc = bit_acc(b, tb); det = int(bool(det))
                    if dent is None or acc < dent[3]:
                        dent = (alpha, meth, att, acc, det)
                    if acc < TRUST or not det:
                        removed.append((alpha, meth, att, acc, det)); break
            if removed:                        # gentlest = highest-quality setting that removes
                # pick the removal with the best PESQ. lowest-alpha != highest-quality once methods with
                # different alpha->quality scales are mixed across methods.
                chosen = max(removed, key=lambda c: pesq_wb(y, c[2], sr)); nbrk += 1
            else:                                                 # never removed -> ANCHOR, keep best dent
                chosen = dent
            alpha, meth, att, acc, det = chosen; accs.append(acc); dets.append(det)
            per_ds.setdefault(ds, []).append(acc)
            pq = pesq_wb(y, att, sr)                               # same-run PESQ (consistent with ViSQOL)
            rp = os.path.join(d, f"{cid}__payload.ref.wav"); dp = os.path.join(d, f"{cid}__payload.deg.wav")
            sf.write(rp, y.astype(np.float32), sr); sf.write(dp, att.astype(np.float32), sr)
            rows.append(dict(model=key, dataset=ds, clip_id=cid, axis="payload",
                             family=f"subtract_{meth}", strength=alpha, sr=sr,
                             bit_acc=round(acc, 1), det=det, pesq=round(pq, 3),
                             ref=os.path.relpath(rp, RESDIR), deg=os.path.relpath(dp, RESDIR)))
            if ci % PROG == 0 or ci == ntot:
                el = time.time() - t0; rate = el / ci; eta = rate * (ntot - ci)
                log(f"    [{key}] {ci}/{ntot} clips  {rate:.1f}s/clip  elapsed {el/60:.1f}m  ETA {eta/60:.1f}m")
        verdict = "BREAK" if nbrk > len(accs) * 0.5 else "ANCHOR (resists)"
        log("    per-dataset bit-acc: " + "  ".join(f"{k}:{np.mean(v):.0f}" for k, v in per_ds.items()))
        log(f"  {key:13} [{verdict}]: bit-acc {np.mean(accs):.1f}%  det {np.mean(dets):.2f}  "
            f"removed {nbrk}/{len(accs)}  ({time.time()-t0:.0f}s)")
    new = not os.path.exists(OUTCSV)
    with open(OUTCSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "clip_id", "axis", "family", "strength",
                                          "sr", "bit_acc", "det", "pesq", "ref", "deg"])
        if new: w.writeheader()
        w.writerows(rows)
    log(f"DONE: {len(rows)} break pairs -> {OUTCSV}")


if __name__ == "__main__":
    main()

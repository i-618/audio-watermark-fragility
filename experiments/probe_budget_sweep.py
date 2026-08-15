import csv
import itertools
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

MODELS = os.environ.get("MODELS", "audioseal,wavmark,silentcipher,dnn_awm,voicemark")
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(
    RES, "probe_budget_" + time.strftime("%Y%m%d_%H%M")))
# run_probes.py writes IMPLEMENTATION names, not the probe names. Looking for
# the probe names silently yields no values at all: argmax comes out empty for
# every row and the stability summary has nothing to compare. Map explicitly.
PROBES = {
    "concentration": "concentration",
    "coherence": "coherence",
    "estimability": "estimability",
    "linearity": "linearity",
}

# (M_RED, M_AVG, C_CTX) budget points, cheapest first so a truncated run still says something.
BUDGETS = [(2, 1, 2), (4, 2, 2), (8, 3, 3), (14, 3, 3)]
NS = [int(x) for x in os.environ.get("NS", "1,2,5,10,20").split(",")]


def run_one(m_red, m_avg, c_ctx, n, tag):
    """One run_probes.py invocation at a given budget."""
    out = f"pb_{tag}.csv"
    env = dict(os.environ)
    env.update({
        "MODELS": MODELS, "N_PER_DS": str(n),
        "M_RED": str(m_red), "M_AVG": str(m_avg), "C_CTX": str(c_ctx),
        "OUT_CSV": out, "PERCLIP_CSV": f"pb_{tag}_perclip.csv",
        "BOOT": "200",                      # sweep only needs a rough CI, not 1000
        "PYTHONUNBUFFERED": "1",
    })
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, "run_probes.py")],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"    FAILED rc={r.returncode}: {(r.stderr or r.stdout)[-300:]}")
        return None, dt
    p = os.path.join(RES, out)
    if not os.path.exists(p):
        print(f"    no output at {p}")
        return None, dt
    with open(p) as fh:
        return list(csv.DictReader(fh)), dt


def probe_values(row):
    """The four probe values for one scheme."""
    vals = {}
    for paper_name, col in PROBES.items():
        if col in row:
            try:
                vals[paper_name] = float(row[col])
            except (TypeError, ValueError):
                pass
    if not vals:
        # Fail loudly: silently-empty probes waste an entire sweep.
        raise KeyError(f"no probe columns found; row has {sorted(row)[:8]} -- "
                       f"expected any of {sorted(PROBES.values())}")
    return vals


def assignment(rows):
    """COLUMN-wise: for each probe, which scheme leads it."""
    out = {}
    for paper_name in PROBES:
        best, best_v = None, float("-inf")
        for r in rows:
            v = probe_values(r).get(paper_name)
            if v is not None and v > best_v:
                best, best_v = (r.get("model") or r.get("scheme")), v
        out[paper_name] = best
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"models   : {MODELS}")
    print(f"budgets  : {BUDGETS}")
    print(f"n per ds : {NS}")
    print(f"out      : {OUT_DIR}\n")

    combos = [(b, n) for b, n in itertools.product(BUDGETS, NS)]
    total = len(combos)
    print(f"{total} configurations\n")

    records, ref, assigns = [], {}, {}
    for i, ((m_red, m_avg, c_ctx), n) in enumerate(combos, 1):
        tag = f"m{m_red}_a{m_avg}_c{c_ctx}_n{n}"
        full = (m_red, m_avg, c_ctx) == (14, 3, 3) and n == max(NS)
        print(f"[{i}/{total}] M_RED={m_red} M_AVG={m_avg} C_CTX={c_ctx} n={n}"
              f"{'   <- FULL BUDGET (reference)' if full else ''}", flush=True)
        rows, dt = run_one(m_red, m_avg, c_ctx, n, tag)
        print(f"    {dt/60:.1f} min", flush=True)
        if rows is None:
            continue
        assign = assignment(rows)                 # probe -> leading scheme
        for r in rows:
            model = r.get("model") or r.get("scheme")
            vals = probe_values(r)
            rec = {"model": model, "m_red": m_red, "m_avg": m_avg, "c_ctx": c_ctx,
                   "n": n, "clips": n * 5, "secs": round(dt, 1),
                   "leads": ";".join(k for k, v in assign.items() if v == model)}
            rec.update({f"probe_{k}": round(v, 4) for k, v in vals.items()})
            records.append(rec)
        assigns[(m_red, m_avg, c_ctx, n)] = assign
        if full:
            ref.update(assign)

        with open(os.path.join(OUT_DIR, "probe_budget.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sorted({k for r in records for k in r}))
            w.writeheader()
            w.writerows(records)

    # The question that matters: does the probe->scheme assignment survive?
    print("\n=== PROBE-TO-SCHEME ASSIGNMENT vs full budget "
          f"(M_RED=14, M_AVG=3, C_CTX=3, n={max(NS)}) ===")
    if not ref:
        print("  full-budget reference missing; cannot score stability")
    else:
        for k, v in ref.items():
            print(f"  reference  {k:<14s} -> {v}")
        print()
        print("  agreement (of %d probes):" % len(ref))
        print("    budget    " + "".join(f"n={n:<6}" for n in NS))
        for (m_red, m_avg, c_ctx) in BUDGETS:
            cells = ""
            for n in NS:
                a = assigns.get((m_red, m_avg, c_ctx, n))
                cells += (f"{sum(1 for k in ref if a.get(k) == ref[k])}/{len(ref)}     "
                          if a else "--       ")
            print(f"    M_RED={m_red:<3} {cells}")
        print()
        for key, a in sorted(assigns.items()):
            diff = {k: (ref[k], a[k]) for k in ref if a.get(k) != ref[k]}
            if diff:
                m_red, m_avg, c_ctx, n = key
                print(f"    M_RED={m_red} n={n} differs: " +
                      ", ".join(f"{k}: {x} -> {y}" for k, (x, y) in diff.items()))
    with open(os.path.join(OUT_DIR, "reference_assignment.json"), "w") as fh:
        json.dump(ref, fh, indent=2)
    print(f"\n-> {OUT_DIR}")


if __name__ == "__main__":
    main()

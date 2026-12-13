"""Aggregate results/*.jsonl into tables (means, 95% t-intervals across training seeds,
paired contrasts with CRN-matched evaluation) and save to results/summary.json."""
import json, sys, math, collections
from pathlib import Path
import numpy as np
from scipy import stats

R = Path(__file__).resolve().parent / "results"


def load(fname):
    p = R / fname
    return [json.loads(l) for l in open(p)] if p.exists() else []


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, float("nan")
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return float(m), float(h)


def group(recs, keyf):
    g = collections.defaultdict(list)
    for r in recs:
        g[keyf(r)].append(r)
    return g


def metric(rs, k):
    return [r[k] for r in sorted(rs, key=lambda r: r["seed"])]


def paired(rs_a, rs_b, k):
    a = {r["seed"]: r[k] for r in rs_a}
    b = {r["seed"]: r[k] for r in rs_b}
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds])
    if len(d) < 2:
        return None
    m, h = ci(d)
    t = stats.ttest_1samp(d, 0.0)
    return dict(diff=m, half=h, p=float(t.pvalue), n=len(d))


def main_summary():
    recs = [r for r in load("main.jsonl")]
    g = group(recs, lambda r: (r["scen"], r["model"]))
    out = {}
    for (sc, m), rs in g.items():
        out[f"{sc}|{m}"] = {k: ci(metric(rs, k)) for k in
                            ("ret", "sev", "cost", "commit", "crit", "cvar10", "rr", "sd_ret", "keys", "ttrain", "fb")}
        out[f"{sc}|{m}"]["n"] = len(rs)
        cells = collections.defaultdict(list)
        for r in rs:
            for c, v in (r.get("cells") or {}).items():
                if v[0] is not None:
                    cells[c].append(v[0])
        out[f"{sc}|{m}"]["cells"] = {c: ci(v) + (len(v),) for c, v in cells.items()}
        betas = [r["beta"] for r in rs if r.get("beta")]
        if betas:
            B = np.array(betas)
            out[f"{sc}|{m}"]["beta"] = [ci(B[:, j]) for j in range(B.shape[1])]
    contrasts = {}
    pairs = [("E1", "M1"), ("E1", "P1"), ("E1", "E0"), ("P1", "P0"), ("E0", "P0"), ("E1", "M3"),
             ("E1", "BG"), ("E1", "BO"), ("BO", "BG"), ("E1", "AC"), ("E1", "AD"), ("E1", "AE"), ("P1", "M1"), ("EC1", "P1"), ("EC0", "P0"), ("EC1", "E1"), ("EC1", "BG"), ("EC1", "M1")]
    for sc in "ABCD":
        for a, b in pairs:
            if (sc, a) in g and (sc, b) in g:
                for k in ("ret", "cost", "rr", "cvar10", "sev"):
                    contrasts[f"{sc}|{a}-{b}|{k}"] = paired(g[(sc, a)], g[(sc, b)], k)
    for a, b in (("E1", "AE"), ("E1", "P1"), ("E1", "M1"), ("AE", "P1")):
        if ("C2", a) in g and ("C2", b) in g:
            for k in ("ret", "cost", "rr", "cvar10"):
                contrasts[f"C2|{a}-{b}|{k}"] = paired(g[("C2", a)], g[("C2", b)], k)
    for (sc, m), rs in g.items():
        if sc == "C2":
            out[f"C2|{m}"] = {k: ci(metric(rs, k)) for k in ("ret", "sev", "cost", "commit", "crit", "cvar10", "rr", "sd_ret")}
    # transfer matrix (train scenario -> test scenario), return only
    tr = collections.defaultdict(list)
    for r in recs:
        for s2, v in (r.get("transfer") or {}).items():
            tr[(r["scen"], s2, r["model"])].append(v["ret"])
    transfer = {f"{a}->{b}|{m}": ci(v) for (a, b, m), v in tr.items()}
    return out, contrasts, transfer


def sweep_summary():
    recs = load("sweeps.jsonl")
    g = group(recs, lambda r: (r["tag"], r["scen"], r["model"]))
    out = {}
    for (tag, sc, m), rs in g.items():
        out[f"{tag}|{sc}|{m}"] = {k: ci(metric(rs, k)) for k in ("ret", "cost", "rr", "cvar10", "keys")}
        out[f"{tag}|{sc}|{m}"]["n"] = len(rs)
    return out


def sweep_contrasts():
    recs = load("sweeps.jsonl")
    g = group(recs, lambda r: (r["tag"], r["scen"], r["model"]))
    out = {}
    for (tag, sc, m), rs in g.items():
        if m != "E1":
            continue
        for other in ("P1", "BG", "M1"):
            if (tag, sc, other) in g:
                out[f"{tag}|{sc}|E1-{other}"] = paired(rs, g[(tag, sc, other)], "ret")
    return out


def compact_summary():
    recs = load("compact.jsonl")
    g = group(recs, lambda r: (r["scen"], r["model"], r["tag"]))
    out = {f"{sc}|{m}|{tag}": {k: ci(metric(rs, k)) for k in ("ret", "cost", "rr", "cvar10", "keys")} for (sc, m, tag), rs in g.items()}
    return out


def aligned_summary():
    recs = load("aligned.jsonl") + [r for r in load("compact.jsonl") if r["tag"] == "compact_true"]
    g = group(recs, lambda r: (r["scen"], r["model"]))
    out = {f"{sc}|{m}": {k: ci(metric(rs, k)) for k in ("ret", "cost", "rr", "cvar10", "keys")} for (sc, m), rs in g.items()}
    con = {}
    for sc in "BCD":
        for a, b in (("E1", "P1"), ("E0", "P0"), ("P1", "P0"), ("E1", "E0"), ("E1", "M1"), ("P1", "M1"), ("E1", "BG"), ("E1", "BO"), ("BO", "BG"), ("BO", "M1"), ("EC1", "P1"), ("EC0", "P0"), ("EC1", "E1"), ("EC1", "M1")):
            if (sc, a) in g and (sc, b) in g:
                con[f"{sc}|{a}-{b}|ret"] = paired(g[(sc, a)], g[(sc, b)], "ret")
    return out, con


if __name__ == "__main__":
    main, contrasts, transfer = main_summary()
    sweeps = sweep_summary()
    al, alc = aligned_summary()
    json.dump(dict(main=main, contrasts=contrasts, transfer=transfer, sweeps=sweeps, aligned=al, aligned_contrasts=alc, compact=compact_summary(), sweep_contrasts=sweep_contrasts()), open(R / "summary.json", "w"), indent=1)
    if "-q" not in sys.argv:
        for sc in "ABCD":
            print("== scenario", sc)
            for m in ("M1", "P0", "P1", "E0", "E1", "EC0", "EC1", "M3", "BG", "BO", "AC", "AD", "AE"):
                v = main.get(f"{sc}|{m}")
                if v:
                    print(f"{m:3s} n={v['n']:2d} ret {v['ret'][0]:7.2f}±{v['ret'][1]:4.2f} sev {v['sev'][0]:5.1f} cost {v['cost'][0]:6.1f} "
                          f"rr {v['rr'][0]:.3f} cvar {v['cvar10'][0]:7.2f} keys {v['keys'][0]:6.0f} t {v['ttrain'][0]:.0f}s")

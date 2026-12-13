"""Main experiment driver. Usage: python run_experiments.py main|sweeps|replay|diag|timing
Writes JSON-lines to results/. Every task is (scenario, config, seed): train a tabular
agent from scratch, then evaluate greedily on held-out episodes with common random numbers."""
from __future__ import annotations
import sys, json, time, math, random, statistics as st
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ebsrl.agents import MODELS, Config, Q, train, evaluate, Belief, features, advance, ignorance, risk_of
from ebsrl import env as E

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
N_TRAIN = 6000
N_EVAL = 1000
N_EVAL_TRANSFER = 400
EVAL_SEED = 777
HORIZON = {"A": 30, "B": 30, "C": 30, "D": 40, "C2": 30}


def make_scen(name, **kw):
    if name == "C2":      # persistent moderate conflict
        return E.ScenC(conf=0.45)
    return E.SCEN[name](**kw)


def cvar_low(x, alpha=0.10):
    xs = sorted(x)
    k = max(1, int(math.ceil(alpha * len(xs))))
    return sum(xs[:k]) / k


def frac_logit(X, y):
    """Quasi-binomial (fractional logit) fit; returns coefficient vector."""
    lam = 1e-3 * len(y)
    def nll(b):
        z = np.clip(X @ b, -30, 30)
        return float(np.sum(np.logaddexp(0, z) - y * z) + 0.5 * lam * np.sum(b[1:] ** 2))
    def grad(b):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        g = X.T @ (p - y)
        g[1:] += lam * b[1:]
        return g
    r = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="L-BFGS-B", options={"maxiter": 60})
    return r.x


def summarize(res, rows=None):
    n = len(res["ret"])
    out = dict(ret=st.mean(res["ret"]), sev=st.mean(res["sev"]), cost=st.mean(res["cost"]),
               commit=st.mean(res["commit"]), crit=st.mean(res["crit"]),
               cvar10=cvar_low(res["ret"]),
               rr=1 - sum(res["sev"]) / sum(res["mon_sev"]), fb=res["fb"] / n,
               sd_ret=st.pstdev(res["ret"]))
    out["eff"] = out["rr"] / (out["cost"] + 1.0)
    if rows:
        A = np.array(rows)       # ign, pignistic risk, commit, kappa, true-severe flag
        ign, cm, rk = A[:, 0], A[:, 2], A[:, 4]
        hi_i, hi_r = ign >= 0.3, rk >= 0.5
        cells = {}
        for i in (0, 1):
            for r in (0, 1):
                msk = (hi_i == bool(i)) & (hi_r == bool(r))
                cells[f"i{i}r{r}"] = (float(cm[msk].mean()) if msk.any() else None, int(msk.sum()))
        out["cells"] = cells
        if ign.std() > 1e-9:
            X = np.column_stack([np.ones(len(ign)), ign, rk, ign * rk])
            try:
                out["beta"] = frac_logit(X, np.clip(cm, 0, 1)).tolist()
            except Exception:
                out["beta"] = None
    return out


def task(args):
    scen_name, mkey, seed, overrides, tag, n_train, transfer = args
    cfg = MODELS[mkey]
    ov = dict(overrides or {})
    sk = ov.pop("_scen", None)
    if ov:
        cfg = replace(cfg, **ov)
    if sk and scen_name == "B":
        scen = E.ScenB(**sk)
    elif sk and scen_name == "C":
        scen = E.ScenC(**sk)
    else:
        scen = make_scen(scen_name)
    H = HORIZON[scen_name]
    t0 = time.perf_counter()
    q = train(cfg, scen, seed, n_train, H)
    ttrain = time.perf_counter() - t0
    res = evaluate(cfg, q, scen, EVAL_SEED, N_EVAL, H, trace=cfg.tracker.startswith("ds"))
    rec = dict(scen=scen_name, model=mkey, seed=seed, tag=tag, ttrain=ttrain, keys=len(q.t),
               **summarize(res, res["rows"] if cfg.tracker.startswith("ds") else None))
    if transfer:
        rec["transfer"] = {}
        for s2 in "ABCD":
            if s2 == scen_name:
                continue
            r2 = evaluate(cfg, q, make_scen(s2), EVAL_SEED + 1, N_EVAL_TRANSFER, HORIZON[s2])
            rec["transfer"][s2] = summarize(r2)
    return rec


def run_tasks(tasks, fname, procs=11):
    t0 = time.time()
    with Pool(procs) as p, open(OUT / fname, "w") as f:
        for i, rec in enumerate(p.imap_unordered(task, tasks, chunksize=1)):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"{fname}: {i+1}/{len(tasks)}  {time.time()-t0:.0f}s", flush=True)


def main_tasks(seeds=8):
    ts = []
    for sc in "ABCD":
        for m in MODELS:
            if m == "AE" and sc != "C":
                continue
            for s in range(seeds):
                ts.append((sc, m, s, {}, "main", N_TRAIN, m in ("M1", "P1", "E1", "BG")))
    for m in ("M1", "P1", "E1", "AE", "BG", "BO"):
        for s in range(seeds):
            ts.append(("C2", m, s, {}, "main", N_TRAIN, False))
    return ts


N_SWEEP = 4000


def sweep_tasks(seeds=5):
    ts = []
    add = lambda sc, m, ov, tag, n=N_SWEEP: [ts.append((sc, m, s, ov, tag, n, False)) for s in range(seeds)]
    for g in (0.8, 0.9, 0.95, 0.99):
        for sc in "BC":
            for m in ("E1", "M3"):
                add(sc, m, {"gamma": g}, f"gamma={g}")
    for lam in (0.0, 0.25, 0.5, 1.0, 2.0):
        for sc in "BC":
            for m in ("E1", "P1"):
                add(sc, m, {"lam": lam}, f"lam={lam}")
    for q in (1.0, 0.7, 0.5, 0.3, 0.15):
        for m in ("E1", "P1", "M1", "BG"):
            add("B", m, {"_scen": {"q": q}}, f"sparsity_q={q}")
    for c in (0.3, 0.5, 0.7, 0.9, 0.99):
        for m in ("E1", "P1", "M1", "BG"):
            add("C", m, {"_scen": {"conf": c}}, f"conflict_conf={c}")
    for rule in ("dempster", "yager", "pcr5"):
        for c in (0.9, 0.99):
            for m in ("E1", "P1"):
                add("C", m, {"rule": rule, "_scen": {"conf": c}}, f"rule={rule}|conf={c}")
    for tr in ("union", "average"):
        for sc in "BD":
            add(sc, "E1", {"transport": tr}, f"transport={tr}")
    for g in (0, 1, 2):
        for m in ("E1", "P1"):
            add("B", m, {"grid": g}, f"grid={g}")
    for n in (1000, 4000, 16000, 40000):
        for m in ("E1", "P1"):
            add("B", m, {}, f"budget={n}", n)
    return ts


def aligned_tasks(seeds=8):
    ts = []
    for sc in "BCD":
        for m in ("M1", "P0", "P1", "E0", "E1", "BG", "BO"):
            for s in range(seeds):
                ts.append((sc, m, s, {"reward": "true"}, "aligned", N_TRAIN, False))
    return ts


def compact_tasks(seeds=8):
    ts = []
    for sc in "BCD":
        for m in ("EC0", "EC1"):
            for rw in ("belief", "true"):
                for s in range(seeds):
                    ts.append((sc, m, s, {"reward": rw}, "compact_" + rw, N_TRAIN, False))
    return ts


def replay():
    scen = E.ScenDReplay()
    res = {}
    for m in ("M1", "P1", "E1", "M3", "BG", "BO"):
        acts = np.zeros((6, 40))
        ign = np.zeros(40)
        kap = np.zeros(40)
        for seed in range(6):
            cfg = MODELS[m]
            q = train(cfg, E.ScenD(), seed, N_TRAIN, 40)
            r = evaluate(cfg, q, scen, EVAL_SEED + 5, 300, 40, trace=True, fixed_states=E.REPLAY_PATH)
            a = np.array(r["acts"])                    # episodes x 40
            acts[seed] = np.array([E.COMMIT[i] for i in range(5)])[a].mean(0)
            if cfg.tracker.startswith("ds"):
                rows = np.array(r["rows"]).reshape(300, 40, 5)
                ign += rows[:, :, 0].mean(0) / 6
                kap += rows[:, :, 3].mean(0) / 6
        res[m] = dict(commit_mean=acts.mean(0).tolist(), commit_sd=acts.std(0).tolist(),
                      ign=ign.tolist(), kappa=kap.tolist())
        print("replay", m, flush=True)
    json.dump(res, open(OUT / "replay.json", "w"))


def diag():
    """A6 diagnostic: total variation between the evidential belief's pignistic transform and
    the exact Bayes posterior (oracle likelihood), along random-action trajectories."""
    out = {}
    for sc in "ABCD":
        scen = E.SCEN[sc]()
        cfg_ds, cfg_bo, cfg_bg = MODELS["E1"], MODELS["BO"], MODELS["BG"]
        tvs, tvg, ent = [], [], []
        rng = random.Random(5)
        for ep in range(1000):
            s = 0
            bd, bo, bg = Belief(), Belief(), Belief()
            for t in range(HORIZON[sc]):
                a = rng.randrange(5)
                s2 = E.step(s, a, rng.random())
                seed = rng.getrandbits(48)
                bd = advance(cfg_ds, scen, bd, a, s2, random.Random(seed))
                bo = advance(cfg_bo, scen, bo, a, s2, random.Random(seed))
                bg = advance(cfg_bg, scen, bg, a, s2, random.Random(seed))
                pd = __import__("ebsrl.core", fromlist=["x"]).pignistic(bd.m)
                tvs.append(0.5 * sum(abs(pd[i] - bo.post[i]) for i in range(4)))
                tvg.append(0.5 * sum(abs(bg.post[i] - bo.post[i]) for i in range(4)))
                s = s2
        out[sc] = dict(tv_ds=float(np.mean(tvs)), tv_bayes_generic=float(np.mean(tvg)))
        print("diag", sc, out[sc], flush=True)
    json.dump(out, open(OUT / "diag_a6.json", "w"))


def timing():
    """Single-process wall-clock: training (s per 20,000 episodes) and per-decision latency (ms)."""
    out = {}
    scen = E.ScenB()
    for m in ("M1", "P1", "E1", "M3", "BG", "BO"):
        cfg = MODELS[m]
        t0 = time.perf_counter()
        q = train(cfg, scen, 0, 5000, 30)
        tt = (time.perf_counter() - t0) * 4          # scaled to 20,000 episodes
        b = Belief()
        k = features(cfg, b)
        rng = random.Random(0)
        t0 = time.perf_counter()
        reps = 20000
        for _ in range(reps):
            nb = advance(cfg, scen, b, 1, 1, random.Random(rng.getrandbits(32)))
            k = features(cfg, nb)
            q.greedy(k)
        lat = (time.perf_counter() - t0) / reps * 1e3
        out[m] = dict(train_s_per_20k_episodes=tt, decision_ms=lat, q_keys=len(q.t))
        print("timing", m, out[m], flush=True)
    json.dump(out, open(OUT / "timing.json", "w"))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "main":
        run_tasks(main_tasks(), "main.jsonl")
    elif what == "sweeps":
        run_tasks(sweep_tasks(), "sweeps.jsonl")
    elif what == "aligned":
        run_tasks(aligned_tasks(), "aligned.jsonl")
    elif what == "compact":
        run_tasks(compact_tasks(), "compact.jsonl")
    elif what == "replay":
        replay()
    elif what == "diag":
        diag()
    elif what == "timing":
        timing()

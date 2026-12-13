"""Mass functions, Dempster combination (with Yager fallback at K=1), and the
corrected two-stage belief transition.

Frame: Normal, Disrupted, Severe, Critical -> bits 1, 2, 4, 8. A focal element is an
int bitmask; THETA = 15 is the full frame (ignorance).
"""
from __future__ import annotations

STATES = ("Normal", "Disrupted", "Severe", "Critical")
N = 4
BIT = (1, 2, 4, 8)
THETA = 15
POP = [bin(i).count("1") for i in range(16)]


def _combine(m1: dict, m2: dict, rule: str = "dempster"):
    """Returns (mass, K, z): K is the raw conflict and z the surviving (non-conflicting) mass before
    normalisation, computed as a sum of positive products. Normalising by z, and not by 1 - K,
    avoids catastrophic cancellation when the two sources are almost in total conflict."""
    out: dict = {}
    k = 0.0
    for a, ma in m1.items():
        for b, mb in m2.items():
            c = a & b
            if c:
                out[c] = out.get(c, 0.0) + ma * mb
            else:
                k += ma * mb
                if rule == "pcr5":
                    s = ma + mb
                    out[a] = out.get(a, 0.0) + ma * ma * mb / s
                    out[b] = out.get(b, 0.0) + ma * mb * mb / s
    if rule == "pcr5":
        return out, k, 1.0 - k
    if rule == "yager":
        if k > 0:
            out[THETA] = out.get(THETA, 0.0) + k
        return out, k, 1.0 - k
    z = sum(c for c in out.values())
    if z <= 0.0:                         # total conflict (K == 1): Yager fallback
        return {THETA: 1.0}, 1.0, 0.0
    return {c: v / z for c, v in out.items()}, k, z


def combine(m1: dict, m2: dict, rule: str = "dempster"):
    """Combination of two mass functions. Returns (mass, K) with K the raw conflict.
    rule = dempster (default; at total conflict the Yager fallback assigns all mass to THETA),
    yager (conflict to THETA) or pcr5 (proportional conflict redistribution, 2 sources)."""
    m, k, _ = _combine(m1, m2, rule)
    return m, k


def fuse_sources(masses: list, rule: str = "dempster"):
    """Fuse per-source masses; return (mass, kappa) with kappa the TOTAL inter-source
    conflict, 1 - prod_j z_j over the sequential combinations (Eq. 10/16)."""
    fused = {THETA: 1.0}
    surv = 1.0
    for m in masses:
        fused, _, z = _combine(fused, m, rule)
        surv *= z
    return fused, 1.0 - surv


def pignistic(m: dict) -> list:
    bet = [0.0] * N
    for a, v in m.items():
        sh = v / POP[a]
        for i in range(N):
            if a & BIT[i]:
                bet[i] += sh
    return bet


def predict(m: dict, supp: list, P: list) -> dict:
    """Corrected prediction operator (Eq. 14 in the revision).
    Singleton {s}: exact split through the kernel. Composite C: all mass moves to
    T_a(C) = union_{s in C} supp P(.|s,a), whatever the size of that image."""
    out: dict = {}
    for a, v in m.items():
        if POP[a] == 1:
            s = BIT.index(a)
            for j in range(N):
                p = P[s][j]
                if p > 0:
                    out[BIT[j]] = out.get(BIT[j], 0.0) + v * p
        else:
            img = 0
            for s in range(N):
                if a & BIT[s]:
                    img |= supp[s]
            out[img] = out.get(img, 0.0) + v
    return out


def update(pred: dict, ev: dict, rule: str = "dempster"):
    """Evidence update; returns (mass, predictive_conflict, fallback_used)."""
    fused, k, z = _combine(pred, ev, rule)
    return fused, k, (rule == "dempster" and z <= 0.0)

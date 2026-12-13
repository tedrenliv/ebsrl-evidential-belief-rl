"""Fixed-point closure of the reachable focal elements under (prediction, fusion)."""
from __future__ import annotations
import time
import random
from . import core
from .core import THETA, POP, BIT


def closure(supp, kern, targets, n=4, rule="dempster", include_theta=True):
    """Smallest set F with: THETA in F; each evidence target in F; for C in F and action a,
    predict(C, a) in F (singletons split through the kernel); for C in F and target T,
    C & T in F when non-empty (Dempster intersection)."""
    nA = len(supp)
    frame = (1 << n) - 1
    seen = {frame}
    seen.update(targets)
    frontier = list(seen)
    while frontier:
        c = frontier.pop()
        new = set()
        for a in range(nA):
            if POP[c] == 1 if n == 4 else bin(c).count("1") == 1:
                s = c.bit_length() - 1
                for j in range(n):
                    if kern[a][s][j] > 0:
                        new.add(1 << j)
            else:
                img = 0
                for s in range(n):
                    if c & (1 << s):
                        img |= supp[a][s]
                new.add(img)
        for t in list(seen) + list(targets):
            x = c & t
            if x:
                new.add(x)
        for x in new:
            if x not in seen:
                seen.add(x)
                frontier.append(x)
    return seen


def chain_kernel(n):
    """n-state tri-diagonal severity chain with the same escalate/de-escalate structure."""
    P = []
    for s in range(n):
        row = [0.0] * n
        up = 0.2 if s < n - 1 else 0.0
        down = 0.2 if s > 0 else 0.0
        row[s] = 1 - up - down
        if s < n - 1:
            row[s + 1] = up
        if s > 0:
            row[s - 1] = down
        P.append(row)
    return P


def chain_targets(n):
    """Low -> {0}, Medium -> {1}, High -> {2..n-1}, plus the vocabulary's own focal elements."""
    return [1, 2, ((1 << n) - 1) & ~3]


def scaling_table(ns=(4, 6, 8, 10, 12, 14, 16)):
    rows = []
    for n in ns:
        P = chain_kernel(n)
        supp = [[sum(1 << j for j in range(n) if P[s][j] > 0) for s in range(n)]]
        t0 = time.time()
        reach = closure(supp, [P], chain_targets(n), n=n)
        dt = time.time() - t0
        rows.append((n, len(reach), (1 << n) - 1, n * (n + 1) // 2, dt))
    return rows


def combine_timing(n=16, reps=2000):
    P = chain_kernel(n)
    supp = [[sum(1 << j for j in range(n) if P[s][j] > 0) for s in range(n)]]
    reach = sorted(closure(supp, [P], chain_targets(n), n=n))
    rng = random.Random(0)
    t0 = time.perf_counter()
    for _ in range(reps):
        a, b = rng.sample(reach, 2)
        m1 = {a: 0.6, (1 << n) - 1: 0.4}
        m2 = {b: 0.5, (1 << n) - 1: 0.5}
        core.combine(m1, m2)
    return (time.perf_counter() - t0) / reps * 1e3

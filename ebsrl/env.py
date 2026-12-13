"""Port-disruption environment (illustrative, synthetic) and evidence generators."""
from __future__ import annotations
import random
from .core import N, BIT, THETA

ACTIONS = ("Monitor", "MinorReallocation", "BerthAdjustment", "Rerouting", "EmergencyResponse")
COMMIT = (0.0, 0.25, 0.5, 0.75, 1.0)
SEV = (0.0, 1.0, 3.0, 6.0)
COST = (0.0, 2.0, 5.0, 10.0, 20.0)
RED = (0.0, 0.5, 1.5, 2.5, 4.0)
TERM = (1, 2, 12, 12)          # linguistic term -> focal element per true state (Low, Medium, High, High)
TARGETS = (1, 2, 12)

P_MON = ((0.85, 0.15, 0.0, 0.0), (0.20, 0.55, 0.25, 0.0), (0.0, 0.20, 0.55, 0.25), (0.0, 0.0, 0.35, 0.65))
D_SH = ((0.0, 0.0, 0.0, 0.0), (0.4, -0.3, -0.1, 0.0), (0.0, 0.3, -0.2, -0.1), (0.0, 0.0, 0.3, -0.3))


def kernel(a: int):
    c = COMMIT[a]
    return [[P_MON[s][j] + c * D_SH[s][j] for j in range(N)] for s in range(N)]


KERN = [kernel(a) for a in range(5)]
SUPP = [[sum(BIT[j] for j in range(N) if KERN[a][s][j] > 0) for s in range(N)] for a in range(5)]
for a in range(5):
    for s in range(N):
        assert abs(sum(KERN[a][s]) - 1) < 1e-12 and min(KERN[a][s]) >= 0


def step(s: int, a: int, u: float) -> int:
    acc = 0.0
    row = KERN[a][s]
    for j in range(N):
        acc += row[j]
        if u < acc:
            return j
    return N - 1


def mass(target: int, conf: float) -> dict:
    return {THETA: 1.0} if target == THETA else {target: conf, THETA: 1.0 - conf}


def noisy_report(s, conf, rng):
    """A report is correct (the linguistic term of the true state) with probability conf,
    otherwise it points at one of the two other targets, chosen uniformly. A report of
    confidence c is therefore calibrated: it is right with frequency c."""
    t = TERM[s]
    if rng.random() < conf:
        return (t, conf)
    return (rng.choice([x for x in TARGETS if x != t]), conf)


def report_lik(rep, s, q, conf):
    """P(source output | s): silent with prob 1-q, else a calibrated report."""
    if rep is None:
        return 1.0 - q
    return q * (conf if rep[0] == TERM[s] else (1.0 - conf) / 2.0)


class Scenario:
    """Evidence generator. sample(s, rng) -> list of reports, one per source:
    None (silent) or (target_mask, confidence). lik(reports, s) is the exact
    likelihood P(reports | s), used only by the Bayes-oracle baseline."""
    name = "?"
    n_sources = 6

    def sample(self, s, rng): ...
    def lik(self, reports, s): ...


class ScenA(Scenario):
    """Abundant evidence: all six sources report every epoch with confidence 0.95."""
    name = "A"
    def __init__(self, conf=0.95): self.conf = conf
    def sample(self, s, rng): return [noisy_report(s, self.conf, rng) for _ in range(6)]
    def lik(self, reports, s):
        l = 1.0
        for r in reports:
            l *= report_lik(r, s, 1.0, self.conf)
        return l


class ScenB(Scenario):
    """Sparse, weakly discriminating: each source reports with prob q, confidence conf."""
    name = "B"
    def __init__(self, q=0.3, conf=0.6): self.q, self.conf = q, conf
    def sample(self, s, rng):
        return [noisy_report(s, self.conf, rng) if rng.random() < self.q else None for _ in range(6)]
    def lik(self, reports, s):
        l = 1.0
        for r in reports:
            l *= report_lik(r, s, self.q, self.conf)
        return l


class ScenC(Scenario):
    """Conflict: sources 0 and 1 claim confidence `conf` but are mutually contradictory (one of
    them, chosen at random each epoch, reports a wrong target, so each is right half the time);
    sources 2-5 are sparse and calibrated, as in B."""
    name = "C"
    def __init__(self, conf=0.9, q=0.3, conf_bg=0.5): self.conf, self.q, self.cb = conf, q, conf_bg
    def sample(self, s, rng):
        t = TERM[s]
        wrong = rng.choice([x for x in TARGETS if x != t])
        pair = [(t, self.conf), (wrong, self.conf)]
        if rng.random() < 0.5: pair.reverse()
        bg = [noisy_report(s, self.cb, rng) if rng.random() < self.q else None for _ in range(4)]
        return pair + bg
    def lik(self, reports, s):
        t = TERM[s]
        r0, r1 = reports[0], reports[1]
        l = 0.5 * ((r0[0] == t and r1[0] != t) + (r1[0] == t and r0[0] != t)) * 0.5
        for r in reports[2:]:
            l *= report_lik(r, s, self.q, self.cb)
        return l


class ScenD(Scenario):
    """Dynamic disruption: evidence quality degrades precisely when the state is
    Severe/Critical (reporting probability 0.1 instead of 0.9); reports are calibrated."""
    name = "D"
    def __init__(self, q_good=0.9, q_bad=0.1, conf=0.9): self.qg, self.qb, self.conf = q_good, q_bad, conf
    def q(self, s): return self.qg if s < 2 else self.qb
    def sample(self, s, rng):
        return [noisy_report(s, self.conf, rng) if rng.random() < self.q(s) else None for _ in range(6)]
    def lik(self, reports, s):
        l = 1.0; q = self.q(s)
        for r in reports:
            l *= report_lik(r, s, q, self.conf)
        return l


class ScenDReplay(ScenD):
    """Scripted-trajectory replay: evidence quality is degraded during epochs 15-24."""
    name = "Dreplay"
    t = 0
    def set_t(self, t): self.t = t
    def q(self, s): return self.qb if 15 <= self.t <= 24 else self.qg


REPLAY_PATH = [0] * 6 + [1] * 5 + [2] * 13 + [1] * 9 + [0] * 7   # 40 epochs, Normal -> Severe -> Normal

SCEN = {"A": ScenA, "B": ScenB, "C": ScenC, "D": ScenD}

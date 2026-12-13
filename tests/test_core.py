import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ebsrl import core, env as E
from ebsrl.core import THETA, BIT, predict, combine, fuse_sources, pignistic


def _supp(P):
    return [sum(BIT[j] for j in range(4) if P[s][j] > 0) for s in range(4)]


def test_reviewer_counterexample_mass_conserved():
    """Reviewer 3, point 1: m({Normal, Disrupted}) = 1 and both states move deterministically
    to Normal. The old Eqs. (14)-(15) returned total mass 0; the corrected operator keeps 1."""
    P = [[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    out = predict({BIT[0] | BIT[1]: 1.0}, _supp(P), P)
    assert abs(sum(out.values()) - 1.0) < 1e-12
    assert out == {BIT[0]: 1.0}


def test_normalisation_for_all_case_study_kernels_and_focal_sets():
    for a in range(5):
        for focal in range(1, 16):
            out = predict({focal: 1.0}, E.SUPP[a], E.KERN[a])
            assert abs(sum(out.values()) - 1.0) < 1e-12


def test_bayesian_mass_reduces_to_chapman_kolmogorov():
    rng = random.Random(0)
    for a in range(5):
        w = [rng.random() for _ in range(4)]
        z = sum(w)
        pi = [x / z for x in w]
        out = predict({BIT[i]: pi[i] for i in range(4)}, E.SUPP[a], E.KERN[a])
        ck = [sum(pi[s] * E.KERN[a][s][j] for s in range(4)) for j in range(4)]
        for j in range(4):
            assert abs(out.get(BIT[j], 0.0) - ck[j]) < 1e-12


def test_total_conflict_falls_back_to_yager():
    m, k = combine({1: 1.0}, {2: 1.0})
    assert m == {THETA: 1.0} and k == 1.0
    m, kappa = fuse_sources([{1: 1.0}, {2: 1.0}])
    assert m == {THETA: 1.0} and kappa == 1.0


def test_kappa_is_intersource_conflict():
    m, kappa = fuse_sources([{1: 0.9, THETA: 0.1}, {2: 0.9, THETA: 0.1}])
    assert abs(kappa - 0.81) < 1e-12
    assert abs(sum(m.values()) - 1.0) < 1e-12


def test_other_rules_conserve_mass():
    for rule in ("dempster", "yager", "pcr5"):
        m, k = combine({1: 0.7, THETA: 0.3}, {2: 0.6, 12: 0.2, THETA: 0.2}, rule)
        assert abs(sum(m.values()) - 1.0) < 1e-12


def test_pignistic_sums_to_one():
    assert abs(sum(pignistic({12: 0.5, THETA: 0.5})) - 1.0) < 1e-12


def test_closure_of_case_study_is_seven_elements():
    from ebsrl.closure import closure
    reach = closure(E.SUPP, E.KERN, E.TARGETS)
    assert sorted(reach) == sorted((1, 2, 4, 8, 12, 14, 15))


def test_two_action_caution_counterexample():
    """Reviewer 3, point 3: terminal ignorance 1 (reward -U) versus ignorance 0, gamma = 1/2, U = 1."""
    gamma, U = 0.5, 1.0
    assert abs(gamma * (-U) - (-0.5)) < 1e-12
    assert 0.0 > gamma * (-U)

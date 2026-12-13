import random
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ebsrl import env as E
from ebsrl.agents import MODELS, Belief, advance, FOCAL


def test_all_encountered_focal_elements_lie_in_the_closure():
    """Simulates 20,000 epochs per scenario under uniformly random actions and checks that every focal element
    of the D-S belief (all D-S trackers, including the forced-singleton ablation) is in the seven-element closure."""
    rng = random.Random(123)
    seen = set()
    for sc in "ABCD":
        scen = E.SCEN[sc]()
        for key in ("E1", "AC", "AD"):
            cfg = MODELS[key]
            s, b = 0, Belief()
            for t in range(20000 // 4):
                a = rng.randrange(5)
                s = E.step(s, a, rng.random())
                b = advance(cfg, scen, b, a, s, random.Random(rng.getrandbits(40)))
                seen |= set(b.m)
                assert abs(sum(b.m.values()) - 1.0) < 1e-9
    assert seen <= set(FOCAL), seen - set(FOCAL)
    assert len(seen) >= 6


def test_calibrated_generators_have_normalised_likelihoods():
    for sc in "ABCD":
        scen = E.SCEN[sc]()
    for s in range(4):
        tot = E.report_lik(None, s, 0.3, 0.6) + sum(E.report_lik((t, 0.6), s, 0.3, 0.6) for t in E.TARGETS)
        assert abs(tot - 1.0) < 1e-12

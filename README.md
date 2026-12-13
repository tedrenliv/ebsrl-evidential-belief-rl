# Evidential Belief-State Reinforcement Learning (EBS-RL): revision code

Code, tests and per-seed results behind the numbers, tables and figures of the revised manuscript
*Evidential Belief-State Reinforcement Learning for Resilient Sequential Decision-Making Under Uncertainty*
(Sections 4 and 5 and the Supplementary Material).

The port-disruption case study is **synthetic**. No historical, terminal or third-party data are used, and none are
needed to reproduce the results. The parameters are illustrative and were not calibrated to operational records.

## Layout

| Path | Content |
|---|---|
| `ebsrl/core.py` | Mass functions as bitmasks; Dempster, Yager and PCR5 combination (Dempster is normalised by the surviving mass, with the Yager fallback at total conflict); total inter-source conflict; pignistic transform; the corrected prediction operator (Proposition 1 of the paper) |
| `ebsrl/env.py` | Environment (kernel, costs, severity), calibrated evidence generators for scenarios A to D, exact likelihoods for the oracle Bayes filter |
| `ebsrl/agents.py` | Belief trackers (D-S, generic and oracle Bayes filters, ablations), featurizers, tabular Q-learning with Robbins-Monro step sizes, training and common-random-number evaluation |
| `ebsrl/closure.py` | Fixed-point focal-element closure and its scaling and timing table |
| `run_experiments.py` | Drivers: `main`, `aligned`, `compact`, `sweeps`, `replay`, `diag`, `timing` (write JSON lines to `results/`) |
| `monitor_ref.py` | Monitor-only reference return per scenario |
| `analyse.py` | Means, 95% t-intervals across training seeds, paired contrasts, written to `results/summary.json` |
| `make_figures.py` | Figures of the manuscript and the Supplementary Material (written to `figures/`) |
| `tests/` | 11 tests, including the counterexample of the prediction operator and the focal-element closure check |
| `results/` | Raw per-seed results (one JSON line per trained agent) and summaries |

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests
python run_experiments.py main        # 440 agents (8 seeds)
python run_experiments.py aligned     # control: training on the true-state reward
python run_experiments.py compact     # control: compact evidential policy
python run_experiments.py sweeps      # sensitivity analyses (Appendix A)
python run_experiments.py replay      # scripted disruption replay (Figure 7)
python run_experiments.py diag        # total-variation distance to the oracle posterior (Table 10)
python run_experiments.py timing      # run on an otherwise idle machine (Table 11)
python monitor_ref.py
python analyse.py && python make_figures.py
```

`run_experiments.py` uses 11 worker processes (`procs` in `run_tasks`). Lower it on a smaller machine.
Everything is seeded: the training seed fixes exploration and transition draws, and evaluation uses common random
numbers that depend only on the evaluation episode. Timings depend on the machine (the reported ones are from a laptop
Intel Core i5-1345U). Python 3.13 was used.

## Verification note

A test of the focal-element closure showed that an early version of `combine()` normalised by `1 - K`, which loses
precision when two beliefs are almost in total conflict and can leave fused masses summing to something far from one.
The normaliser is now the sum of the surviving products, `tests/test_closure_runtime.py` asserts that masses sum to
one to 1e-9 along random trajectories, and every result in this repository was generated with the corrected code.

## Licence and citation

No licence file is included yet. Add one before making the repository public (for example MIT or BSD-3-Clause).
See `CITATION.cff` for how to cite once the paper is published.

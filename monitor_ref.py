import sys, json, statistics as st
sys.path.insert(0, '.')
from ebsrl.agents import MODELS, Q, evaluate
from ebsrl import env as E
import random
H = {"A": 30, "B": 30, "C": 30, "D": 40}
out = {}
for sc in "ABCD":
    cfg = MODELS["M1"]
    q = Q(cfg, random.Random(0))          # empty table -> always Monitor
    r = evaluate(cfg, q, E.SCEN[sc](), 777, 1000, H[sc])
    out[sc] = dict(ret=st.mean(r["ret"]), sev=st.mean(r["sev"]), cost=st.mean(r["cost"]))
    print(sc, out[sc])
json.dump(out, open('results/monitor.json', 'w'))

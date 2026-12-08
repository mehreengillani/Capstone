# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Model-free effect size + equivalence test for IIA on the probability scale.

Under IIA, the probability that item i is ranked above item j among the same survivors must not depend on which
other items were shown.  For every (engine, base, removed k) and every surviving pair (i,j):
    q_base = share of base rankings with i above j ;  q_loo = same in the leave-one-out rankings.
Effect  E = mean |q_loo - q_base|  over all pairs and removals  (probability points; 0 = perfect IIA, 1 = reversal).
Noise floor E_null : same statistic after randomly re-splitting the pooled base+LOO rankings (what sampling noise alone gives).
E_corr = max(E - E_null, 0).  Permutation p-value for E > E_null; bootstrap 95% upper bound for E_corr.
Equivalence at margin M: upper bound of E_corr < M (default M = 0.10 = 10 probability points).
Usage: TASK=short20 python iia_pairwise_equiv.py [n_perm] [B] [folder]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from iia_common import *
from iia_lrt_perm import restrict
NP = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
FOLDER = sys.argv[3] if len(sys.argv) > 3 else "."
TASK = os.environ.get("TASK", "short20"); M = float(os.environ.get("MARGIN", 0.10))
rng = np.random.default_rng(11)

def precedence(R):
    """R: (m,K) rankings of local item ids (best first) -> (K,K) matrix q[i,j]=share with i above j."""
    m, K = R.shape; rank = np.empty_like(R); rank[np.arange(m)[:, None], R] = np.arange(K)
    return (rank[:, :, None] < rank[:, None, :]).mean(0)
iu = None
def E(Ra, Rb):
    qa, qb = precedence(Ra), precedence(Rb); K = qa.shape[0]; iu = np.triu_indices(K, 1)
    return np.mean(np.abs(qa[iu] - qb[iu]))

data = build_rankings(TASK, FOLDER); rows = []
for eng in sorted({e for e, _ in data}):
    comps = []
    for base in sorted({b for e, b in data if e == eng}):
        cd = data[(eng, base)]; bc = next(c for c in cd.values() if c["variant"] == "base")
        for c in cd.values():
            if c["variant"] != "leave_one_out": continue
            keep = [d for d in bc["items"] if d != c["removed"]]
            comps.append((restrict(bc, c["removed"], keep)[0], restrict(c, None, keep)[0]))
    obs = np.mean([E(a, b) for a, b in comps])
    nulls = np.empty(NP)
    for t in range(NP):
        v = []
        for a, b in comps:
            R = np.vstack([a, b]); pi = rng.permutation(len(R)); v.append(E(R[pi[:len(a)]], R[pi[len(a):]]))
        nulls[t] = np.mean(v)
    nul = nulls.mean(); p = (np.sum(nulls >= obs) + 1) / (NP + 1)
    boots = np.empty(B)
    for t in range(B):
        v = [E(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]) for a, b in comps]
        boots[t] = max(np.mean(v) - nul, 0)
    rows.append(dict(task=TASK, engine=eng, n_per_comp=len(comps[0][0]), E_obs=round(obs, 3), E_null=round(nul, 3),
                     E_corr=round(max(obs - nul, 0), 3), perm_p=round(p, 4), ci90_low=round(np.percentile(boots, 5), 3),
                     upper95=round(np.percentile(boots, 95), 3), equivalent_at_margin=bool(np.percentile(boots, 95) < M), margin=M))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"test2_iia_pairwise_equiv_{TASK}.csv", index=False)

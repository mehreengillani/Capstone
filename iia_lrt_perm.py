# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Cross-check of the IIA likelihood-ratio test using a DATA-DRIVEN permutation null (no parametric model for the null).

For each (engine, base, removed item k): the 5 base rankings are restricted to the 5 surviving items and pooled with the
5 leave-one-out rankings; the pool is re-split at random 5/5 and the statistic
    S_k = penalised-NLL(one shared theta) - penalised-NLL(separate theta for the two halves)
is recomputed (full Plackett-Luce likelihood, shared display-position effect).  Engine statistic = mean over the 18
comparisons, null = mean of the permuted statistics at each permutation step (same aggregation as test2_iia_permutation.py).
Because the null is built from the data, it also absorbs noise that a fitted PL cannot generate (e.g. near-deterministic
rankers); it does NOT account for the six comparisons of a base sharing the same base rankings (see iia_calibration.py).
Usage: TASKS=long python iia_lrt_perm.py [n_perm] [folder]
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from iia_common import *
NP = int(sys.argv[1]) if len(sys.argv) > 1 else 200
FOLDER = sys.argv[2] if len(sys.argv) > 2 else "."
rng = np.random.default_rng(99)

def restrict(c, k_item, keep_items):
    """Return (R_local, P) of a composition's rankings restricted to keep_items, local index = position in keep_items."""
    loc = {d: i for i, d in enumerate(keep_items)}
    R, P = [], []
    for r, pi in zip(c["R"], c["PI"]):
        order = [c["items"][j] for j in r]; slot = {c["items"][j]: pi[j] for j in range(len(c["items"]))}
        kept = [d for d in order if d in loc]
        R.append([loc[d] for d in kept]); P.append([slot[d] for d in kept])
    return np.array(R), np.array(P)

def S_two_sample(Ra, Pa, Rb, Pb, model):
    K = Ra.shape[1]
    sh = model.fit([(np.vstack([Ra, Rb]), np.vstack([Pa, Pb]), K)], shared_theta=True)["nll"]
    sp = model.fit([(Ra, Pa, K), (Rb, Pb, K)], shared_theta=False)["nll"]
    return sh - sp

def run(task, use_position=True):
    model = PL(use_position=use_position); data = build_rankings(task, FOLDER); rows = []
    for eng in sorted({e for e, _ in data}):
        obs, nulls = [], []
        for base in sorted({b for e, b in data if e == eng}):
            cd = data[(eng, base)]; bc = next(c for c in cd.values() if c["variant"] == "base")
            for c in cd.values():
                if c["variant"] != "leave_one_out": continue
                keep = [d for d in bc["items"] if d != c["removed"]]
                Ra, Pa = restrict(bc, c["removed"], keep); Rb, Pb = restrict(c, None, keep)
                obs.append(S_two_sample(Ra, Pa, Rb, Pb, model))
                R = np.vstack([Ra, Rb]); P = np.vstack([Pa, Pb]); n = len(Ra); nul = np.empty(NP)
                for t in range(NP):
                    pi = rng.permutation(len(R)); a, b = pi[:n], pi[n:]
                    nul[t] = S_two_sample(R[a], P[a], R[b], P[b], model)
                nulls.append(nul)
        o = np.mean(obs); nm = np.mean(nulls, axis=0); p = (np.sum(nm >= o) + 1) / (NP + 1)
        rows.append(dict(task=task, engine=eng, position_model=use_position, observed_mean_S=round(o, 3), null_mean=round(nm.mean(), 3),
                         null_95=round(np.percentile(nm, 95), 3), p=round(p, 4)))
        print(rows[-1], flush=True)
    return rows

if __name__ == "__main__":
    tasks = os.environ.get("TASKS", "long,short").split(","); allrows = []
    for t in tasks: allrows += run(t, True)
    pd.DataFrame(allrows).to_csv(f"test2_iia_lrt_perm_{'_'.join(tasks)}.csv", index=False)

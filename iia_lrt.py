# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Strengthened IIA test (no API calls).

Assumption tested (Luce / Plackett-Luce IIA): within a base queue, the base composition and its six
leave-one-out (LOO) variants are all draws from ONE worth vector theta (the LOO rankings use a subset
of the items).  Under IIA a single theta explains all 7 compositions; under violation each
composition needs its own theta.

Statistic  : S_base = penalised-NLL(single shared theta) - penalised-NLL(one theta per composition)
             (a likelihood-ratio statistic on the FULL Plackett-Luce likelihood, using all 35 rankings
              of the base, with an optional display-position effect shared by all compositions).
Null       : parametric bootstrap from the fitted shared-theta model, simulated on the SAME display
             orders as the real runs, then refitted both ways.  This is cluster-aware: all 7
             compositions of a base share the same theta, so the shared base rankings are handled.
Engine stat: sum of S_base over the 3 bases (bases are separate data), null = sum of independent draws.
Usage      : python iia_lrt.py [B] [folder]        (B = bootstrap draws, default 300)
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from iia_common import *

B = int(sys.argv[1]) if len(sys.argv) > 1 else 300
FOLDER = sys.argv[2] if len(sys.argv) > 2 else "."
rng = np.random.default_rng(20261120)

def to_groups(comp_dict, base_items, shared):
    gs = []
    bix = {d: i for i, d in enumerate(base_items)}
    for cid, c in comp_dict.items():
        R = c["R"]; P = np.take_along_axis(c["PI"], R, axis=1)       # slot of the item at each rank
        if shared:   # express item indices in the base item space
            lut = np.array([bix[d] for d in c["items"]]); gs.append((lut[R], P, R.shape[1]))
        else:
            gs.append((R, P, R.shape[1]))
    return gs

def stat_and_fits(comp_dict, base_items, model):
    pooled = model.fit(to_groups(comp_dict, base_items, True), shared_theta=True)
    sep = model.fit(to_groups(comp_dict, base_items, False), shared_theta=False)
    return pooled["nll"] - sep["nll"], pooled, sep

def simulate(comp_dict, base_items, pooled):
    """Draw new rankings from the pooled model on the observed display orders (Gumbel-max trick)."""
    theta, beta = pooled["theta"], pooled["beta"]; bix = {d: i for i, d in enumerate(base_items)}
    new = {}
    for cid, c in comp_dict.items():
        m, K = c["R"].shape
        th = np.array([theta[bix[d]] for d in c["items"]])
        u = th[None, :] + beta[c["PI"]]                      # (m,K) utility per local item
        g = -np.log(-np.log(rng.random((m, K))))
        R = np.argsort(-(u + g), axis=1)                      # best -> worst
        new[cid] = dict(c, R=R)
    return new

def run_task(task, use_position):
    model = PL(use_position=use_position)
    data = build_rankings(task, FOLDER)
    rows = []
    for eng in sorted({e for e, _ in data}):
        obs, nulls, per_base = [], [], []
        for base in sorted({b for e, b in data if e == eng}):
            cd = data[(eng, base)]
            base_items = next(c["items"] for c in cd.values() if c["variant"] == "base")
            S, pooled, sep = stat_and_fits(cd, base_items, model)
            null = np.empty(B)
            for b in range(B):
                nd = simulate(cd, base_items, pooled)
                null[b] = stat_and_fits(nd, base_items, model)[0]
            obs.append(S); nulls.append(null)
            per_base.append((base, S, (np.sum(null >= S) + 1) / (B + 1)))
        tot = sum(obs); null_tot = np.sum(nulls, axis=0)
        p = (np.sum(null_tot >= tot) + 1) / (B + 1)
        rows.append(dict(task=task, engine=eng, position_model=use_position, observed_S=round(tot, 2),
                         null_mean=round(null_tot.mean(), 2), null_95=round(np.percentile(null_tot, 95), 2),
                         p=round(p, 4), **{f"p_{b}": round(pb, 3) for b, _, pb in per_base}))
        print(rows[-1], flush=True)
    return rows

if __name__ == "__main__":
    import os
    tasks = os.environ.get("TASKS", "long,short").split(",")
    poss = [p == "1" for p in os.environ.get("POS", "1,0").split(",")]
    tag = os.environ.get("TAG", "")
    t0 = time.time(); allrows = []
    for task in tasks:
        for pos in poss:
            allrows += run_task(task, pos)
    pd.DataFrame(allrows).to_csv(f"test2_iia_lrt_results{tag}.csv", index=False)
    print("done in", round(time.time() - t0), "s")

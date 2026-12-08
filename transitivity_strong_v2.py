# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Stronger transitivity statistics (no new API calls needed to run; more repeats per pair make it sharper).

Per engine and task, on pooled non-tie pair judgements (the two-item prompt does not depend on the composition, so all
judgements of an unordered pair are repeats):
 1. LRT: transitive Bradley-Terry (item worths + display-position effect) vs saturated model (free preference per pair +
    same position effect).  Null by parametric bootstrap from the fitted BT model on the same design.
 2. Weak stochastic transitivity: number of cyclic triples, bootstrap p (as before) .
 3. Moderate stochastic transitivity: for every chain x>y>z (pooled p_xy>.5, p_yz>.5) violation = max(0, min(p_xy,p_yz)-p_xz).
    Statistic M = mean violation over chains.  p-value from the same BT null.
 4. Equivalence: noise-corrected M (M minus null mean) with 95% upper bound from a nonparametric bootstrap of the judgements
    within pair; 'equivalent' if upper bound < margin (default 0.10 = 10 probability points).
Usage: python transitivity_strong.py <long|short> [B]
"""
import sys, itertools, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
task = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 500; MARGIN = float(os.environ.get("MARGIN", 0.10))
rng = np.random.default_rng(5)
d = pd.read_csv(f"test2_transitivity_runs_{task}.csv"); d = d[d.parse_ok.astype(str).str.lower() == "true"]
d = d[d.raw_answer.astype(str).str.upper() != "TIE"].copy()
d["i"] = d[["doc_a_id", "doc_b_id"]].min(axis=1); d["j"] = d[["doc_a_id", "doc_b_id"]].max(axis=1)
d["y"] = (d.answer == d.i).astype(float)
d["pos"] = np.where(np.where(d.flip, d.doc_b_id, d.doc_a_id) == d.i, 1.0, -1.0)   # +1 if i shown first

def prep(g):
    items = sorted(set(g.i) | set(g.j)); pairs = sorted(set(zip(g.i, g.j)))
    ix = {x: n for n, x in enumerate(items)}; px = {p: n for n, p in enumerate(pairs)}
    return items, pairs, g.i.map(ix).values, g.j.map(ix).values, np.array([px[p] for p in zip(g.i, g.j)])

def nll_terms(z, y): return np.sum(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y))

def fit_bt(I, J, y, pos, K):
    def f(p): return nll_terms(p[:K][I] - p[:K][J] + p[K] * pos, y) + 0.01 * np.sum(p[:K] ** 2)
    r = minimize(f, np.zeros(K + 1), method="L-BFGS-B"); return r.x[:K], r.x[K], r.fun

def fit_sat(P, y, pos, npair):
    def f(p): return nll_terms(p[:npair][P] + p[npair] * pos, y) + 0.01 * np.sum(p[:npair] ** 2)
    r = minimize(f, np.zeros(npair + 1), method="L-BFGS-B"); return r.fun

def pooled_p(pairs, P, y, npair):
    k = np.bincount(P, weights=y, minlength=npair); n = np.bincount(P, minlength=npair)
    return {pairs[m]: (k[m] / n[m] if n[m] else .5) for m in range(npair)}

def stats(pp, items):
    cyc = 0; viol = []
    get = lambda x, y_: pp[(x, y_)] if (x, y_) in pp else (1 - pp[(y_, x)] if (y_, x) in pp else None)
    for a, b, c in itertools.combinations(items, 3):
        if None in (get(a, b), get(b, c), get(a, c)): continue
        for x, y_, z in itertools.permutations((a, b, c)):
            pxy, pyz, pxz = get(x, y_), get(y_, z), get(x, z)
            if pxy > .5 and pyz > .5:
                viol.append(max(0.0, min(pxy, pyz) - pxz))
                if pxz < .5: cyc += 1
    return cyc, (np.mean(viol) if viol else 0.0)

print(f"TASK {task}: non-tie rows={len(d)}  (B={B})"); rows = []
for e, g in d.groupby("engine"):
    items, pairs, I, J, P = prep(g); K, npair = len(items), len(pairs)
    y, pos = g.y.values, g.pos.values
    th, gam, nb = fit_bt(I, J, y, pos, K); ns = fit_sat(P, y, pos, npair)
    lrt = 2 * (nb - ns); cyc0, M0 = stats(pooled_p(pairs, P, y, npair), items)
    pr = 1 / (1 + np.exp(-(th[I] - th[J] + gam * pos))); L, C, Ms = [], [], []
    for _ in range(B):
        ys = (rng.random(len(y)) < pr).astype(float)
        t2, g2, nb2 = fit_bt(I, J, ys, pos, K); L.append(2 * (nb2 - fit_sat(P, ys, pos, npair)))
        c2, m2 = stats(pooled_p(pairs, P, ys, npair), items); C.append(c2); Ms.append(m2)
    L, C, Ms = map(np.array, (L, C, Ms)); pl = (np.sum(L >= lrt) + 1) / (B + 1); pc = (np.sum(C >= cyc0) + 1) / (B + 1); pm = (np.sum(Ms >= M0) + 1) / (B + 1)
    boots = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(np.where(P == m)[0], (P == m).sum()) for m in range(npair)])
        boots.append(max(stats(pooled_p(pairs, P[idx], y[idx], npair), items)[1] - Ms.mean(), 0))
    ub = np.percentile(boots, 95)
    rows.append(dict(task=task, engine=e, n_per_pair=round(len(y) / npair, 1), position_gamma=round(gam, 2), LRT=round(lrt, 1), LRT_null_mean=round(L.mean(), 1), LRT_p=round(pl, 4),
                     cyclic_chains=cyc0, cyc_null_mean=round(C.mean(), 2), cyc_p=round(pc, 4), mod_violation=round(M0, 3), mod_null_mean=round(Ms.mean(), 3), mod_p=round(pm, 4),
                     mod_corrected=round(max(M0 - Ms.mean(), 0), 3), upper95=round(ub, 3), equivalent=bool(ub < MARGIN)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"test2_transitivity_strong_{task}.csv", index=False)

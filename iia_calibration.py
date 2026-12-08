# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Calibration check of the EXISTING permutation test (test2_iia_permutation.py), no API calls.

We generate data for which IIA is TRUE (one Plackett-Luce worth vector shared by a base composition and its six
leave-one-out variants, 5 rankings each, random display orders) and apply the existing test exactly as written
(choix.ilsr_pairwise on adjacent pairs, mean delta^2, per-comparison permutation null averaged over comparisons).
If the test is well calibrated it should reject at about 5% when IIA is true.  A higher rate means its
p-values are optimistic (e.g. because the six comparisons of a base share the same base rankings).
Usage: python iia_calibration.py [n_datasets] [n_perm]
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from choix import ilsr_pairwise
NDS = int(sys.argv[1]) if len(sys.argv) > 1 else 150
NP = int(sys.argv[2]) if len(sys.argv) > 2 else 200
rng = np.random.default_rng(11)

def fit_pl(rankings):
    items = sorted({i for r in rankings for i in r}); ix = {v: k for k, v in enumerate(items)}
    p = ilsr_pairwise(len(items), [(ix[r[i]], ix[r[i + 1]]) for r in rankings for i in range(len(r) - 1)], alpha=0.01)
    return dict(zip(items, p))

def mean_d2(a, b, common):
    wa, wb = fit_pl(a), fit_pl(b)
    d = [((wa[i] - wa[j]) - (wb[i] - wb[j])) ** 2 for x, i in enumerate(common) for j in common[x + 1:]]
    return float(np.mean(d))

def draw(theta_items, items, beta, n):
    K = len(items); out = []
    for _ in range(n):
        slot = rng.permutation(K)
        u = np.array([theta_items[i] for i in items]) + beta[slot]
        g = -np.log(-np.log(rng.random(K)))
        out.append([items[j] for j in np.argsort(-(u + g))])
    return out

def one_dataset(theta, beta):
    items = list(range(6)); base = draw(theta, items, beta, 5)
    obs, nulls = [], []
    for k in items:
        loo_items = [i for i in items if i != k]; loo = draw(theta, loo_items, beta, 5)
        b_ind = [[d for d in r if d != k] for r in base]
        obs.append(mean_d2(b_ind, loo, loo_items))
        pooled = b_ind + loo; nul = np.empty(NP)
        for t in range(NP):
            pi = rng.permutation(10); nul[t] = mean_d2([pooled[q] for q in pi[:5]], [pooled[q] for q in pi[5:]], loo_items)
        nulls.append(nul)
    o = np.mean(obs); nm = np.mean(nulls, axis=0)
    return (np.sum(nm >= o) + 1) / (NP + 1)

if __name__ == "__main__":
    settings = {"worth sd 1.0, no position effect": (np.linspace(-1.5, 1.5, 6), np.zeros(6)),
                "worth sd 1.0, strong position effect": (np.linspace(-1.5, 1.5, 6), np.array([0, -0.3, -0.1, -0.6, -2.2, -1.3])),
                "worth sd 0.4 (near-indifferent)": (np.linspace(-0.6, 0.6, 6), np.zeros(6))}
    for name, (th, be) in settings.items():
        t0 = time.time(); ps = np.array([one_dataset(th, be) for _ in range(NDS)])
        print(f"{name}: false-positive rate at 5% = {np.mean(ps < .05):.3f}, at 10% = {np.mean(ps < .10):.3f}, "
              f"mean p = {ps.mean():.3f} (should be ~0.5)  [{NDS} datasets, {round(time.time()-t0)} s]", flush=True)

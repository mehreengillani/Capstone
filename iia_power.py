# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Power analysis for the strengthened IIA test (no API calls).

Question answered: if an engine really violates IIA by an amount d (log-odds), how often would a
base-queue design with n repeats per composition detect it, and how many extra API calls does that need?

Violation model: in each leave-one-out composition k the log-worth of every surviving item is shifted by
d * z (z ~ N(0,1), fixed within that composition) - a 'context effect' of standard deviation d.
Base worths and the position effect are copied from a fitted engine (default: OpenAI, long task, base C1).
Critical value = 95th percentile of the statistic under d = 0 (same design), so no nested bootstrap is needed.
Usage: python iia_power.py [n_sims] [folder]
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
sys.argv = sys.argv[:1] + ["10"] + sys.argv[2:]          # keep iia_lrt's import-time argv parsing quiet
import iia_lrt as L
from iia_common import *

NSIM = int(os.environ.get("NSIM", 150)); FOLDER = sys.argv[2] if len(sys.argv) > 2 else "."
rng = np.random.default_rng(7)

def make_design(theta, beta, d, n_base, n_loo, loo_items):
    items = [f"i{j}" for j in range(6)]; comp = {}
    def draw(th_vec, local_items, n):
        K = len(local_items); PI = np.array([rng.permutation(K) for _ in range(n)])     # slot of local item j
        u = th_vec[None, :] + beta[PI]; g = -np.log(-np.log(rng.random((n, K))))
        return np.argsort(-(u + g), axis=1), PI
    R, PI = draw(theta, items, n_base)
    comp["base"] = dict(items=items, R=R, PI=PI, variant="base", removed=None)
    for k in loo_items:
        keep = [j for j in range(6) if j != k]; th = theta[keep] + d * rng.standard_normal(5)
        R, PI = draw(th, [items[j] for j in keep], n_loo)
        comp[f"minus{k}"] = dict(items=[items[j] for j in keep], R=R, PI=PI, variant="leave_one_out", removed=items[k])
    return comp, items

def S_of(comp, items, model):
    return L.stat_and_fits(comp, items, model)[0]

def main():
    # reference worths / position effect from the real OpenAI long-task base C1
    data = build_rankings("long", FOLDER); model = PL(use_position=True)
    cd = data[("openai", "C1")]; bi = next(c["items"] for c in cd.values() if c["variant"] == "base")
    _, pooled, _ = L.stat_and_fits(cd, bi, model)
    theta = pooled["theta"] - pooled["theta"].mean(); beta = pooled["beta"]
    print("reference theta sd", round(theta.std(), 2), "beta", np.round(beta, 2), flush=True)
    designs = {                                  # name: (n_base, n_loo, which LOO items) ; calls per base = n_base + n_loo*len(loo)
        "current: base5 + 6 LOO x5   (35 calls)": (5, 5, range(6)),
        "base10 + 6 LOO x10          (70 calls)": (10, 10, range(6)),
        "base20 + 6 LOO x20         (140 calls)": (20, 20, range(6)),
        "base30 + 6 LOO x30         (210 calls)": (30, 30, range(6)),
        "base20 + 3 LOO x20          (80 calls)": (20, 20, range(3)),
    }
    model = PL(use_position=True); rows = []
    for name, (nb, nl, loo) in designs.items():
        loo = list(loo); t0 = time.time()
        null = np.array([S_of(*make_design(theta, beta, 0.0, nb, nl, loo), model) for _ in range(NSIM)])
        crit = np.percentile(null, 95)
        for d in [0.25, 0.5, 0.75, 1.0]:
            S = np.array([S_of(*make_design(theta, beta, d, nb, nl, loo), model) for _ in range(NSIM)])
            rows.append(dict(design=name, calls_per_base=nb + nl * len(loo), d=d, power=round(float((S > crit).mean()), 2), crit95=round(float(crit), 2)))
            print(rows[-1], flush=True)
        print(name, "done", round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv("test2_iia_power.csv", index=False)

if __name__ == "__main__":
    main()

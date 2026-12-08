# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Shared helpers for the strengthened IIA analysis (no API calls).

Loads the stored Test 2 rankings, reconstructs the display position of every item
from the stored shuffle seed, and fits a Plackett-Luce model with the FULL likelihood
(every choice stage, not just adjacent pairs) plus an optional display-position effect.
"""
import json, random, re
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

TASKS = {
    "long":  ("test2_runs.csv",       "test2_compositions.json"),
    "short": ("test2_short_runs.csv", "test2_compositions_short.json"),
    "long20": ("test2_runs_merged20.csv", "test2_compositions_long_all.json"),
    "short20": ("test2_short_runs_merged20.csv", "test2_compositions_short.json"),
}
MAXK = 6

def load_task(task, folder="."):
    runs_csv, comps_json = TASKS[task]
    runs = pd.read_csv(f"{folder}/{runs_csv}")
    runs = runs[runs.parse_ok.astype(str).str.lower() == "true"].copy()
    comps = {c["composition_id"]: c for c in json.load(open(f"{folder}/{comps_json}"))}
    return runs, comps

def display_positions(doc_ids, seed):
    """Replicates build_prompt(): shuffle indices with random.Random(seed); label j shows item indices[j]."""
    rng = random.Random(int(seed))
    idx = list(range(len(doc_ids)))
    rng.shuffle(idx)
    return {doc_ids[i]: p for p, i in enumerate(idx)}          # item -> 0-based display slot

def build_rankings(task, folder="."):
    """Return dict[(engine, base)] -> dict[composition_id] -> (items, R, P)
       items: list of item ids of that composition; R: (m,K) item indices (best->worst);
       P: (m,K) display slot (0-based) of the item at each rank."""
    runs, comps = load_task(task, folder)
    out = {}
    for (eng, cid), g in runs.groupby(["engine", "composition_id"]):
        c = comps[cid]; items = list(c["doc_ids"]); K = len(items)
        ix = {d: i for i, d in enumerate(items)}
        R, PI = [], []
        for r in g.itertuples():
            order = [getattr(r, f"rank_{k}_doc_id") for k in range(1, K + 1)]
            pos = display_positions(items, r.doc_order_seed)
            R.append([ix[d] for d in order]); PI.append([pos[d] for d in items])   # PI[j] = slot of local item j
        out.setdefault((eng, c["base_composition"]), {})[cid] = dict(
            items=items, R=np.array(R), PI=np.array(PI), variant=c["variant_type"], removed=c["removed_doc"])
    return out

# ---------------- Plackett-Luce with position effect ----------------
class PL:
    """Penalised full-likelihood Plackett-Luce.  utility(i) = theta[item] + beta[slot(i)].
    Several 'groups' (compositions) may have their own theta and share one beta."""
    def __init__(self, ridge_theta=0.05, ridge_beta=0.5, use_position=True):
        self.rt, self.rb, self.pos = ridge_theta, ridge_beta, use_position

    @staticmethod
    def _group_nll(theta, beta, R, P):
        m, K = R.shape
        U = theta[R] + beta[P]                              # (m,K) utilities in ranked order
        dU = np.zeros_like(U); nll = 0.0
        for s in range(K - 1):
            M = U[:, s:]; lse = logsumexp(M, axis=1)
            nll += np.sum(lse - U[:, s])
            dU[:, s:] += np.exp(M - lse[:, None]); dU[:, s] -= 1.0
        return nll, dU

    def fit(self, groups, shared_theta=False):
        """groups: list of (R,P,K).  If shared_theta, all groups use ONE theta (size Kmax); else one each."""
        Ks = [g[2] for g in groups]
        if shared_theta:
            sizes = [max(Ks)]; offs = [0] * len(groups); n_theta = max(Ks)
        else:
            sizes = Ks; offs = np.concatenate([[0], np.cumsum(Ks)[:-1]]).astype(int); n_theta = sum(Ks)
        nb = MAXK if self.pos else 0
        def f(x):
            th = x[:n_theta]; be = np.concatenate([[0.0], x[n_theta:n_theta + nb - 1]]) if self.pos else np.zeros(MAXK)
            tot = 0.0; gth = np.zeros(n_theta); gbe = np.zeros(MAXK)
            for (R, P, K), o in zip(groups, offs):
                t = th if shared_theta else th[o:o + K]
                v, dU = self._group_nll(t, be, R, P)
                tot += v
                np.add.at(gth, o + R, dU); np.add.at(gbe, P, dU)
            # ridge: sum-to-zero-ish penalty on theta per block, ridge on beta
            if shared_theta: blocks = [(0, n_theta)]
            else: blocks = [(o, o + K) for o, K in zip(offs, Ks)]
            for a, b in blocks:
                tot += 0.5 * self.rt * np.sum(th[a:b] ** 2); gth[a:b] += self.rt * th[a:b]
            if self.pos:
                tot += 0.5 * self.rb * np.sum(be[1:] ** 2); gbe[1:] += self.rb * be[1:]
                g = np.concatenate([gth, gbe[1:]])
            else: g = gth
            return tot, g
        x0 = np.zeros(n_theta + (nb - 1 if self.pos else 0))
        r = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 200})
        th = r.x[:n_theta]; be = np.concatenate([[0.0], r.x[n_theta:]]) if self.pos else np.zeros(MAXK)
        return dict(nll=r.fun, theta=th, beta=be, offs=list(offs), Ks=Ks, shared=shared_theta)

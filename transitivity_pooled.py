# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
# transitivity_pooled.py
# Pooled, noise-aware transitivity analysis.  Usage: python transitivity_pooled.py <long|short> [csv_path]
# Key fact: the pair prompt shows ONLY the two items, so composition_id does not change the prompt.
# Judgements of the same unordered pair across compositions are therefore repeats, and the 21
# "compositions" are not independent tests. We pool by pair, then test cycles against a transitive
# Bradley-Terry + position-bias null (parametric bootstrap).
import sys, itertools, collections
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest

task = sys.argv[1] if len(sys.argv) > 1 else "long"
path = sys.argv[2] if len(sys.argv) > 2 else f"test2_transitivity_runs_{task}.csv"
d = pd.read_csv(path)
d = d[d.parse_ok.astype(str).str.lower() == "true"].copy()
d["tie"] = d.raw_answer.astype(str).str.upper() == "TIE"
s = d[~d.tie].copy()
s["i"] = s[["doc_a_id", "doc_b_id"]].min(axis=1)
s["j"] = s[["doc_a_id", "doc_b_id"]].max(axis=1)
s["i_wins"] = (s.answer == s.i).astype(int)
# slot: +1 if item i was shown in slot A, -1 if in slot B
shown_first = np.where(s.flip, s.doc_b_id, s.doc_a_id)
s["i_first"] = np.where(shown_first == s.i, 1, -1)

def cyc_triples(win):
    items = sorted({x for p in win for x in p}); cyc = dec = 0
    for a, b, c in itertools.combinations(items, 3):
        es = []
        for x, y in [(a, b), (b, c), (a, c)]:
            if (x, y) in win: es.append((x, y))
            elif (y, x) in win: es.append((y, x))
            else: break
        else:
            dec += 1
            if len(set(w for w, _ in es)) == 3: cyc += 1   # every node wins exactly once -> 3-cycle
    return cyc, dec

def pooled_win(df_):
    win = {}
    for (i, j), h in df_.groupby(["i", "j"]):
        k, n = h.i_wins.sum(), len(h)
        if 2 * k > n: win[(i, j)] = 1
        elif 2 * k < n: win[(j, i)] = 1
    return win

def fit_bt(df_, items):
    ix = {x: n for n, x in enumerate(items)}
    I = df_.i.map(ix).values; J = df_.j.map(ix).values
    y = df_.i_wins.values; pos = df_.i_first.values
    def nll(p):
        th, g = p[:-1], p[-1]
        z = th[I] - th[J] + g * pos
        return np.sum(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)) + 0.01 * np.sum(th ** 2)
    r = minimize(nll, np.zeros(len(items) + 1), method="L-BFGS-B")
    return r.x[:-1], r.x[-1]

rng = np.random.default_rng(0)
print(f"TASK {task}: rows={len(d)}  ties={d.tie.mean():.1%}")
for e, g in s.groupby("engine"):
    ge = d[d.engine == e]
    tie_rate = ge.tie.mean()
    k = (g.raw_answer == "A").sum(); n = len(g)
    p_slot = binomtest(k, n, .5).pvalue
    win = pooled_win(g); cy, de = cyc_triples(win)
    items = sorted(set(g.i) | set(g.j))
    th, gam = fit_bt(g, items)
    # parametric bootstrap under a transitive BT+position model, same design (same rows, same slots)
    ix = {x: n_ for n_, x in enumerate(items)}
    z = th[g.i.map(ix).values] - th[g.j.map(ix).values] + gam * g.i_first.values
    pr = 1 / (1 + np.exp(-z)); sims = []
    for _ in range(2000):
        gg = g.assign(i_wins=(rng.random(len(g)) < pr).astype(int))
        sims.append(cyc_triples(pooled_win(gg))[0])
    sims = np.array(sims); p = (np.sum(sims >= cy) + 1) / (len(sims) + 1)
    print(f"{e:11s} tie={tie_rate:5.1%} slotA={k/n:.3f} (p={p_slot:.3f}) BT-position gamma={gam:+.2f} | "
          f"pooled cyclic triples {cy}/{de}  null mean={sims.mean():.2f} 95th={np.percentile(sims,95):.0f} p={p:.3f}")

# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Test 3 follow-up analysis. Run from the Capstone folder after the follow-up collection:  python t3_analyze_title.py
Uses test3_pairs_<engine>.csv (full title + placebo, Day 3) and test3_pairs_title_<engine>.csv (query-words-only and framing-only, new).
Effect = P(variant preferred) - P(title_placebo preferred), points, tie = 0.5, unit = page (n=12), averaged over engines for the primary tests.
PRIMARY (Holm over 2): title_query vs placebo, title_frame vs placebo.  Then: query minus frame, and additivity (full - query - frame).
"""
import glob, itertools, numpy as np, pandas as pd
old = pd.concat([pd.read_csv(f) for f in glob.glob("test3_pairs_[cop]*.csv") if "title" not in f]); new = pd.concat([pd.read_csv(f) for f in glob.glob("test3_pairs_title_*.csv")])
D = pd.concat([old[old.variant.isin(["title_treat", "title_placebo"])], new]); D = D[D.parse_ok.astype(str).str.lower() == "true"]
D["s"] = D.preferred.map({"variant": 1.0, "TIE": 0.5, "original": 0.0})
print("calls per engine x variant:\n", D.groupby(["engine", "variant"]).size().unstack().to_string(), "\n")
P = D.groupby(["engine", "page_id", "variant"]).s.mean().mul(100).rename("p").reset_index()
rng = np.random.default_rng(11)
def ci(x, B=5000): return np.percentile(rng.choice(x, (B, len(x))).mean(1), [2.5, 97.5])
def p_sf(x):
    x = np.asarray(x); fl = np.array(list(itertools.product([1, -1], repeat=len(x)))); return float((np.abs((fl * x).mean(1)) >= abs(x.mean()) - 1e-12).mean())
def table(sub):  # page x variant, effects vs placebo
    W = sub.groupby(["page_id", "variant"]).p.mean().unstack(); return pd.DataFrame({k: W[k] - W["title_placebo"] for k in ["title_treat", "title_query", "title_frame"]})
def report(E, label):
    rows = []
    for k, x in E.items(): lo, hi = ci(x.dropna().values); rows.append(dict(level=label, contrast=k, effect_pts=x.mean(), ci_lo=lo, ci_hi=hi, p_signflip=p_sf(x.dropna().values)))
    return pd.DataFrame(rows)
E = table(P); G = pd.DataFrame({"full title": E.title_treat, "query words only": E.title_query, "framing only": E.title_frame, "query minus framing": E.title_query - E.title_frame,
                                "full minus (query+framing)": E.title_treat - E.title_query - E.title_frame})
R = report(G, "ALL ENGINES"); prim = R[R.contrast.isin(["query words only", "framing only"])].copy(); prim["p_holm"] = np.minimum(1, prim.p_signflip * 2)
print("PRIMARY (Holm over 2):"); print(prim.round(3).to_string(index=False)); print("\nCONTRASTS:"); print(R[~R.contrast.isin(["query words only", "framing only"])].round(3).to_string(index=False))
print("\nPER ENGINE (descriptive):")
for e in sorted(P.engine.unique()):
    Ee = table(P[P.engine == e]); Ge = pd.DataFrame({"full title": Ee.title_treat, "query words only": Ee.title_query, "framing only": Ee.title_frame, "query minus framing": Ee.title_query - Ee.title_frame})
    print(report(Ge, e).round(2).to_string(index=False, header=(e == sorted(P.engine.unique())[0])))
tie = 1 - (D.assign(d=D.preferred != "TIE").groupby(["engine", "variant"]).d.mean()); print("\nTIE RATE:"); print(tie.unstack().round(2).to_string())

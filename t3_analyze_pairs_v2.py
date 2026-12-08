# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Test 3, Day 4: analyse test3_pairs_<engine>.csv  (run from the Capstone folder after Day 3).
For each page and variant: P(variant preferred) with ties = 0.5.  Effect of an edit = P(treat) - P(placebo), in percentage points,
using the same page, so page differences cancel.  Unit = page (n = 12).  Per engine and edit:
  PRIMARY (3 tests, pre-registered): each edit's effect averaged over the 3 engines per page, page-bootstrap 95% CI, exact sign-flip p (4,096 flips), Holm over the 3.
  SECONDARY (descriptive): the same per engine, uncorrected p.
H1 (title framing is bigger on vendor pages): vendor-mean minus listicle-mean of the title effect (6 vs 6 pages, bootstrap CI).
Also: identical (identical copy) shows the pure position/tie behaviour; compare title_placebo etc. to it.
Margin for 'no meaningful effect': +/- 10 points.  Usage: python t3_analyze_pairs.py [pairs_dir]
"""
import sys, glob, itertools, numpy as np, pandas as pd
d = sys.argv[1] if len(sys.argv) > 1 else "."
D = pd.concat([pd.read_csv(f) for f in glob.glob(f"{d}/test3_pairs_*.csv")]); D = D[D.parse_ok.astype(str).str.lower() == "true"]
D["s"] = D.preferred.map({"variant": 1.0, "TIE": 0.5, "original": 0.0})
P = D.groupby(["engine", "group", "page_id", "variant"]).s.mean().mul(100).rename("p").reset_index()
n_calls = D.groupby(["engine", "variant"]).size().unstack(); print("completed calls per engine x variant:\n", n_calls.to_string(), "\n")
print("P(variant preferred), mean over pages [identical = identical copy; 50 = no preference]:")
print(P.groupby(["engine", "variant"]).p.mean().unstack().round(1).to_string(), "\n")
rng = np.random.default_rng(2026)
def ci(x, B=5000): b = rng.choice(x, (B, len(x))).mean(1); return np.percentile(b, [2.5, 97.5])
def signflip_p(x):
    x = np.asarray(x); obs = abs(x.mean()); fl = np.array(list(itertools.product([1, -1], repeat=len(x)))); return float((np.abs((fl * x).mean(1)) >= obs - 1e-12).mean())
def effects(sub):
    out = {}
    for kind in ("title", "rec", "stat"):
        t = sub[sub.variant == f"{kind}_treat"].groupby("page_id").p.mean(); pl = sub[sub.variant == f"{kind}_placebo"].groupby("page_id").p.mean()
        out[kind] = (t - pl).dropna()
    return out
def summarise(eff, label):
    rows = []
    for kind, x in eff.items():
        lo, hi = ci(x.values); rows.append(dict(level=label, edit=kind, n_pages=len(x), effect_pts=x.mean(), ci_lo=lo, ci_hi=hi, p_signflip=signflip_p(x.values)))
    return pd.DataFrame(rows)
prim = summarise(effects(P), "ALL ENGINES (primary)").sort_values("p_signflip").reset_index(drop=True); m = len(prim)
prim["p_holm"] = np.minimum(1, np.maximum.accumulate([(m - i) * p for i, p in enumerate(prim.p_signflip)]))
prim["verdict"] = np.where((prim.ci_lo > -10) & (prim.ci_hi < 10), "no meaningful effect (inside +/-10)", np.where(prim.p_holm < .05, "EFFECT", "inconclusive"))
print("PRIMARY: edit effect = P(treat) - P(placebo), points, averaged over engines:"); print(prim.round(3).to_string(index=False), "\n")
sec = pd.concat([summarise(effects(P[P.engine == e]), e) for e in sorted(P.engine.unique())])
print("SECONDARY (per engine, uncorrected):"); print(sec.round(3).to_string(index=False), "\n")
print("H1: title effect, vendor pages minus listicle pages (average over engines, then per engine)")
for e in ["ALL"] + sorted(P.engine.unique()):
    sub = P if e == "ALL" else P[P.engine == e]
    t = effects(sub)["title"]; g = sub.drop_duplicates("page_id").set_index("page_id").group
    v, l = t[g[t.index] == "vendor"].values, t[g[t.index] == "listicle"].values
    bs = [rng.choice(v, len(v)).mean() - rng.choice(l, len(l)).mean() for _ in range(5000)]
    print(f"  {e}: vendor {v.mean():+.1f}  listicle {l.mean():+.1f}  diff {v.mean()-l.mean():+.1f}  95% CI [{np.percentile(bs,2.5):+.1f}, {np.percentile(bs,97.5):+.1f}]")

# ---- v2 additions: real data have MANY ties (engines call near-identical pages equal; placebo/identical ~ all ties).
# A tie = "no preference", so the primary analysis (tie = 0.5) is right, but it dilutes effects.  Two secondary views:
D["decisive"] = (D.preferred != "TIE")
print("\nTIE RATE by engine x variant (identical copy should be ~100%):")
print((1 - D.groupby(["engine", "variant"]).decisive.mean()).unstack().round(2).to_string())
print("\nSECONDARY A: how much MORE decisive is the real edit than its placebo (share of calls that are not ties, points)")
rows = []
for e in sorted(D.engine.unique()):
    for kind in ("title", "rec", "stat"):
        t = D[(D.engine == e) & (D.variant == f"{kind}_treat")].groupby("page_id").decisive.mean(); pl = D[(D.engine == e) & (D.variant == f"{kind}_placebo")].groupby("page_id").decisive.mean()
        x = ((t - pl).dropna() * 100); lo, hi = ci(x.values); rows.append(dict(engine=e, edit=kind, more_decisive_pts=x.mean(), ci_lo=lo, ci_hi=hi))
print(pd.DataFrame(rows).round(1).to_string(index=False))
print("\nSECONDARY B: among decisive calls only, % favouring the edited version (50 = none; pooled over pages; pages with no decisive calls are dropped)")
rows = []
for e in sorted(D.engine.unique()):
    for v in ("title_treat", "title_placebo", "rec_treat", "rec_placebo", "stat_treat", "stat_placebo"):
        s = D[(D.engine == e) & (D.variant == v) & D.decisive]; pg = s.groupby("page_id").s.mean() * 100
        rows.append(dict(engine=e, variant=v, n_decisive=len(s), pages_with_data=len(pg), pct_favour_edit=s.s.mean() * 100 if len(s) else np.nan,
                         page_boot_lo=ci(pg.values)[0] if len(pg) > 1 else np.nan, page_boot_hi=ci(pg.values)[1] if len(pg) > 1 else np.nan))
print(pd.DataFrame(rows).round(1).to_string(index=False))

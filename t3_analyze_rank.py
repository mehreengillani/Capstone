# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Test 3 ranking check, step 3: did the query-words title move the page up in a six-page ranking, beyond what the placebo title did?
Usage:  python t3_analyze_rank.py [folder]        (folder with test3_rank_<engine>.csv files; default = current folder)
Outcome per ranking: score = (6 - rank) / 5   (1 = ranked first, 0 = ranked last; one rank position = 0.2).
Because the shuffle order is shared by the three versions of a queue in a repeat, each (queue, repeat, engine) gives a PAIRED difference
(title_query - title_placebo).  Differences are averaged within page, then over engines; the PAGE is the unit (n = 12).
PRIMARY test (one only, so no multiplicity correction): title_query minus title_placebo, pooled over the engines.
Secondary / descriptive: query vs original, placebo vs original, per engine, per page group, top-1 rate.
Inference: page-bootstrap 95% CI (5,000 resamples) and exact sign-flip permutation p (all 4,096 sign patterns).
Equivalence margin: +-0.10 score (half a rank position), a convention like the +-10-point margin used for the pairwise results.
"""
import glob, itertools, os, sys
import numpy as np, pandas as pd

MARGIN = 0.10
def load(folder="."):
    fr = [pd.read_csv(p, dtype={"page_id": str, "queue_id": str}) for p in sorted(glob.glob(os.path.join(folder, "test3_rank_*.csv")))]
    d = pd.concat(fr, ignore_index=True)
    d = d[d.parse_ok.astype(str).str.lower() == "true"].copy()
    d["score"] = (6 - d.target_rank.astype(float)) / 5
    d["top1"] = (d.target_rank.astype(float) == 1).astype(float)
    return d

def paired(d, a, b, col="score"):
    """one row per (page, queue, rep, engine) with condition a minus condition b; complete pairs only"""
    w = d.pivot_table(index=["page_id", "group", "queue_id", "rep", "engine"], columns="condition", values=col, aggfunc="mean").dropna(subset=[a, b])
    w = w.reset_index(); w["diff"] = w[a] - w[b]; return w

def page_effects(w, engines=None):
    """mean over (queue, rep) within page-engine, then equal-weight mean over engines -> one number per page"""
    if engines is not None: w = w[w.engine.isin(engines)]
    pe = w.groupby(["page_id", "group", "engine"])["diff"].mean().reset_index()
    return pe.groupby(["page_id", "group"])["diff"].mean().reset_index()

SIGNS = np.array(list(itertools.product([1, -1], repeat=12)))
def infer(x, n_boot=5000, seed=1):
    x = np.asarray(x, float); n = len(x); rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, n, (n_boot, n))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    signs = SIGNS if n == 12 else np.array(list(itertools.product([1, -1], repeat=n)))
    flips = (signs * x).mean(1); p = float(np.mean(np.abs(flips) >= abs(x.mean()) - 1e-12))
    return x.mean(), lo, hi, p

def fmt(label, x, scale=1.0, unit="", n=None):
    m, lo, hi, p = infer(x); return f"  {label:<34} {m*scale:+7.3f}{unit}  95% CI {lo*scale:+.3f} to {hi*scale:+.3f}   p = {p:.4f}   (pages = {len(x)})"

def main(folder="."):
    d = load(folder)
    print(f"rankings used: {len(d)}  | engines: {sorted(d.engine.unique())}  | pages: {d.page_id.nunique()}  | queues: {d.queue_id.nunique()}  | repeats up to {d.rep.max()}")
    print("\nMean target score by version (1 = always first, 0 = always last; expected 0.5 if the page ranked at random):")
    t = d.pivot_table(index="engine", columns="condition", values="score", aggfunc="mean")[["original", "title_placebo", "title_query"]]
    t.loc["all"] = d.groupby("condition").score.mean()[["original", "title_placebo", "title_query"]]; print(t.round(3).to_string())
    print("\nMean target RANK by version (1 = best; 3.5 = random):")
    t2 = d.assign(r=d.target_rank.astype(float)).pivot_table(index="engine", columns="condition", values="r", aggfunc="mean")[["original", "title_placebo", "title_query"]]; print(t2.round(2).to_string())

    wq = paired(d, "title_query", "title_placebo"); pe = page_effects(wq)
    print("\n=== PRIMARY: title_query minus title_placebo (score units; x5 = rank positions) ===")
    m, lo, hi, p = infer(pe["diff"]); print(fmt("pooled over engines", pe["diff"]) + f"   = {m*5:+.2f} rank positions")
    verdict = "inside" if (lo > -MARGIN and hi < MARGIN) else "NOT inside"
    print(f"  95% CI {verdict} the +-{MARGIN:.2f} equivalence margin (half a rank position)")
    print(f"  pages whose effect is positive: {(pe['diff'] > 0).sum()} of {len(pe)}")
    print("\n=== Secondary (descriptive) ===")
    for a, b, lab in (("title_query", "original", "title_query minus original"), ("title_placebo", "original", "title_placebo minus original")):
        print(fmt(lab, page_effects(paired(d, a, b))["diff"]))
    print("  per engine, title_query minus title_placebo:")
    for e in sorted(d.engine.unique()):
        print(fmt(f"    {e}", page_effects(wq, [e])["diff"]))
    print("  per page group (6 pages each; wide intervals expected):")
    for g in ("vendor", "listicle"):
        print(fmt(f"    {g}", pe[pe.group == g]["diff"]))
    v, l = pe[pe.group == "vendor"]["diff"].values, pe[pe.group == "listicle"]["diff"].values
    rng = np.random.default_rng(2); bd = [rng.choice(v, 6).mean() - rng.choice(l, 6).mean() for _ in range(5000)]
    print(f"    vendor minus listicle {v.mean()-l.mean():+.3f}  95% CI {np.percentile(bd,2.5):+.3f} to {np.percentile(bd,97.5):+.3f}")
    wt = paired(d, "title_query", "title_placebo", "top1"); pt = page_effects(wt)
    print("  chance of being ranked FIRST, title_query minus title_placebo (percentage points):")
    print(fmt("    pooled", pt["diff"], 100, " pts"))
    print("\n  prompt position of the target (descriptive; same across versions by design):")
    print(d.groupby("target_position").score.mean().round(3).to_string())
    pe.to_csv("test3_rank_page_effects.csv", index=False)
    print("\nsaved test3_rank_page_effects.csv")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")

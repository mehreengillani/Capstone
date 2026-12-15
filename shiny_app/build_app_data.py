"""Build the compact, aggregated tables that the Shiny app reads.

Run from the repository root, after unzipping the data bundle there (see DATA.md):

    python shiny_app/build_app_data.py

What it does: executes the three results notebooks' code cells (test1_results.ipynb, test2_results.ipynb,
test3_results.ipynb) in memory, so every number comes from the same code as the report, then saves
the aggregated results to shiny_app/data/*.parquet.

Only aggregates are written. No raw answer text, no page text and no URLs leave the data bundle.
"""
import contextlib
import io
import itertools
import json
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
os.chdir(ROOT)
sys.path.insert(0, ROOT)

ENG = ["claude", "openai", "perplexity"]


def run_nb(path, capture=()):
    """Execute the code cells of a notebook in one namespace. capture = [(substring, [var, ...])]: copy those
    variables right after the first cell whose source contains the substring (later cells may overwrite them)."""
    ns, snap = {"__name__": "__main__"}, {}
    for i, c in enumerate(json.load(open(path))["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        src = "\n".join(l for l in src.split("\n") if not l.strip().startswith(("%", "!")))
        # the within-type permutation loops over set(gt); string-set order changes between Python runs and shifts the
        # third decimal of those p-values, so the loop order is fixed here (sorted) to make the build repeatable
        src = src.replace("set(gt)", "sorted(set(gt))")
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, f"{path}[cell {i}]", "exec"), ns)
        for sub, names in capture:
            if sub in src:
                for n in names:
                    snap[n] = ns[n].copy() if hasattr(ns[n], "copy") else ns[n]
    return ns, snap


def save(name, df):
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    df.columns = [" ".join(map(str, c)).strip() if isinstance(c, tuple) else str(c) for c in df.columns]
    for c in df.columns:                      # mixed text/number columns (formatted table cells) are stored as text
        if df[c].dtype == object and any(not isinstance(v, str) and v is not None and not pd.isna(v) for v in df[c]):
            df[c] = df[c].astype(str)
    df.to_parquet(os.path.join(OUT, name + ".parquet"), index=False)
    print(f"  {name:<22}{df.shape}")


# ------------------------------------------------------------------ Test 1
print("Test 1")
n1, _ = run_nb("test1_results.ipynb")
meta = n1["meta"]
pairs = n1["pairs"]
pcols = ["engine", "prompt", "jac_ret", "jac_cit", "rbo_ret", "rbo_cit", "jac5_ret", "jac5_cit", "rbo5_ret", "rbo5_cit"]
save("t1_pairs", pairs[[c for c in pcols if c in pairs.columns]])
ps = pairs.groupby(["engine", "prompt"])[[c for c in pcols if c.startswith(("jac", "rbo"))]].mean().reset_index().merge(meta, on="prompt")
save("t1_prompt_stats", ps)
cp = n1["cp"].copy()
oc = n1["o"][n1["o"].source_type == "citation"].groupby("prompt").run.nunique().reindex(meta.prompt).fillna(0).astype(int).rename("openai_runs_with_citation")
save("t1_prompts", cp.merge(oc, left_on="prompt", right_index=True, how="left"))
save("t1_list_sizes", n1["L"])
save("t1_claude_runs", n1["cm"][["prompt", "run", "search_invoked", "category", "intent"]])
save("t1_openai_nocite", n1["no_cit_runs"])
save("t1_pool_size", n1["pc"])
save("t1_summary", n1["tab"].reset_index())
save("t1_equal_size", n1["eq"].reset_index())
sens = n1["sens"].copy()
sens.columns = [f"{a}_p{b}" for a, b in sens.columns]
save("t1_rbo_sensitivity", sens.reset_index())
save("t1_glance", n1["glance"].reset_index())

# ------------------------------------------------------------------ Test 2
print("Test 2")
n2, _ = run_nb("test2_results.ipynb")
TASKS = ["long", "short"]
rows = []
for t in TASKS:
    r = n2["runs"][t]
    ok = r.parse_ok.astype(str).str.lower() == "true"
    c = n2["comps"][t]
    per = r.groupby(["engine", "composition_id"]).size()
    base = [x for x in c if x["variant_type"] == "base"]
    loo = [x for x in c if x["variant_type"] != "base"]
    rows.append(dict(task=t, items=len({d for x in c for d in x["doc_ids"]}), base=len(base), base_size=len(base[0]["doc_ids"]), loo=len(loo),
                     loo_size=len(loo[0]["doc_ids"]), compositions=len(c), runs_per=int(per.min()), planned=len(c) * 20 * 3, rankings_in_file=len(r), valid=int(ok.sum())))
save("t2_design", pd.DataFrame(rows))
save("t2_pairdesc", pd.DataFrame({t: n2["table4"](t) for t in TASKS}).reset_index().rename(columns={"index": "quantity"}))
rank1 = pd.concat({t: n2["rank1_tier"](t) for t in TASKS}, names=["task"]).reset_index()
save("t2_rank1_tier", rank1)
save("t2_position", n2["out"].reset_index())
iia = []
for t in TASKS:
    s = n2["saved"][t].reset_index().assign(task=t)
    iia.append(s)
iia = pd.concat(iia)
lp = n2["lrt_perm"].assign(task=lambda d: d.task.str.replace("20", ""))[["task", "engine", "p_LRT_permutation"]]
lb = n2["lrt_boot"].assign(task=lambda d: d.task.str.replace("20", ""))[["task", "engine", "p_LRT_bootstrap"]]
iia = iia.assign(task=iia.task.str.replace("20", "")).merge(lp, on=["task", "engine"], how="left").merge(lb, on=["task", "engine"], how="left")
save("t2_iia", iia)
save("t2_power", n2["pw"])
w = pd.concat([pd.read_csv("test2_pl_worths.csv").assign(task="long"), pd.read_csv("test2_pl_worths_short.csv").assign(task="short")])
save("t2_worths_by_tier", w[w.variant_type == "base"].groupby(["task", "engine", "doc_tier"]).pl_worth.mean().reset_index())
save("t2_transitivity", n2["t7"])
# pooled pairwise win rates (non-tie answers), by task and engine
mats = []
for t in TASKS:
    nt = n2["nontie"](t)
    for e in ENG:
        g = nt[nt.engine == e]
        for (i, j), h in g.groupby(["i", "j"]):
            k, n = int(h.i_wins.sum()), len(h)
            mats.append(dict(task=t, engine=e, item_i=i if t == "short" else "page " + i[:6], item_j=j if t == "short" else "page " + j[:6], i_wins=k, n=n, share_i=k / n))
save("t2_pair_wins", pd.DataFrame(mats))
# cycles in Perplexity's short-description answers
nt = n2["nontie"]("short")
g = nt[nt.engine == "perplexity"]
win = n2["pooled_win"](g)
share = g.groupby(["i", "j"]).i_wins.agg(["mean", "size"])
items = sorted({x for p in win for x in p})
cyc = []
for a, b, c in itertools.combinations(items, 3):
    for x, y, z in itertools.permutations((a, b, c)):
        if (x, y) in win and (y, z) in win and (z, x) in win and (x, y, z) == min((x, y, z), (y, z, x), (z, x, y)):
            pb = lambda u, v: share.loc[(u, v), "mean"] if (u, v) in share.index else 1 - share.loc[(v, u), "mean"]
            cyc.append(dict(a=x, b=y, c=z, a_beats_b=pb(x, y), b_beats_c=pb(y, z), c_beats_a=pb(z, x)))
save("t2_cycles", pd.DataFrame(cyc))
# first-ranked item by display slot is in t2_position; item-level mean rank per engine for the short task
sr = n2["runs"]["short"]
sr = sr[sr.parse_ok.astype(str).str.lower() == "true"]
base_ids = [c["composition_id"] for c in n2["comps"]["short"] if c["variant_type"] == "base"]
rk = []
for r in sr[sr.composition_id.isin(base_ids)].itertuples(index=False):
    for k in range(1, int(r.n_docs) + 1):
        rk.append((r.engine, r.base_composition, getattr(r, f"rank_{k}_doc_id"), k))
rk = pd.DataFrame(rk, columns=["engine", "base", "product", "rank"])
save("t2_short_ranks", rk.groupby(["engine", "base", "product"]).agg(mean_rank=("rank", "mean"), n=("rank", "size")).reset_index())

# ------------------------------------------------------------------ Test 3
print("Test 3")
n3, snap = run_nb("test3_results.ipynb", capture=[("Rebuild the Test 2 long-page rankings", ["t2", "ptype"]),
                                                  ("Answers directly (within listicles)", ["rows", "d_type", "p_type"])])
u = n3["u"].copy()
save("t3_pages", u[["doc_id", "page_type", "answers_directly", "tier", "n_words", "has_stat", "perplexity", "rank_score_mean"]].assign(
    doc_id=lambda d: "page " + d.doc_id.str[:6]))
lab = n3["labels"]
save("t3_pool", lab.groupby(["page_type", "tier"]).size().rename("pages").reset_index())
# Table 11
import statsmodels.formula.api as smf

t2, ptype = snap["t2"], snap["ptype"]
rk = []
for r in t2.itertuples(index=False):
    n_ = int(r.n_docs)
    for k in range(1, n_ + 1):
        rk.append((r.composition_id, getattr(r, f"rank_{k}_doc_id"), (n_ - k) / (n_ - 1)))
rk = pd.DataFrame(rk, columns=["comp", "doc_id", "score"])
rk["listicle"] = (rk.doc_id.map(ptype) == "listicle").astype(int)
fe = smf.ols("score ~ listicle + C(comp)", rk).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(rk.doc_id)[0]})
ci = fe.conf_int().loc["listicle"]
s_, adj = u.score.values, n3["adj_r2"]
F = u[["has_stat", "n_words", "perplexity"]].astype(float)
feat = [dict(feature="Page type (listicle minus vendor)", estimate=f"{snap['d_type']:+.2f}", test="Permutation", p=f"{snap['p_type']:.4f}")]
feat.append(dict(feature="Page type, adjusted for queue composition", estimate=f"{fe.params['listicle']:+.2f} (95% CI {ci[0]:.2f} to {ci[1]:.2f})", test="Composition fixed effects, page-clustered interval", p=""))
for f_, a_, p_ in snap["rows"]:
    feat.append(dict(feature=f_, estimate=a_.replace("none", "None"), test="Permutation (within listicles)" if "within listicles" in f_ else ("Spearman rank correlation" if f_.startswith("Perplexity") else "Permutation within page type"), p=p_))
feat.append(dict(feature="All features together", estimate=f"Adjusted R² = {adj(np.column_stack([u.listicle, u.ans, F['has_stat'], F['n_words'], F['perplexity']]), s_):.2f}"
                 f" (page type alone {adj(u.listicle.values, s_):.2f})", test="Regression", p=""))
save("t3_features", pd.DataFrame(feat))
# Table 12 (pairwise edits), 13 (six-page rankings), per-page effects
prim, sec = n3["prim"].assign(scope="all engines"), n3["sec"]
save("t3_edit_effects", pd.concat([prim.rename(columns={"level": "engine"}).assign(engine="all engines")[["engine", "edit", "n_pages", "effect_pts", "ci_lo", "ci_hi", "p_signflip", "p_holm"]],
                                   sec.rename(columns={"level": "engine"})[["engine", "edit", "n_pages", "effect_pts", "ci_lo", "ci_hi", "p_signflip"]]]))
save("t3_title_split", n3["R"])
P = n3["P"].copy()
P["page"] = "page " + P.page_id.str[:6]
save("t3_page_variant", P[["engine", "group", "page", "variant", "p"]])
save("t3_rank_effects", n3["t11"])
pe = n3["pe"].copy()
pe["page"] = "page " + pe.page_id.str[:6]
save("t3_rank_page", pe[["page", "group", "diff"]])
D = n3["D"]
save("t3_pair_ties", D.assign(tie=D.preferred.eq("TIE")).groupby(["engine", "variant"]).tie.mean().rename("tie_rate").reset_index())
save("t3_checks_gap", n3["W"])

meta_out = dict(built=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), note="Aggregated results only; built by shiny_app/build_app_data.py")
json.dump(meta_out, open(os.path.join(OUT, "build_info.json"), "w"), indent=1)
print("done ->", OUT)

"""Build the notebooks that the Quarto report embeds.

The analysis notebooks in the repository root are the single source of truth. This script copies them to
quarto/_nb/, adds a few cells that turn their results into report tables (labelled tbl-*) and labels the
cells that already draw report figures (fig-*). The original notebooks are never modified.
Run from anywhere:  python quarto/build_report_notebooks.py
"""
import json, os, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "_nb")
os.makedirs(OUT, exist_ok=True)

CHDIR = ("import os\n"
         "while not os.path.exists('prompts.py'):   # run from the repository root, wherever Quarto starts the kernel\n"
         "    os.chdir('..')\n")

CAPTIONS = json.load(open(os.path.join(HERE, "captions.json"))) if os.path.exists(os.path.join(HERE, "captions.json")) else {}

def hdr(label, cap):
    cap = CAPTIONS.get(label, cap)   # the final report text (captions.json) wins over the defaults below
    return f'#| label: {label}\n#| {"fig" if label.startswith("fig") else "tbl"}-cap: {json.dumps(cap, ensure_ascii=False)}\n#| echo: false\n'

MD = "from IPython.display import Markdown\n"

# ----------------------------------------------------------------------------------------- Test 1
T1_DESC = hdr("tbl-test1-desc", "Descriptive statistics of the Test 1 data. Counts are computed from the extraction file; retrieval URLs are not filtered.") + MD + '''
_runs = df.groupby("engine").apply(lambda g: g.groupby(["prompt", "run"]).ngroups)
_ret = L[L.source_type == "retrieval"]
_pct = lambda v: f"{v:.1%}".replace(".0%", "%")
rows_ = []
for e in ["perplexity", "claude", "openai"]:
    n = int(_runs[e]); r = _ret[_ret.engine == e]
    if len(r) == 0:
        rows_.append([e.capitalize() if e != "openai" else "OpenAI", df[df.engine == e].prompt.nunique(), n, "n/a (no retrieval signal)", "n/a", "n/a"])
    else:
        rows_.append([e.capitalize(), df[df.engine == e].prompt.nunique(), n, f"{len(r)} ({_pct(len(r) / n)})", f"{r.n_pages.sum() / n:.1f}", f"{r.n_pages.mean():.1f}"])
Markdown(pd.DataFrame(rows_, columns=["Engine", "Prompts", "Runs", "Runs with ≥1 retrieval URL", "Mean retrieval URLs per run (all runs)", "Mean retrieval URLs per run (runs with retrieval)"]).to_markdown(index=False))
'''
T1_STAB = hdr("tbl-stab", "Cross-run stability (mean over run-pairs; prompt-level Jaccard means in parentheses).") + MD + '''
_pl = pp.groupby("engine")[["jac_ret", "jac_cit"]].mean()
def _f(e, m, pl=None):
    v = tab.loc[e, m]
    if pd.isna(v): return "n/a"
    return f"{v:.3f}" + (f" ({_pl.loc[e, pl]:.3f})" if pl else "")
_names = {"perplexity": "Perplexity", "claude": "Claude", "openai": "OpenAI"}
rows_ = [[_names[e], _f(e, "jac_ret", "jac_ret"), _f(e, "rbo_ret"), _f(e, "jac_cit", "jac_cit"), _f(e, "rbo_cit")] for e in ENGINES]
Markdown(pd.DataFrame(rows_, columns=["Engine", "Retrieval Jaccard", "Retrieval RBO", "Citation Jaccard", "Citation RBO"]).to_markdown(index=False))
'''
T1_FIG = hdr("fig-stab", "Mean cross-run similarity by engine and signal. OpenAI exposes no retrieval signal.") + '''
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4)); x = np.arange(3); w = .38
for a_, (rc, cc, ttl) in zip(ax, [("jac_ret", "jac_cit", "Jaccard"), ("rbo_ret", "rbo_cit", "RBO (p = 0.9)")]):
    a_.bar(x - w / 2, [tab.loc[e, rc] for e in ENGINES], w, color="#2a9d8f", label="retrieval")
    a_.bar(x + w / 2, [tab.loc[e, cc] for e in ENGINES], w, color="#e9a23b", label="citation")
    a_.set_xticks(x); a_.set_xticklabels(["Perplexity", "Claude", "OpenAI"]); a_.set_ylim(0, 1); a_.set_title(ttl); a_.set_ylabel("mean similarity")
ax[0].legend(frameon=False, loc="upper right"); plt.tight_layout(); plt.show()
'''

# ----------------------------------------------------------------------------------------- Test 2
T2_RANKDESC = hdr("tbl-rankdesc", "Descriptive statistics of the Test 2 ranking data (after the extension).") + MD + '''
def _desc(t):
    r = runs[t]; c = comps[t]; ok = r.parse_ok.astype(str).str.lower() == "true"
    per = r.groupby(["engine", "composition_id"]).size()
    base = [x for x in c if x["variant_type"] == "base"]; loo = [x for x in c if x["variant_type"] != "base"]
    items = len({d for x in c for d in x["doc_ids"]})
    return {"Distinct items used": items,
            "Base compositions (items each)": f"{len(base)} ({len(base[0]['doc_ids'])})",
            "Leave-one-out variants (items each)": f"{len(loo)} ({len(loo[0]['doc_ids'])})",
            "Compositions": len(c),
            "Runs per composition and engine (range)": f"{per.min()}-{per.max()}",
            "Rankings (3 engines)": f"{len(c) * 20 * 3:,} planned ({int(ok.sum()):,} valid)",
            "Distinct display-order seeds": f"{r.doc_order_seed.nunique():,}"}
_d = pd.DataFrame({"Long task": _desc("long"), "Short task": _desc("short")}).reset_index().rename(columns={"index": "Quantity"})
Markdown(_d.to_markdown(index=False))
'''
T2_PAIRDESC = hdr("tbl-pairdesc", "Descriptive statistics of the pairwise data. Share choosing the first-shown item (slot A) among non-tie answers, with the exact binomial p-value against 50%.") + MD + '''
_p = pd.DataFrame({t: table4(t) for t in TASKS}).reset_index().rename(columns={"index": "Quantity", "long": "Long task", "short": "Short task"})
Markdown(_p.to_markdown(index=False))
'''
T2_IIA = hdr("tbl-iia", "IIA after the extension. Effect: noise-corrected mean shift in the probability that one remaining item is ranked above another when one other item is removed, in percentage points, with its one-sided 95% upper bound in parentheses; p: model-free permutation p-value (2,000 permutations, uncorrected). Last two columns: Plackett-Luce likelihood-ratio tests with a display-slot effect (permutation and parametric-bootstrap nulls). * passes the Bonferroni threshold for six cells (0.008).") + MD + '''
_n = {("perm", "long"): 100, ("perm", "short"): 150, ("boot", "long"): 100, ("boot", "short"): 200}   # permutations / simulations used
def _dag(p, kind, t): return f"{p + 1e-9:.3f}" + ("†" if abs(p - 1 / (_n[(kind, t)] + 1)) < 5e-5 else "")
_rows = []
for t in TASKS:
    for e in ENG:
        s_ = saved[t].loc[e]; tk = FILES[t]["task"]
        lp = lrt_perm[(lrt_perm.task == tk) & (lrt_perm.engine == e)].p_LRT_permutation.iloc[0]
        lb = lrt_boot[(lrt_boot.task == tk) & (lrt_boot.engine == e)].p_LRT_bootstrap.iloc[0]
        _rows.append([t.capitalize(), {"claude": "Claude", "openai": "OpenAI", "perplexity": "Perplexity"}[e], f"{s_.E_corr * 100:.1f} ({s_.upper95 * 100:.1f})",
                      "<0.001" if s_.perm_p < 0.001 else f"{s_.perm_p + 1e-9:.3f}", _dag(lp, "perm", t), _dag(lb, "boot", t)])
Markdown(pd.DataFrame(_rows, columns=["Task", "Engine", "Effect (95% upper bound)", "p", "LRT, permutation p", "LRT, bootstrap p"]).to_markdown(index=False))
'''
T2_TRANS = hdr("tbl-trans", "Transitivity, pooled by pair. Non-tie answers per pair: mean number of answers that remain after ties are dropped. Cyclic triples: observed count, with the mean under the transitive model with position bias in parentheses, and the p-value of the cycle count. Violation: noise-corrected mean violation of moderate stochastic transitivity in percentage points, with its one-sided 95% upper bound in parentheses. LRT p: transitive Bradley-Terry model with a position effect against a saturated model.") + MD + '''
_x = t7.copy()
_x["Cyclic triples (null mean)"] = [f"{a} ({b:.2f})" for a, b in zip(_x["Cyclic triples (saved)"], _x["Null mean"])]
_x["Violation (95% upper bound)"] = [f"{a:.1f} ({b:.1f})" for a, b in zip(_x["Violation, pts"], _x["95% upper bound, pts"])]
_x["p"] = [f"{v:.3f}" if v < 1 else "1.00" for v in _x["p cycles"]]
_x["LRT p"] = [f"{v:.3f}" for v in _x["LRT p"]]
_x["Engine"] = _x["Engine"].replace({"Openai": "OpenAI"})
Markdown(_x[["Task", "Engine", "Non-tie answers per pair", "Cyclic triples (null mean)", "p", "Violation (95% upper bound)", "LRT p"]].to_markdown(index=False))
'''
T2_SUMMARY = hdr("tbl-summary", "Summary of axiom screens after the extension. IIA: noise-corrected shift in percentage points (permutation p-value, uncorrected; Bonferroni threshold for six cells 0.008). Transitivity: cyclic triples and noise-corrected violation of moderate transitivity.") + MD + '''
Markdown(pd.DataFrame(rows).replace({"Openai": "OpenAI"}).replace({"p = <0.001": "p < 0.001"}, regex=True).to_markdown(index=False))
'''

# ----------------------------------------------------------------------------------------- Test 3
T3_CAPTURE_A = "feat_rows = list(rows); d_type_, p_type_ = d_type, p_type   # keep the feature table: `rows` is reused further down\n"
T3_CAPTURE_B = """r2_type = adj_r2(u.listicle.values, s)
r2_type_ans = adj_r2(np.column_stack([u.listicle, u.ans]), s)
r2_all = adj_r2(np.column_stack([u.listicle, u.ans, F['has_stat'], F['n_words'], F['perplexity']]), s)
"""
T3_FEAT = hdr("tbl-features", "Page features and the Test 2 rank score (26 pages). Page type: difference in mean rank score, listicle minus vendor page. Other rows: association after accounting for page type.") + MD + '''
import statsmodels.formula.api as smf
_rk = []   # one row per page per ranking, with the composition (base or leave-one-out) it came from
for r in t2.itertuples(index=False):
    n_ = int(r.n_docs)
    for k in range(1, n_ + 1): _rk.append((r.composition_id, getattr(r, f"rank_{k}_doc_id"), (n_ - k) / (n_ - 1)))
_rk = pd.DataFrame(_rk, columns=["comp", "doc_id", "score"]); _rk["listicle"] = (_rk.doc_id.map(ptype) == "listicle").astype(int)
_fe = smf.ols("score ~ listicle + C(comp)", _rk).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(_rk.doc_id)[0]})
_ci = _fe.conf_int().loc["listicle"]
_r = [("Page type (listicle − vendor)", f"{d_type_:+.2f}", "Permutation, p " + ("< 0.001" if p_type_ < 0.001 else f"= {p_type_:.3f}")),
      ("Page type, adjusted for queue composition", f"{_fe.params['listicle']:+.2f} (95% CI {_ci[0]:.2f} to {_ci[1]:.2f})", "Composition fixed effects, page-clustered interval")]
for f_, a_, p_ in feat_rows:
    _r.append((f_.split(" (")[0] if f_.startswith(("Contains", "Word")) else f_, a_.replace("none", "None"), (f"Rank correlation, p = {p_}" if f_.startswith("Perplexity") else f"Permutation within page type, p = {p_}" if "within page type" in f_ else f"Permutation within listicles, p = {p_}")))
_r.append(("All features together", f"Adjusted R² = {r2_all:.2f} (page type alone {r2_type:.2f}; type + answers directly {r2_type_ans:.2f})", "Regression"))
Markdown(pd.DataFrame(_r, columns=["Feature", "Association with rank score", "Test"]).to_markdown(index=False))
'''
T3_EDITS = hdr("tbl-edits", "Controlled edits in pairs, effect against the length-matched placebo (percentage points of preference; 12 pages, pooled over engines). Holm p-values are for the three planned edits and, for the title split, over two comparisons. The three columns on the right give each engine's own effect; they are descriptive, because the engines see the same pages.") + MD + '''
_lab = {"title": "Title with the question's words and ranking framing", "rec": "Recommendation block", "stat": "Added statistic (invented)"}
_split = pd.concat(rows)
_s = lambda v: f"{v:+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0")
_out = []
for k in ["title", "rec", "stat"]:
    r = prim[prim.edit == k].iloc[0]
    _out.append([_lab[k], _s(r.effect_pts), f"{r.ci_lo:.1f} to {r.ci_hi:.1f}", f"{r.p_holm:.3f}"] + [_s(sec[(sec.level == e) & (sec.edit == k)].effect_pts.iloc[0]) for e in ENG])
for c, l in [("query words only", "Title: the question's words only"), ("framing only", "Title: ranking-style framing only")]:
    r = prim_t[prim_t.contrast == c].iloc[0]
    _out.append([l, _s(r.effect_pts), f"{r.ci_lo:.1f} to {r.ci_hi:.1f}", ""] + [_s(_split[(_split.level == e) & (_split.contrast == c)].effect_pts.iloc[0]) for e in ENG])
Markdown(pd.DataFrame(_out, columns=["Edit", "All engines", "95% CI", "Holm p", "Claude", "OpenAI", "Perplexity"]).to_markdown(index=False))
'''
T3_RANK = hdr("tbl-rank", "Six-page rankings: change in the target page's rank score from the title edit (12 pages; 1 place = 0.2). Sign-flip p = 0.0005 for the primary comparison.") + MD + '''
_n = {"Query title - placebo title (primary, all engines)": "Query title − placebo title (primary, all engines)", "claude": "Claude", "openai": "OpenAI", "perplexity": "Perplexity",
      "Query title - original": "Query title − original", "Placebo title - original": "Placebo title − original"}
_t = t11.copy(); _t["Comparison"] = [_n[c.strip()] for c in _t["Comparison"]]
_t["95% CI"] = [f"{a:.3f} to {b:.3f}" for a, b in zip(_t.ci_lo, _t.ci_hi)]
_t["Effect (rank score)"] = [f"{v:+.3f}" for v in _t["Effect (score)"]]
_t["Places"] = [f"{v:+.2f}" if i == 0 else f"{v:+.1f}" for i, v in enumerate(_t["Places"])]
Markdown(_t[["Comparison", "Effect (rank score)", "95% CI", "Places"]].to_markdown(index=False))
'''

SPEC = {
  "test1_results": dict(chdir=2, after={4: [T1_DESC], 24: [T1_STAB, T1_FIG]}, label={}),
  "test2_results": dict(chdir=2, after={7: [T2_RANKDESC], 10: [T2_PAIRDESC], 25: [T2_IIA], 33: [T2_TRANS], 39: [T2_SUMMARY]},
                        label={26: hdr("fig-iia", "Noise-corrected shift in the probability that one remaining item is ranked above another when one other item is removed (dot), with the one-sided 95% upper bound (whisker). The dashed line is the 10-point margin used for equivalence."),
                               35: hdr("fig-trans", "Noise-corrected violation of moderate stochastic transitivity (dot) with its one-sided 95% upper bound (whisker). The dashed line is the 10-point margin.")}),
  "test3_results": dict(chdir=2, after={10: [T3_CAPTURE_A], 11: [T3_CAPTURE_B], 14: [T3_FEAT], 34: [T3_EDITS], 39: [T3_RANK]},
                        label={43: hdr("fig-edits", "Effects of the Test 3 edits with 95% page-bootstrap intervals (12 pages). Left: pairwise judgments, difference from the matched placebo in percentage points of preference. Right: six-page rankings, places gained by the target page. Shaded bands mark the margins treated as no practical effect (10 points; half a place).")}),
}

def code_cell(src, minor):
    c = {"cell_type": "code", "metadata": {}, "source": src.splitlines(True), "outputs": [], "execution_count": None}
    if minor >= 5: c["id"] = uuid.uuid4().hex[:8]
    return c

# Anchors are found by a text signature, not a cell number, so a notebook with a cell more or fewer still builds correctly.
SIG = {
  "test1_results": {2: "import json, itertools, warnings", 4: "How long are the lists?", 24: "Reproduce Table 5"},
  "test2_results": {2: "import json, itertools, warnings", 7: "r = runs[t]; ok =", 10: "def table4(t):", 25: "Report Table 6", 26: "Report Figure 3",
                    33: "t7 = pd.DataFrame", 35: "Report Figure 4", 39: 'r = {"Engine": e.capitalize()}'},
  "test3_results": {2: "import", 10: "Other features: do they go with the score", 11: "Without controlling for page type", 14: "Rebuild the Test 2 long-page rankings",
                    34: "Ee = table(PT[PT.engine == e])", 39: "SIGNS = np.array", 43: "fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))"},
}

def resolve(nb, name, idx):
    """Index of the cell holding signature SIG[name][idx]; falls back to idx (with a warning) if the text is not found."""
    sig = SIG[name].get(idx)
    if sig is None: return idx
    hits = [j for j, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and sig in "".join(c["source"])]
    if not hits:
        print(f"  WARNING {name}: cell with '{sig}' not found; using position {idx}")
        return idx
    best = min(hits, key=lambda j: abs(j - idx))  # if the text appears more than once, take the one nearest the expected position
    if best != idx: print(f"  note {name}: '{sig[:30]}' is cell {best} here (expected {idx})")
    return best

for name, spec in SPEC.items():
    nb = json.load(open(os.path.join(ROOT, name + ".ipynb")))
    minor = nb.get("nbformat_minor", 0); cells = []
    chdir = resolve(nb, name, spec["chdir"])
    after = {resolve(nb, name, k): v for k, v in spec["after"].items()}
    label = {resolve(nb, name, k): v for k, v in spec["label"].items()}
    for i, c in enumerate(nb["cells"]):
        c = json.loads(json.dumps(c))
        if c["cell_type"] == "code":
            c["outputs"] = []; c["execution_count"] = None
            # fixed loop order: iterating a set of strings changes between Python runs and moves the 3rd decimal of the within-type p-values
            c["source"] = "".join(c["source"]).replace("set(gt)", "sorted(set(gt))").splitlines(True)
        if i == chdir: c["source"] = (CHDIR + "".join(c["source"])).splitlines(True)
        if i in label: c["source"] = (label[i] + "".join(c["source"])).splitlines(True)
        cells.append(c)
        for s_ in after.get(i, []): cells.append(code_cell(s_, minor))
    nb["cells"] = cells
    json.dump(nb, open(os.path.join(OUT, name.replace("_results", "") + ".ipynb"), "w"), indent=1)
    print("wrote", name)

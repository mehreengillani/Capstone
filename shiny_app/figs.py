"""Figure builders (plotly) for the Shiny app. Every function reads the aggregated tables in data/."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from utils import CITE, ENG_COLOR, ENG_LABEL, ENGINES, GOLD, GRID, INK, INK2, NAVY, RETR, empty_fig, load, style

METRIC = {"jac": "Jaccard", "rbo": "RBO (p = 0.9)", "top5": "Top-5 overlap (Jaccard)"}
TASK_LABEL = {"long": "Long pages", "short": "Short descriptions"}
SEQ = [[0, "#eef3fb"], [0.5, "#7fa6dd"], [1, "#14305f"]]


# =========================================================================== Test 1
def t1_bars(metric="jac"):
    s = load("t1_summary").set_index("engine")
    eq = load("t1_equal_size").set_index("engine")
    if metric == "top5":
        ret = [eq.loc[e, "finding: top-5 overlap"] for e in ENGINES]
        cit = [eq.loc[e, "citing: top-5 overlap"] for e in ENGINES]
    else:
        ret = [s.loc[e, f"{metric}_ret"] for e in ENGINES]
        cit = [s.loc[e, f"{metric}_cit"] for e in ENGINES]
    x = [ENG_LABEL[e] for e in ENGINES]
    fig = go.Figure()
    fig.add_bar(x=x, y=ret, name="Retrieval (pages found)", marker_color=RETR, text=[("n/a" if pd.isna(v) else f"{v:.2f}") for v in ret], textposition="outside",
                hovertemplate="%{x}<br>retrieval %{y:.3f}<extra></extra>")
    fig.add_bar(x=x, y=cit, name="Citation (pages cited)", marker_color=CITE, text=[f"{v:.2f}" for v in cit], textposition="outside",
                hovertemplate="%{x}<br>citation %{y:.3f}<extra></extra>")
    if metric == "top5":
        rnd = [eq.loc[e, "random 5 from found pages"] for e in ENGINES]
        fig.add_scatter(x=x, y=rnd, mode="markers", name="Chance: 5 random found pages", marker=dict(symbol="line-ew", size=26, line=dict(width=3, color="#c2410c")),
                        hovertemplate="%{x}<br>chance baseline %{y:.3f}<extra></extra>")
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.08], title=f"{METRIC[metric]}: mean similarity between two runs"))
    return style(fig, 380)


def t1_dist(signal="cit", metric="jac"):
    p = load("t1_pairs")
    col = f"{metric}_{signal}"
    fig = go.Figure()
    for e in ENGINES:
        v = p.loc[p.engine == e, col].dropna()
        if signal == "ret" and e == "openai":
            continue
        fig.add_trace(go.Violin(y=v, name=ENG_LABEL[e], line_color=ENG_COLOR[e], fillcolor=ENG_COLOR[e], opacity=0.55, box_visible=True, meanline_visible=True,
                                points=False, spanmode="hard", hoverinfo="y+name"))
    fig.update_layout(yaxis=dict(range=[-0.02, 1.02], title=f"{METRIC[metric]} for each pair of runs"), violingap=0.25, violinmode="overlay")
    return style(fig, 380, legend=False)


def t1_topic(metric="jac", signal="cit"):
    d = load("t1_prompt_stats")
    col = f"{metric}_{signal}"
    pv = d.pivot_table(index="category", columns="engine", values=col, aggfunc="mean")
    cnt = d.pivot_table(index="category", columns="engine", values="prompt", aggfunc="count")
    cols = [e for e in ENGINES if e in pv.columns and pv[e].notna().any()]
    pv = pv[cols].loc[pv[cols].mean(axis=1).sort_values().index]
    cnt = cnt.loc[pv.index, cols]
    text = [[("" if pd.isna(v) else f"{v:.2f}") for v in row] for row in pv.values]
    hover = [[f"{ENG_LABEL[c]} · {i}<br>mean {METRIC[metric]} {pv.loc[i, c]:.3f}<br>{int(cnt.loc[i, c])} prompts" if not pd.isna(pv.loc[i, c]) else "" for c in cols] for i in pv.index]
    fig = go.Figure(go.Heatmap(z=pv.values, x=[ENG_LABEL[c] for c in cols], y=list(pv.index), colorscale=SEQ, zmin=0, zmax=1, text=text, texttemplate="%{text}",
                               hovertext=hover, hoverinfo="text", colorbar=dict(title=METRIC[metric].split(" ")[0], thickness=10), xgap=3, ygap=3))
    fig.update_layout(yaxis=dict(autorange="reversed", showgrid=False), xaxis=dict(side="top"))
    return style(fig, 430, legend=False, margin=dict(l=170, r=20, t=40, b=20))


def t1_scatter(metric="jac"):
    d = load("t1_prompt_stats")
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#c9d1de", dash="dot"), hoverinfo="skip", showlegend=False)
    for e in ["perplexity", "claude"]:
        s = d[d.engine == e].dropna(subset=[f"{metric}_ret", f"{metric}_cit"])
        fig.add_scatter(x=s[f"{metric}_ret"], y=s[f"{metric}_cit"], mode="markers", name=ENG_LABEL[e], marker=dict(color=ENG_COLOR[e], size=8, opacity=0.65, line=dict(color="white", width=1)),
                        customdata=np.stack([s.prompt, s.category], axis=1), hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>retrieval %{x:.2f} · citation %{y:.2f}<extra></extra>")
    fig.update_layout(xaxis=dict(range=[-0.03, 1.03], title=f"Retrieval stability ({METRIC[metric].split(' ')[0]})"), yaxis=dict(range=[-0.03, 1.03], title="Citation stability"))
    fig.add_annotation(x=0.18, y=0.92, text="above the line: citing steadier", showarrow=False, font=dict(size=11, color=INK2))
    fig.add_annotation(x=0.82, y=0.05, text="below the line: finding steadier", showarrow=False, font=dict(size=11, color=INK2))
    return style(fig, 420)


def t1_claude_search():
    r = load("t1_claude_runs")
    g = r.groupby("intent").search_invoked.mean().reindex(["commercial", "informational"])
    tot = r.search_invoked.mean()
    x = ["All questions", "Commercial", "Informational"]
    y = [tot, g["commercial"], g["informational"]]
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=[NAVY, ENG_COLOR["claude"], ENG_COLOR["claude"]], text=[f"{v:.0%}" for v in y], textposition="outside",
                           hovertemplate="%{x}: Claude searched in %{y:.1%} of runs<extra></extra>"))
    fig.update_layout(yaxis=dict(range=[0, 1.05], tickformat=".0%", title="Share of runs where Claude used web search"))
    return style(fig, 330, legend=False)


def t1_policy():
    p = load("t1_prompts")
    c = p.groupby(["intent", "policy"]).size().unstack(fill_value=0).reindex(columns=["never", "mixed", "always"], fill_value=0)
    shades = {"never": "#c9d1de", "mixed": "#f6b68f", "always": ENG_COLOR["claude"]}
    fig = go.Figure()
    for k in c.columns:
        fig.add_bar(x=[i.capitalize() for i in c.index], y=c[k], name={"never": "Never searched (0 of 5 runs)", "mixed": "Sometimes (1 to 4 of 5)", "always": "Always (5 of 5)"}[k], marker_color=shades[k],
                    marker_line=dict(color="white", width=2), text=c[k], textposition="inside", hovertemplate="%{x}: %{y} questions<extra>" + k + "</extra>")
    fig.update_layout(barmode="stack", legend=dict(traceorder="normal"), yaxis=dict(title="Questions"))
    return style(fig, 330)


def t1_openai_gap():
    p = load("t1_prompts")
    n = p.groupby("intent").size() * 5
    k = load("t1_openai_nocite").groupby("intent").size().reindex(n.index).fillna(0)
    tot = k.sum() / n.sum()
    x = ["All questions", "Commercial", "Informational"]
    y = [tot, k["commercial"] / n["commercial"], k["informational"] / n["informational"]]
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=[NAVY, ENG_COLOR["openai"], ENG_COLOR["openai"]], text=[f"{v:.0%}" for v in y], textposition="outside",
                           hovertemplate="%{x}: no citation in %{y:.1%} of OpenAI runs<extra></extra>"))
    fig.update_layout(yaxis=dict(range=[0, max(y) * 1.25], tickformat=".0%", title="Share of OpenAI runs with no citation"))
    return style(fig, 330, legend=False)


def t1_pool():
    p = load("t1_pool_size").copy()
    p["ratio"] = p.n_urls / p["median"].replace(0, np.nan)
    fig = go.Figure(go.Histogram(x=p.ratio.dropna(), xbins=dict(start=0.5, end=3.3, size=0.1), marker_color=ENG_COLOR["perplexity"], opacity=0.85,
                                 hovertemplate="pool = %{x}× the question's median<br>%{y} runs<extra></extra>"))
    fig.add_vline(x=2, line_dash="dash", line_color="#c2410c", annotation_text="2× criterion", annotation_position="top right", annotation_font=dict(color="#c2410c", size=11))
    fig.update_layout(xaxis=dict(title="Perplexity pool size relative to the question's median pool"), yaxis=dict(type="log", title="Runs (log scale)", tickvals=[1, 10, 100, 1000], ticktext=["1", "10", "100", "1,000"]))
    return style(fig, 330, legend=False)


def t1_sens():
    s = load("t1_rbo_sensitivity").set_index("engine")
    ps = [0.5, 0.9, 0.98]
    fig = go.Figure()
    for e in ENGINES:
        for sig, dash, nm in (("retrieval", "solid", "retrieval"), ("citation", "dot", "citation")):
            ys = [s.loc[e, f"{sig}_p{p}"] for p in ps]
            if any(pd.isna(ys)):
                continue
            fig.add_scatter(x=ps, y=ys, mode="lines+markers", name=f"{ENG_LABEL[e]} {nm}", line=dict(color=ENG_COLOR[e], dash=dash, width=2.5), marker=dict(size=8),
                            hovertemplate=f"{ENG_LABEL[e]} {nm}<br>p = %{{x}}: RBO %{{y:.3f}}<extra></extra>")
    fig.update_layout(xaxis=dict(title="RBO top-weighting p (smaller = only the very top counts)", tickvals=ps), yaxis=dict(range=[0, 1.02], title="Mean RBO"))
    return style(fig, 340)


def t1_sizes():
    L = load("t1_list_sizes")
    fig = go.Figure()
    for sig, col, nm in (("retrieval", RETR, "Retrieval"), ("citation", CITE, "Citation")):
        s = L[L.source_type == sig]
        fig.add_trace(go.Box(x=[ENG_LABEL[e] for e in s.engine], y=s.n_pages, name=nm, marker_color=col, boxpoints=False))
    fig.update_layout(boxmode="group", yaxis=dict(title="Distinct pages per run", range=[0, 40]))
    return style(fig, 330)


# =========================================================================== Test 2
def t2_rank1(task="long"):
    r = load("t2_rank1_tier")
    r = r[r.task == task].set_index("engine").reindex(ENGINES)
    names = {"high": "High-tier pages", "low": "Low-tier pages", "never_cited": "Never-cited pages"}
    cols = {"high": "#14305f", "low": "#7fa6dd", "never_cited": "#d7e2f3"}
    fig = go.Figure()
    for k in ["high", "low", "never_cited"]:
        if k in r.columns and r[k].notna().any():
            fig.add_bar(x=[ENG_LABEL[e] for e in r.index], y=r[k], name=names[k], marker_color=cols[k], marker_line=dict(color="white", width=2),
                        text=[("" if pd.isna(v) else f"{v:.0%}") for v in r[k]], textposition="inside", hovertemplate="%{x}: #1 was " + names[k] + " in %{y:.1%} of rankings<extra></extra>")
    fig.update_layout(barmode="stack", legend=dict(traceorder="normal"), yaxis=dict(tickformat=".0%", title="Share of rankings whose #1 item is of each tier"))
    return style(fig, 330)


def t2_position(task="long"):
    p = load("t2_position")
    p = p[p.task == task].copy()
    p["lab"] = [f"{ENG_LABEL[e]}<br>({int(k)} items)" for e, k in zip(p.engine, p.K)]
    fig = go.Figure()
    fig.add_bar(x=p.lab, y=p.first_shown_is_ranked_1, name="Item shown first is ranked #1", marker_color=RETR, hovertemplate="%{x}<br>%{y:.1%}<extra>shown first</extra>")
    fig.add_bar(x=p.lab, y=p.last_shown_is_ranked_1, name="Item shown last is ranked #1", marker_color=CITE, hovertemplate="%{x}<br>%{y:.1%}<extra>shown last</extra>")
    fig.add_scatter(x=p.lab, y=p.chance, mode="markers", name="Chance (1 / items)", marker=dict(symbol="line-ew", size=30, line=dict(width=3, color="#c2410c")), hovertemplate="chance %{y:.1%}<extra></extra>")
    fig.update_layout(barmode="group", yaxis=dict(tickformat=".0%", title="Share of rankings"))
    return style(fig, 360)


def t2_iia(tasks=("long", "short")):
    d = load("t2_iia")
    d = d[d.task.isin(tasks)]
    fig = go.Figure()
    fig.add_vrect(x0=0, x1=10, fillcolor="#e8f3ee", opacity=0.55, line_width=0, layer="below")
    fig.add_vline(x=10, line_dash="dash", line_color="#c2410c", annotation_text="10-point margin", annotation_position="top", annotation_font=dict(size=11, color="#c2410c"))
    ylabs = []
    for t in tasks:
        for e in ENGINES:
            r = d[(d.task == t) & (d.engine == e)]
            if r.empty:
                continue
            r = r.iloc[0]
            lab = f"{ENG_LABEL[e]} · {TASK_LABEL[t].lower()}"
            ylabs.append(lab)
            fig.add_scatter(x=[r.E_corr * 100], y=[lab], mode="markers", marker=dict(color=ENG_COLOR[e], size=11, line=dict(color="white", width=1.5)),
                            error_x=dict(type="data", symmetric=False, array=[(r.upper95 - r.E_corr) * 100], arrayminus=[0], color=ENG_COLOR[e], thickness=2.5, width=7), showlegend=False,
                            hovertemplate=f"<b>{lab}</b><br>shift {r.E_corr * 100:.1f} points<br>one-sided 95% upper bound {r.upper95 * 100:.1f}<br>permutation p {r.perm_p:.4f}<extra></extra>")
    fig.update_layout(xaxis=dict(range=[-0.6, 12], title="Shift in pairwise order (percentage points)"), yaxis=dict(autorange="reversed", showgrid=True))
    return style(fig, 120 + 46 * len(ylabs), legend=False, margin=dict(l=210, r=20, t=26, b=56))


def t2_power():
    p = load("t2_power")
    fig = go.Figure()
    for i, (k, g) in enumerate(p.groupby("design")):
        fig.add_scatter(x=g.d, y=g.power, mode="lines+markers", name=str(k), line=dict(width=2.5), marker=dict(size=7), hovertemplate=f"{k}<br>true shift d = %{{x}}<br>power %{{y:.0%}}<extra></extra>")
    fig.add_hline(y=0.8, line_dash="dot", line_color="#c9d1de")
    fig.update_layout(xaxis=dict(title="True shift in log-worth (standard deviation d)"), yaxis=dict(tickformat=".0%", range=[0, 1.03], title="Chance the test detects it"),
                      legend=dict(orientation="v", yanchor="top", y=-0.28, xanchor="left", x=0))
    return style(fig, 430, margin=dict(l=56, r=18, t=18, b=150))


def t2_trans():
    t = load("t2_transitivity").copy()
    t["lab"] = [f"{e} · {a.lower()}" for e, a in zip(t.Engine.str.replace("Openai", "OpenAI"), t.Task)]
    fig = go.Figure()
    fig.add_vrect(x0=0, x1=10, fillcolor="#e8f3ee", opacity=0.55, line_width=0, layer="below")
    fig.add_vline(x=10, line_dash="dash", line_color="#c2410c", annotation_text="10-point margin", annotation_position="top", annotation_font=dict(size=11, color="#c2410c"))
    for _, r in t.iterrows():
        e = r.Engine.lower()
        fig.add_scatter(x=[r["Violation, pts"]], y=[r.lab], mode="markers", marker=dict(color=ENG_COLOR[e], size=11, line=dict(color="white", width=1.5)), showlegend=False,
                        error_x=dict(type="data", symmetric=False, array=[max(r["95% upper bound, pts"] - r["Violation, pts"], 0)], arrayminus=[0], color=ENG_COLOR[e], thickness=2.5, width=7),
                        hovertemplate=f"<b>{r.lab}</b><br>violation {r['Violation, pts']} points<br>upper bound {r['95% upper bound, pts']}<br>cyclic triples {r['Cyclic triples (recomputed)']}<extra></extra>")
    fig.update_layout(xaxis=dict(range=[-0.6, 12], title="Violation of transitivity (percentage points)"), yaxis=dict(autorange="reversed", showgrid=True))
    return style(fig, 120 + 46 * len(t), legend=False, margin=dict(l=190, r=20, t=26, b=56))


def t2_heat(task="short", engine="perplexity"):
    w = load("t2_pair_wins")
    w = w[(w.task == task) & (w.engine == engine)]
    if w.empty:
        return empty_fig("No pairwise data for this selection")
    items = sorted(set(w.item_i) | set(w.item_j))
    M = pd.DataFrame(np.nan, index=items, columns=items)
    for r in w.itertuples():
        M.loc[r.item_i, r.item_j] = r.share_i
        M.loc[r.item_j, r.item_i] = 1 - r.share_i
    order = M.mean(axis=1).sort_values(ascending=False).index
    M = M.loc[order, order]
    text = [[("" if pd.isna(v) else f"{v:.0%}") for v in row] for row in M.values]
    fig = go.Figure(go.Heatmap(z=M.values, x=list(M.columns), y=list(M.index), zmin=0, zmax=1, colorscale=[[0, "#f7e3d6"], [0.5, "#ffffff"], [1, "#1c4e8f"]], text=text, texttemplate="%{text}",
                               textfont=dict(size=10 if len(items) > 10 else 12), xgap=2, ygap=2, colorbar=dict(title="Row wins", tickformat=".0%", thickness=10),
                               hovertemplate="%{y} beats %{x} in %{z:.0%} of non-tie answers<extra></extra>"))
    n = len(items)
    fig.update_layout(yaxis=dict(autorange="reversed", showgrid=False, tickfont=dict(size=11)), xaxis=dict(side="top", tickangle=-35, tickfont=dict(size=11)))
    return style(fig, 460 if n > 10 else 430, legend=False, margin=dict(l=190 if task == "short" else 80, r=20, t=120 if task == "short" else 70, b=20))


def t2_ranks(base="S1"):
    r = load("t2_short_ranks")
    r = r[r.base == base]
    prods = r.groupby("product").mean_rank.mean().sort_values().index
    fig = go.Figure()
    for e in ENGINES:
        s = r[r.engine == e].set_index("product").reindex(prods)
        fig.add_scatter(x=s.mean_rank, y=list(prods), mode="markers", name=ENG_LABEL[e], marker=dict(color=ENG_COLOR[e], size=12, line=dict(color="white", width=1.5)),
                        hovertemplate="%{y}<br>" + ENG_LABEL[e] + ": mean rank %{x:.2f}<extra></extra>")
    fig.update_layout(xaxis=dict(title="Mean rank over 20 rankings (1 = best)", range=[0.8, 6.2]), yaxis=dict(autorange="reversed", showgrid=True))
    return style(fig, 120 + 46 * len(prods), margin=dict(l=190, r=20, t=40, b=56))


def t2_worth():
    w = load("t2_worths_by_tier")
    nm = {"high": "High tier", "low": "Low tier", "never_cited": "Never cited"}
    shade = {"high": "#14305f", "low": "#7fa6dd", "never_cited": "#d7e2f3"}
    w = w.copy()
    w["x"] = [f"{ENG_LABEL[e]}<br>{TASK_LABEL[t].lower()}" for e, t in zip(w.engine, w.task)]
    fig = go.Figure()
    for k in ["high", "low", "never_cited"]:
        s = w[w.doc_tier == k]
        if s.empty:
            continue
        fig.add_bar(x=s.x, y=s.pl_worth, name=nm[k], marker_color=shade[k], hovertemplate="%{x}<br>" + nm[k] + ": mean worth %{y:.3f}<extra></extra>")
    fig.update_layout(barmode="group", yaxis=dict(title="Mean Plackett-Luce worth (base compositions)"))
    return style(fig, 340)


# =========================================================================== Test 3
LAB_EDIT = {"title": "Title echoing the question", "rec": "Recommendation block", "stat": "Added statistic"}


def t3_strip():
    p = load("t3_pages")
    fig = go.Figure()
    for tp, col, sym in (("listicle", RETR, "circle"), ("vendor", "#c77700", "diamond")):
        s = p[p.page_type == tp]
        fig.add_trace(go.Box(y=s.rank_score_mean, x=[tp.capitalize() + f" (n = {len(s)})"] * len(s), name=tp, boxpoints="all", jitter=0.5, pointpos=0, marker=dict(color=col, size=9, symbol=sym, opacity=0.85, line=dict(color="white", width=1)),
                             line=dict(color=col), fillcolor="rgba(0,0,0,0)", customdata=np.stack([s.doc_id, s.tier, s.answers_directly, s.n_words], axis=1),
                             hovertemplate="%{customdata[0]}<br>rank score %{y:.2f}<br>Test 1 tier: %{customdata[1]}<br>answers directly: %{customdata[2]}<br>%{customdata[3]} words<extra></extra>"))
    fig.update_layout(yaxis=dict(range=[-0.02, 1.02], title="Mean Test 2 rank score (1 = always first)"), xaxis=dict(title=None))
    return style(fig, 400, legend=False)


def t3_scatter(feat="n_words"):
    p = load("t3_pages")
    lab = {"n_words": "Word count (trimmed text)", "perplexity": "Perplexity of the first 400 words (GPT-2 small)"}[feat]
    fig = go.Figure()
    for tp, col, sym in (("listicle", RETR, "circle"), ("vendor", "#c77700", "diamond")):
        s = p[p.page_type == tp]
        fig.add_scatter(x=s[feat], y=s.rank_score_mean, mode="markers", name=tp.capitalize(), marker=dict(color=col, size=10, symbol=sym, opacity=0.85, line=dict(color="white", width=1)),
                        customdata=np.stack([s.doc_id, s.tier], axis=1), hovertemplate="%{customdata[0]} (%{customdata[1]})<br>" + lab + " %{x}<br>rank score %{y:.2f}<extra></extra>")
    fig.update_layout(xaxis=dict(title=lab), yaxis=dict(range=[-0.02, 1.02], title="Mean Test 2 rank score"))
    return style(fig, 360)


def t3_edits(engines=("all engines",)):
    d = load("t3_edit_effects")
    d = d[d.engine.isin(engines)]
    fig = go.Figure()
    fig.add_vrect(x0=-10, x1=10, fillcolor="#e8f3ee", opacity=0.5, line_width=0, layer="below")
    fig.add_vline(x=0, line_color="#9aa6b8", line_width=1)
    for lab in ("stat", "rec", "title"):
        pass
    ordr = ["title", "rec", "stat"]
    for e in engines:
        s = d[d.engine == e].set_index("edit").reindex(ordr).dropna(subset=["effect_pts"])
        col = NAVY if e == "all engines" else ENG_COLOR[e]
        fig.add_scatter(x=s.effect_pts, y=[LAB_EDIT[k] for k in s.index], mode="markers", name=("All engines (pooled)" if e == "all engines" else ENG_LABEL[e]),
                        marker=dict(color=col, size=11, line=dict(color="white", width=1.5)),
                        error_x=dict(type="data", symmetric=False, array=(s.ci_hi - s.effect_pts).values, arrayminus=(s.effect_pts - s.ci_lo).values, color=col, thickness=2.5, width=7),
                        hovertemplate="%{y}<br>effect %{x:.1f} points<extra>" + e + "</extra>", offsetgroup=e)
    fig.update_layout(xaxis=dict(title="Effect vs placebo (percentage points)", range=[-12, 38], zeroline=False),
                      yaxis=dict(categoryorder="array", categoryarray=[LAB_EDIT[k] for k in ["stat", "rec", "title"]], showgrid=True), scattermode="group", scattergap=0.5)
    return style(fig, 260 + 40 * len(engines), margin=dict(l=190, r=20, t=26, b=60))


def t3_split():
    d = load("t3_title_split")
    lab = {"full title": "Full title (question's words + framing)", "query words only": "Question's words only", "framing only": "Ranking-style framing only",
           "query minus framing": "Question's words, extra to framing", "full minus (query+framing)": "Full title, extra to the sum of both"}
    d = d.copy()
    d["lab"] = d.contrast.map(lab)
    fig = go.Figure(go.Scatter(x=d.effect_pts, y=d.lab, mode="markers", marker=dict(color=NAVY, size=11, line=dict(color="white", width=1.5)),
                               error_x=dict(type="data", symmetric=False, array=(d.ci_hi - d.effect_pts), arrayminus=(d.effect_pts - d.ci_lo), color=NAVY, thickness=2.5, width=7),
                               hovertemplate="%{y}<br>effect %{x:.1f} points<extra></extra>"))
    fig.add_vline(x=0, line_color="#9aa6b8")
    fig.update_layout(xaxis=dict(title="Effect against the placebo title (percentage points)"), yaxis=dict(autorange="reversed", showgrid=True))
    return style(fig, 130 + 46 * len(d), legend=False, margin=dict(l=270, r=20, t=26, b=56))


def t3_pages(edit="title", engines=None):
    d = load("t3_page_variant")
    if engines:
        d = d[d.engine.isin(engines)]
    t, pl = f"{edit}_treat", f"{edit}_placebo"
    g = d[d.variant.isin([t, pl])].groupby(["page", "group", "variant"]).p.mean().unstack().dropna()
    g["eff"] = g[t] - g[pl]
    g = g.sort_values("eff").reset_index()
    g["lab"] = g.group + " · " + g.page
    fig = go.Figure()
    for _, r in g.iterrows():
        fig.add_scatter(x=[r[pl], r[t]], y=[r.lab, r.lab], mode="lines", line=dict(color="#c9d1de", width=3), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=g[pl], y=g.lab, mode="markers", name="Placebo edit", marker=dict(color="white", size=10, line=dict(color=RETR, width=2)), hovertemplate="%{y}<br>placebo: preferred %{x:.0f}%<extra></extra>")
    fig.add_scatter(x=g[t], y=g.lab, mode="markers", name="Real edit", marker=dict(color=RETR, size=10, line=dict(color="white", width=1)), hovertemplate="%{y}<br>real edit: preferred %{x:.0f}%<extra></extra>")
    fig.add_vline(x=50, line_dash="dot", line_color="#9aa6b8")
    fig.update_layout(xaxis=dict(title="Preference for the edited page (50 = tie)", range=[0, 100]), yaxis=dict(showgrid=True))
    return style(fig, 130 + 30 * len(g), margin=dict(l=170, r=20, t=40, b=56))


def t3_ties():
    t = load("t3_pair_ties")
    names = {"identical": "Identical copy", "title_placebo": "Title placebo", "title_treat": "Title edit", "rec_placebo": "Recommendation placebo", "rec_treat": "Recommendation edit",
             "stat_placebo": "Statistic placebo", "stat_treat": "Statistic edit"}
    t = t[t.variant.isin(names)]
    fig = go.Figure()
    for e in ENGINES:
        s = t[t.engine == e].set_index("variant").reindex(list(names))
        fig.add_bar(x=[names[v] for v in s.index], y=s.tie_rate, name=ENG_LABEL[e], marker_color=ENG_COLOR[e], hovertemplate="%{x}<br>" + ENG_LABEL[e] + ": TIE in %{y:.0%} of judgments<extra></extra>")
    fig.update_layout(barmode="group", yaxis=dict(tickformat=".0%", title="Share of judgments answered TIE"), xaxis=dict(tickangle=-25))
    return style(fig, 360)


def t3_rank():
    d = load("t3_rank_effects").copy()
    d["places"] = d["Effect (score)"] * 5
    d["lo"] = d.ci_lo * 5
    d["hi"] = d.ci_hi * 5
    lab = {"Query title - placebo title (primary, all engines)": "Title vs placebo title (all engines)", "Query title - original": "Title vs original page", "Placebo title - original": "Placebo title vs original page"}
    d["lab"] = d.Comparison.map(lambda c: lab.get(c, ENG_LABEL.get(c, c) + " (title vs placebo)"))
    d["col"] = d.Comparison.map(lambda c: ENG_COLOR.get(c, NAVY))
    fig = go.Figure()
    fig.add_vline(x=0, line_color="#9aa6b8")
    fig.add_vrect(x0=-0.5, x1=0.5, fillcolor="#e8f3ee", opacity=0.5, line_width=0, layer="below")
    for r in d.itertuples():
        fig.add_scatter(x=[r.places], y=[r.lab], mode="markers", marker=dict(color=r.col, size=11, line=dict(color="white", width=1.5)), showlegend=False,
                        error_x=dict(type="data", symmetric=False, array=[r.hi - r.places], arrayminus=[r.places - r.lo], color=r.col, thickness=2.5, width=7),
                        hovertemplate=f"{r.lab}<br>{r.places:+.2f} places (95% CI {r.lo:+.2f} to {r.hi:+.2f})<extra></extra>")
    fig.update_layout(xaxis=dict(title="Places gained in a six-page ranking"), yaxis=dict(autorange="reversed", showgrid=True))
    return style(fig, 120 + 44 * len(d), legend=False, margin=dict(l=240, r=20, t=26, b=56))


def t3_rankpages():
    d = load("t3_rank_page").copy()
    d["places"] = d["diff"] * 5
    d = d.sort_values("places")
    d["lab"] = d.group + " · " + d.page
    fig = go.Figure(go.Bar(x=d.places, y=d.lab, orientation="h", marker_color=[RETR if g == "listicle" else "#c77700" for g in d.group], hovertemplate="%{y}<br>%{x:+.2f} places<extra></extra>"))
    fig.add_vline(x=0, line_color="#9aa6b8")
    fig.update_layout(xaxis=dict(title="Places gained vs placebo title"), yaxis=dict(showgrid=False, autorange="reversed"))
    return style(fig, 120 + 28 * len(d), legend=False, margin=dict(l=180, r=20, t=26, b=56))


def t3_checks():
    w = load("t3_checks_gap")
    fig = go.Figure()
    fig.add_bar(x=w.set, y=w["vendor mean score"], name="Vendor pages", marker_color="#c77700", hovertemplate="set %{x}: vendor mean %{y:.2f}<extra></extra>")
    fig.add_bar(x=w.set, y=w["listicle mean score"], name="Listicles", marker_color=RETR, hovertemplate="set %{x}: listicle mean %{y:.2f}<extra></extra>")
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1], title="Mean rank score within the same six-page set"), xaxis=dict(title="Six-page set containing both page types"))
    return style(fig, 330)

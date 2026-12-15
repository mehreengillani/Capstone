"""Measuring What Drives Citation in AI Search Engines: interactive companion to the DATA 698 capstone.

Run locally:   shiny run --reload shiny_app/app.py      (from the repository root)
Data:          aggregated results in shiny_app/data (rebuild with python shiny_app/build_app_data.py)
Code and raw data live in the GitHub repository; the "Code and reproduce" page reads it live.
"""
import pandas as pd
from shiny import App, reactive, render, ui
from shinywidgets import output_widget, render_plotly

import figs
from utils import (APP_DIR, ENG_LABEL, ENGINES, REPO, REPO_URL, build_info, callout, card, fmt_p, grid, html_table, kpi, latest_commit, load, read_me, repo_file, section)

# ------------------------------------------------------------------------------------------ static content
FILES = [  # (group, file, what it does)
    ("Start here", "README.md", "Project overview, how to get the data, how to reproduce every result"),
    ("Start here", "DATA.md", "What is in the data bundle and where each prompt set lives"),
    ("Start here", "prompts.py", "The 115 Test 1 questions with topic and intent"),
    ("Test 1: live-search stability", "data_extract.py", "Collects 115 questions × 5 runs × 3 engines (needs API keys)"),
    ("Test 1: live-search stability", "claude_search_characterization.py", "Re-runs Claude to record whether web search was invoked"),
    ("Test 1: live-search stability", "test1_results.ipynb", "Reproduces every Test 1 number and figure"),
    ("Test 2: controlled choices", "fetch_urls.py", "Fetches and trims the pages (about 400 words each)"),
    ("Test 2: controlled choices", "build_compositions.py", "Builds the base compositions and leave-one-out variants"),
    ("Test 2: controlled choices", "collect_test2.py", "Collects rankings of long pages"),
    ("Test 2: controlled choices", "collect_test2_short.py", "Collects rankings of short product descriptions"),
    ("Test 2: controlled choices", "collect_transitivity.py", "Collects pairwise judgments (A or B or TIE)"),
    ("Test 2: controlled choices", "iia_common.py", "Shared helpers for the IIA analysis"),
    ("Test 2: controlled choices", "iia_pairwise_equiv.py", "Effect size, noise floor and upper bound for IIA"),
    ("Test 2: controlled choices", "iia_lrt.py", "Plackett-Luce likelihood-ratio test (parametric bootstrap null)"),
    ("Test 2: controlled choices", "iia_lrt_perm.py", "Plackett-Luce likelihood-ratio test (permutation null)"),
    ("Test 2: controlled choices", "iia_power.py", "Power simulation for the IIA test"),
    ("Test 2: controlled choices", "transitivity_pooled.py", "Pooled transitivity analysis"),
    ("Test 2: controlled choices", "transitivity_strong_v2.py", "Strong-transitivity null with position bias"),
    ("Test 2: controlled choices", "test2_results.ipynb", "Reproduces every Test 2 number and figure"),
    ("Test 3: page features and edits", "t3_features.py", "Word count, statistic, perplexity features"),
    ("Test 3: page features and edits", "t3_build_variants.py", "Builds the edited versions (title, recommendation, statistic, placebos)"),
    ("Test 3: page features and edits", "t3_build_queues.py", "Builds the six-page ranking queues"),
    ("Test 3: page features and edits", "t3_collect_pairs.py", "Collects pairwise judgments of edited vs original"),
    ("Test 3: page features and edits", "t3_collect_rank.py", "Collects six-page rankings"),
    ("Test 3: page features and edits", "t3_analyze_pairs_v2.py", "Effects of edits in pairs"),
    ("Test 3: page features and edits", "t3_analyze_rank.py", "Effects of the title edit in rankings"),
    ("Test 3: page features and edits", "test3_results.ipynb", "Reproduces every Test 3 number and figure"),
]
LIMITS = [
    ("Generality: one query domain (CRM), small model variants, and in Test 3 only 12 edited pages with one example of each edit (one title, one recommendation block, one invented statistic)",
     "Results may not generalize; intervals are wide; other wording or a stronger statistic could behave differently"),
    ("Page sample: 26 ranked pages (18 listicles, 8 vendor pages) with only three high-tier pages; tiers come from pooled Test 1 citations, which are dominated by Perplexity and confounded with page type; the engines see the same pages",
     "Page type is an association, not a cause; tier-based preferences are partly circular; the OpenAI and Perplexity long-task IIA signal sits in one base (C6); per-engine results are descriptive"),
    ("Supplied text and settings: Test 3 engines judged supplied text, not live retrieval; Test 2 settings differ from Test 1 (smaller models, default sampling, Perplexity search not disabled, later Perplexity repeats on the Agent API after Sonar was retired, whose internals were not checked)",
     "The results show what the engines prefer given the text, not what they cite; cross-test attribution is not possible; Perplexity answers may reflect outside sources"),
    ("Edit design: the placebo title is not neutral (it contains \"CRM Software\" and lowered a page by about 0.2 places); \"Best\" and \"2026\" were not separated; the title is added at the top and the other edits at the end; a tie counts as half a preference, and most placebo and identical comparisons end in ties",
     "Which words and which position carry the title effect is not identified; the ordering title > recommendation > statistic cannot be attributed to content alone; effects are compressed toward zero, so sign and ordering are more reliable than the exact number of points"),
    ("Position: label and display position are confounded, and first-position effects are large for Claude and OpenAI in rankings",
     "Residual position bias adds noise; the likelihood-ratio tests model it and the permutation test relies on randomized display order"),
    ("IIA tests: at 20 rankings per composition the test detects very small shifts; the 10-point margin is a convention; the likelihood-ratio tests assume the model fits (Perplexity, short descriptions: bootstrap p = 0.005, permutation p = 0.19); only the likelihood-ratio statistic has a power simulation (iia_power.py)",
     "Conclusions rest on the size of the bounds (below six points), not on p-values; the model-free tests carry more weight; the coverage of the bounds is not verified"),
    ("Transitivity: only 45 of 105 possible long-task pairs were asked; ties are excluded (about a third of Claude and OpenAI answers on short descriptions); the null is fitted to the same data; one short description (Nutshell) refers to other products",
     "Cycles are separated from noise only through the model-based null; Claude and OpenAI have fewer decided triples on short descriptions; the cause of Perplexity's violation is untested"),
    ("Logging and labels: OpenAI logging omits whether search was invoked; Test 3 labels were not blind and many features were examined; the \u00b110-point and half-place margins are conventions",
     "\"No citation\" cannot be separated from \"did not search\"; the observational part is exploratory"),
]
ENGINE_TABLE = pd.DataFrame([
    ["Perplexity", "sonar-pro, Search API, pro search; reasoning-phase retrieval exposed", "sonar chat completions (first repeats); Agent API, effort \"fast\" (later repeats, after Sonar was retired)"],
    ["Claude", "claude-haiku-4-5, Messages API, web_search tool (max 3 uses)", "claude-haiku-4-5, Messages API, no tools; max_tokens 1,024 (rankings), 50 (pairs)"],
    ["OpenAI", "GPT-5.6 Luna, Responses API, web_search tool", "gpt-4o-mini, chat completions; max_tokens 1,024 (rankings), 50 (pairs)"],
], columns=["Engine", "Test 1 (live search)", "Tests 2 and 3 (controlled documents)"])
T3_DESIGN = pd.DataFrame([
    ["Pages: pool / ranked in Test 2 / edited", "44 / 26 / 12"],
    ["Page type, pool (listicle / vendor)", "28 / 16"],
    ["Page type, 12 edited pages (listicle / vendor)", "6 / 6 (three of the six listicles already name top picks)"],
    ["Versions of each edited page", "7 (identical copy, 3 edits, 3 placebos), plus 2 title-split versions"],
    ["Pairwise calls: 12 pages × 7 versions × 30 repeats × 3 engines", "7,560"],
    ["Title-split calls: 12 pages × 2 versions × 30 repeats × 3 engines", "2,160"],
    ["Six-page rankings: 24 queues × 3 versions × 10 repeats × 3 engines", "2,160"],
    ["All Test 3 calls", "11,880, each with a parsed answer"],
], columns=["Quantity", "Value"])
GLOSSARY = [
    ("GEO", "Generative engine optimization: shaping content so AI answer engines retrieve, prefer and cite it."),
    ("Retrieval vs citation", "Retrieval is the set of pages the search step surfaced; citation is the subset the final answer references."),
    ("Jaccard", "Pages in both lists divided by pages in either list. 1 means the same set, 0 means nothing in common; order is ignored."),
    ("RBO", "Rank-biased overlap: compares two ordered lists from the top down, weighting the top most (p = 0.9)."),
    ("IIA", "Independence of irrelevant alternatives: removing an item should not change how the others compare with each other."),
    ("Transitivity", "If A is preferred to B and B to C, then A should be preferred to C. A cycle breaks this."),
    ("Plackett-Luce", "A model of rankings in which each item has a worth and higher worth means a higher expected rank."),
    ("Placebo edit", "A length-matched edit that changes wording without adding the feature under test, used as the comparison for the real edit."),
    ("Holm correction", "A step-down correction for testing three planned edits at once."),
]

# ------------------------------------------------------------------------------------------ helpers for headline numbers
S1 = load("t1_summary").set_index("engine")
IIA = load("t2_iia")
TR = load("t2_transitivity")
EFF = load("t3_edit_effects").set_index(["engine", "edit"])
bi = build_info()


def overview_page():
    perp = S1.loc["perplexity"]
    ub = IIA.upper95.max() * 100
    tr = TR[(TR.Task == "Short") & (TR.Engine == "Perplexity")].iloc[0]
    title, rec, stat = (EFF.loc[("all engines", k)] for k in ("title", "rec", "stat"))
    return ui.div(
        ui.div(
            ui.div("DATA 698 Capstone · Interactive companion", class_="eyebrow"),
            ui.h1("Measuring What Drives Citation in AI Search Engines"),
            ui.p("Three engines (Perplexity, Claude, OpenAI), three tests: how repeatable are the pages an answer engine finds and cites, do its choices follow the rules of consistent choice, "
                 "and which page features and edits change what it prefers."),
            ui.div("Mehreen Ali Gillani", ui.tags.br(), "Supervised by Professor George Hagstrom", class_="meta"),
            ui.div(ui.tags.a("View the code on GitHub", href=REPO_URL, target="_blank", class_="btn-gh"),
                   ui.tags.a("Reproduce the results", href=REPO_URL + "#quick-start-reproduce-every-result-no-api-calls-no-keys", target="_blank", class_="btn-ghost"), class_="btnrow"),
            class_="hero"),
        grid(kpi("115", "prompts", "10 topics, 4 prompt types", True), kpi("1,725", "live-search runs", "115 prompts × 3 engines × 5 repeats"),
             kpi("44", "web pages in the controlled pool", "from one CRM question"), kpi("3,780", "ranking calls + 3,780 pairwise calls", "Test 2, 20 rankings per composition"),
             kpi("11,880", "Test 3 calls", "12 edited pages, pairs and rankings"), n=5),
        section("The question", "AI search engines answer directly and cite only a few sources, so being cited decides whether a page is seen at all. If those citations are unstable, or the engine's choices are inconsistent, "
                               "optimizing a page for citation is guesswork. This project separates where the instability comes from and which page properties actually move the outcome."),
        grid(
            ui.div(ui.span("Test 1", class_="tag"), ui.h3("Live-search stability"), ui.div("Ask the same question five times. Are the pages the engine finds steadier than the pages it cites?", class_="q"),
                   ui.tags.ul(ui.tags.li(f"Perplexity: finding {perp.jac_ret:.2f} vs citing {perp.jac_cit:.2f} (Jaccard)"), ui.tags.li(f"Claude: {S1.loc['claude'].jac_ret:.2f} vs {S1.loc['claude'].jac_cit:.2f}"),
                              ui.tags.li(f"OpenAI cites least stably ({S1.loc['openai'].jac_cit:.2f}); it exposes no retrieval"))
                   , class_="tcard t1"),
            ui.div(ui.span("Test 2", class_="tag"), ui.h3("Controlled choices"), ui.div("Fix the candidate pages in the prompt. Does removing one change the order of the others (IIA)? Are pairwise choices transitive?", class_="q"),
                   ui.tags.ul(ui.tags.li(f"IIA: shifts of at most {ub:.1f} points, every upper bound under the 10-point margin"),
                              ui.tags.li(f"Transitive, except Perplexity on short descriptions ({tr['Violation, pts']} points, bound {tr['95% upper bound, pts']})"),
                              ui.tags.li("Display position matters, differently for each engine")), class_="tcard t2"),
            ui.div(ui.span("Test 3", class_="tag"), ui.h3("Page features and edits"), ui.div("Which features go with a high rank, and which edits change preference compared with a placebo edit?", class_="q"),
                   ui.tags.ul(ui.tags.li("Listicles rank above vendor pages (+0.43 on a 0 to 1 score)"),
                              ui.tags.li(f"Title echoing the question: {title.effect_pts:+.1f} points; recommendation block: {rec.effect_pts:+.1f}; added statistic: {stat.effect_pts:+.1f}"),
                              ui.tags.li("In six-page rankings the title edit moves a page up about 1.1 places")), class_="tcard t3"),
            n=3),
        callout(ui.tags.b("Conclusion. "), "Visibility in AI search is unstable, and that instability arises mostly at the citation stage rather than the retrieval stage, although Claude's retrieval also varies. "
                "A single measurement of citation is therefore not a reliable picture of visibility: it should be repeated and read together with what the engine retrieved. Once search is removed and the candidates are fixed, "
                "the engines choose largely consistently. In that setting a title that echoes the question or a recommendation block raises preference, while an added statistic barely does. "
                "These results rest on 12 pages, one query and small model variants, so they suggest, rather than establish, what would change citation in live search.", kind="key"),
        section("How the study fits together"),
        ui.div(ui.tags.img(src="fig1_pipeline.png", style="width:100%;max-width:1100px;display:block;margin:0 auto;border:1px solid #e3e8ef;border-radius:10px;background:#fff;padding:.5rem"),
               ui.div("Overview of the three data pipelines. Test 1 collects live-search responses; Test 2 puts a fixed set of items in the prompt and applies the IIA and transitivity tests; Test 3 places edited versions of 12 pages in the prompt.",
                      class_="muted small", style="text-align:center;margin-top:.5rem")),
        section("Where to go next"),
        grid(card("Explore the data", ui.p("Design, engines, the 115 prompts and the page pool, with a searchable prompt table."), ui.input_action_link("go_data", "Open Data and design →")),
             card("Run the tests", ui.p("Interactive charts for each test: choose the metric, engine, topic or edit and watch the numbers change."), ui.input_action_link("go_t1", "Start with Test 1 →")),
             card("Check the work", ui.p("Methods, limitations, and a live view of the code in the GitHub repository so every number can be traced."), ui.input_action_link("go_code", "Open Code and reproduce →")), n=3),
        class_="page-wrap")


# ------------------------------------------------------------------------------------------ Data page
def data_page():
    prompts = load("t1_prompts")
    cats = ["All"] + sorted(prompts.category.unique())
    return ui.div(
        section("Data and study design", "Everything the three tests rest on: the engines and their settings, how the prompts and pages were chosen, and how much data was collected."),
        ui.navset_pill(
            ui.nav_panel("Engines and settings", ui.div(card("Engines and configurations", ui.div(html_table(ENGINE_TABLE), class_="tbl-wrap"),
                                                             note="Sampling parameters were left at provider defaults. Engine settings differ between tests, so results are not compared across tests."), class_="pt"),
                         read_me("Test 1 used each engine's own live web search. Tests 2 and 3 supplied the documents in the prompt, with no search.")),
            ui.nav_panel("Test 1 sample", ui.div(grid(card("Runs collected", ui.output_ui("t1_desc_table"), subtitle="counts computed from the extraction file"),
                                                       card("Questions by topic and intent", ui.output_ui("t1_topic_counts")), n=2)),
                         callout("Two signals are recorded per run where the engine exposes them: ", ui.tags.b("retrieval"), " (URLs the search step surfaced) and ", ui.tags.b("citation"),
                                 " (the subset the final answer references). OpenAI exposes only citations.", kind="info")),
            ui.nav_panel("Prompt browser", card("All 115 Test 1 prompts", ui.div(ui.input_select("pb_cat", "Topic", cats), ui.input_select("pb_int", "Intent", ["All", "commercial", "informational"]),
                                                                                    ui.input_select("pb_pol", "Claude search policy", ["All", "always", "mixed", "never"]), class_="ctrl"),
                                                 ui.output_data_frame("prompt_grid"),
                                                 note="Search policy: 'always' = Claude used web search in 5 of 5 runs, 'never' = 0 of 5, 'mixed' = 1 to 4. The full list is Appendix A of the report and prompts.py in the repository.")),
            ui.nav_panel("Test 2 design", ui.div(grid(card("Ranking design", ui.output_ui("t2_design_table")), card("Pairwise (transitivity) data", ui.output_ui("t2_pair_table")), n=2)),
                         callout("Each base composition has six pages (two high-tier, two low-tier, two never-cited) and six leave-one-out variants, so a base contributes seven compositions. "
                                 "Tiers come from how often Test 1 engines cited the page: high = four or more citations, low = one to three, never cited = none.", kind="info")),
            ui.nav_panel("Page pool", ui.div(grid(card("The 44-page pool", ui.output_ui("pool_table"), subtitle="pages surfaced by one CRM question"),
                                                   card("Test 3 design", html_table(T3_DESIGN), subtitle="what was collected"), n=2)),
                         read_me("The three tests use different parts of the pool: Test 2 ranks 26 of the 44 pages; Test 3 relates features to their rank and edits 12 pages (5 of the 26 and 7 of the other 18).")),
            id="data_tabs"),
        class_="page-wrap")


# ------------------------------------------------------------------------------------------ Test 1
def test1_page():
    return ui.div(
        section("Test 1: How steady are the pages an engine finds and cites?", "Each of 115 questions was asked five times to each engine with live search. Stability is how much two runs of the same question agree."),
        ui.navset_pill(
            ui.nav_panel("Finding vs citing", ui.div(
                ui.div(ui.input_radio_buttons("t1_metric", "Similarity measure", {"jac": "Jaccard (set overlap)", "rbo": "RBO (order-aware)", "top5": "Top-5 overlap (equal list size)"}, inline=False),
                       ui.input_radio_buttons("t1_dist_sig", "Distribution of pair scores", {"ret": "Retrieval", "cit": "Citation"}, selected="cit", inline=True),
                       class_="ctrl"),
                grid(card("Mean cross-run similarity", output_widget("t1_bars"), note="Higher = the two runs returned the same pages. OpenAI exposes no retrieval signal."),
                     card("Spread across run pairs", output_widget("t1_dist"), note="Each pair of runs of the same question is one observation (2,725 pairs in total)."), n=2),
                callout(ui.tags.b("What it shows. "), "For both engines that show their retrieval, finding is steadier than citing, also at equal list size (top 5). "
                        "Perplexity's retrieval is close to deterministic; OpenAI's citations are the least steady.", kind="key"))),
            ui.nav_panel("By topic and question", ui.div(
                ui.div(ui.input_radio_buttons("t1_tm", "Measure", {"jac": "Jaccard", "rbo": "RBO"}, inline=True), ui.input_radio_buttons("t1_ts", "Signal", {"cit": "Citation", "ret": "Retrieval"}, inline=True), class_="ctrl"),
                grid(card("Stability by topic", output_widget("t1_topic"), note="Mean of question-level scores. Blank = the engine does not expose that signal."),
                     card("Each question: retrieval against citation", output_widget("t1_scatter"), note="Hover a point to read the question. Perplexity and Claude only."), n=2),
                card("Question explorer", ui.output_data_frame("t1_prompt_grid"), note="Question-level mean Jaccard per engine and signal (average over the 10 run pairs). Sort or filter any column."))),
            ui.nav_panel("Search and citation gaps", ui.div(
                grid(card("Claude: how often it searched", output_widget("t1_claude"), note="Claude decides for itself whether to call web search."),
                     card("Claude's search policy per question", output_widget("t1_policy"), note="Most questions are 'always' or 'never', so search is a property of the question, not a coin flip."),
                     card("OpenAI: runs with no citation", output_widget("t1_openai"), note="The collection script logs citations but not whether search was invoked, so 'no citation' cannot be split into 'did not search' and 'searched but cited nothing'."), n=3),
                grid(card("Perplexity's one anomaly: query decomposition", output_widget("t1_pool"), note="Rarely, Perplexity splits a commercial question into sub-searches and returns a pool several times larger."),
                     card("Runs with a pool over twice the usual size", ui.output_ui("t1_blowups")), n=2))),
            ui.nav_panel("Robustness", ui.div(
                grid(card("Does the RBO weighting change the conclusion?", output_widget("t1_sens"), note="Moving p from 0.5 to 0.98 shifts each average by at most a few hundredths and never changes the order of engines or the finding-vs-citing gap."),
                     card("List sizes", output_widget("t1_sizes"), note="Engines find about 10 pages per run and cite about 5, so the equal-size (top-5) comparison matters."), n=2),
                card("Equal-size comparison and chance baseline", ui.output_ui("t1_eq_table"),
                     note="Chance baseline: pick as many pages at random from the run's retrieved pool as the run cited, keep five, and compare run to run. Real citation is far above it, so citing is systematic, just less repeatable than finding."))),
            id="t1_tabs"),
        class_="page-wrap")


# ------------------------------------------------------------------------------------------ Test 2
def test2_page():
    return ui.div(
        section("Test 2: Do the engines keep their preferences consistent?", "Search is removed. A fixed set of items is placed in the prompt, so any change in preference comes from the choice itself rather than from retrieval."),
        ui.navset_pill(
            ui.nav_panel("What gets ranked first", ui.div(
                ui.div(ui.input_radio_buttons("t2_task_a", "Task", {"long": "Long pages", "short": "Short descriptions"}, inline=True), class_="ctrl"),
                grid(card("Which tier ends up first", output_widget("t2_rank1"), note="Tier = how often Test 1 engines cited the page. A tier-blind engine would show roughly equal shares."),
                     card("Does display position matter?", output_widget("t2_position"), note="Items were shown in a freshly shuffled order each run. Bars above the chance marker mean position helps the item."), n=2),
                read_me("The display order was reshuffled for every ranking, and the shuffle seed was stored, so position effects can be separated from item effects."))),
            ui.nav_panel("IIA", ui.div(
                ui.div(ui.input_checkbox_group("t2_iia_tasks", "Task", {"long": "Long pages", "short": "Short descriptions"}, selected=["long", "short"], inline=True), class_="ctrl"),
                grid(card("Shift in pairwise order when one item is removed", output_widget("t2_iia"), note="Dot = noise-corrected shift; whisker = one-sided 95% upper bound. Green zone = inside the 10-point tolerance margin."),
                     card("How much shift can the test detect?", output_widget("t2_power"), note="Power simulation for 20 rankings per composition and six removals."), n=2),
                card("IIA results table", ui.output_ui("t2_iia_table"), note="p: model-free permutation test, uncorrected (Bonferroni threshold for six cells is 0.008). LRT columns: Plackett-Luce likelihood-ratio tests with a display-slot effect."),
                callout(ui.tags.b("What it shows. "), "All three engines show a statistically detectable but small shift in at least one task, and in no cell does the shift approach the 10-point margin. "
                        "Removing a page changes the order of the others only slightly.", kind="key"))),
            ui.nav_panel("Transitivity", ui.div(
                ui.div(ui.input_radio_buttons("t2_h_task", "Task", {"short": "Short descriptions", "long": "Long pages"}, inline=True), ui.input_radio_buttons("t2_h_eng", "Engine", {e: ENG_LABEL[e] for e in ENGINES}, selected="perplexity", inline=True), class_="ctrl"),
                grid(card("Violation of transitivity", output_widget("t2_trans"), note="Noise-corrected violation of moderate stochastic transitivity, with one-sided 95% upper bound."),
                     card("Who beats whom", output_widget("t2_heat"), note="Share of non-tie answers in which the row item beat the column item, items sorted by overall wins."), n=2),
                card("Transitivity table", ui.output_ui("t2_trans_table"), note="Cyclic triples: observed count, with the count expected under the transitive model with position bias and the p-value of the cycle count. Violation: noise-corrected, with its one-sided 95% upper bound. LRT p: transitive Bradley-Terry model with a position effect against a saturated model."),
                card("The one clear violation: Perplexity on short descriptions", ui.output_ui("t2_cycles_table"), note="Each row is a cycle in the pooled answers: A over B, B over C, yet C over A."))),
            ui.nav_panel("Item scores", ui.div(
                ui.div(ui.input_radio_buttons("t2_base", "Short-description base set", {"S1": "S1", "S2": "S2", "S3": "S3"}, inline=True), class_="ctrl"),
                grid(card("Mean rank of each product", output_widget("t2_ranks"), note="Each dot is the product's mean position over 20 rankings of the six-product base set."),
                     card("Fitted Plackett-Luce worth by tier", output_widget("t2_worth"), note="A higher worth means the item is more likely to be ranked higher."), n=2))),
            id="t2_tabs"),
        class_="page-wrap")


# ------------------------------------------------------------------------------------------ Test 3
def test3_page():
    return ui.div(
        section("Test 3: What goes with a high rank, and what edits change it?", "Part A is observational (26 pages); parts B and C are controlled experiments on 12 edited pages, each judged against its original and against a length-matched placebo edit."),
        ui.navset_pill(
            ui.nav_panel("Page features", ui.div(
                ui.div(ui.input_radio_buttons("t3_feat", "Compare rank score with", {"n_words": "Word count", "perplexity": "Perplexity of first 400 words"}, inline=True), class_="ctrl"),
                grid(card("Page type and rank", output_widget("t3_strip"), note="Each point is one of the 26 ranked pages. Rank score: 1 = always ranked first, 0 = always last."),
                     card("Other features", output_widget("t3_scatter"), note="Once page type is known, statistic, word count and perplexity show no association."), n=2),
                card("Feature table", ui.output_ui("t3_feat_table"), note="p-values for within-type features come from permutations that shuffle the feature only within each page type, so page type cannot create the result."),
                callout(ui.tags.b("Observational. "), "Listicles differ from vendor pages in title wording, in recommendations and in layout, so this part cannot say which difference matters, and several features were examined.", kind="warn"))),
            ui.nav_panel("Edits in pairs", ui.div(
                ui.div(ui.input_checkbox_group("t3_eng", "Show", {"all engines": "All engines (pooled)", "perplexity": "Perplexity", "claude": "Claude", "openai": "OpenAI"}, selected=["all engines"], inline=True), class_="ctrl"),
                grid(card("Effect of each edit against its placebo", output_widget("t3_edits"), note="Positive = the edited page is preferred more than its placebo version. Green zone = inside the 10-point equivalence margin."),
                     card("Which part of the title matters?", output_widget("t3_split"), note="The question's words (\"Best CRM Software in 2026: A Practical Overview\") carry the effect; ranking-style framing alone (\"Top Picks Compared: Ranked Choices for Sales Teams\") adds little."), n=2),
                card("Edit effects table", ui.output_ui("t3_edit_table"), note="Holm p-values are for the three planned edits pooled over engines; per-engine rows are descriptive because the engines see the same pages. OpenAI answered TIE to every recommendation and statistic edit, so its effects there are zero by construction."),
                callout(ui.tags.b("What it shows. "), "A title with the question's words and a recommendation block raise preference; an added statistic barely does (its whole interval lies inside the ten-point margin). "
                        "Identical copies drew only ties, so the engines did not react to an edit as such.", kind="key"))),
            ui.nav_panel("Page by page", ui.div(
                ui.div(ui.input_radio_buttons("t3_pg_edit", "Edit", {"title": "Title", "rec": "Recommendation block", "stat": "Added statistic"}, inline=True),
                       ui.input_checkbox_group("t3_pg_eng", "Engines", {e: ENG_LABEL[e] for e in ENGINES}, selected=list(ENGINES), inline=True), class_="ctrl"),
                grid(card("Real edit against placebo, for each of the 12 pages", output_widget("t3_pages"), note="Filled dot = real edit, hollow dot = placebo. Longer segments to the right mean a bigger gain."),
                     card("How often the engines answered TIE", output_widget("t3_ties"), note="Most ties are in the placebo and identical-copy rows."), n=2))),
            ui.nav_panel("Six-page rankings", ui.div(
                grid(card("Does the title edit move a page up?", output_widget("t3_rank"), note="1 place = 0.2 on the rank score. Green zone = half a place."),
                     card("Gain for each page", output_widget("t3_rankpages"), note="Title edit vs placebo title, mean over engines and queues."), n=2),
                callout(ui.tags.b("What it shows. "), "In six-page rankings the title edit moves the target page up about 1.1 places over the placebo title, for all 12 pages, and the placebo title itself lowers a page by about 0.2 places.", kind="key"))),
            ui.nav_panel("Is it just the counts?", ui.div(
                ui.div("18 of the 26 ranked pages are listicles and only 8 are vendor pages. These checks ask whether the gap is produced by the unequal numbers.", class_="readme"),
                grid(card("Same six-page set, both page types", output_widget("t3_checks"), note="Within sets that contain both types, listicles are ahead in every set."),
                     card("Set composition", ui.output_ui("t3_checks_table")), n=2))),
            id="t3_tabs"),
        class_="page-wrap")


# ------------------------------------------------------------------------------------------ Methods
def methods_page():
    return ui.div(
        section("Methods and statistics", "Each test states the assumption being checked, the statistic used, and how its null distribution is obtained."),
        grid(
            card("Test 1: cross-run stability",
                 ui.p("For each question and engine, five runs give ten pairs of runs. Each pair is scored two ways."),
                 ui.div("Jaccard(S, T) = |S ∩ T| / |S ∪ T|", class_="formula"),
                 ui.p("RBO (Webber et al., 2010) compares two ranked lists from the top down, weighting early positions more:"),
                 ui.div("RBO_p(S, T) = Σ_d (1 − p) p^(d−1) A_d / Σ_d (1 − p) p^(d−1),   A_d = |S₁:d ∩ T₁:d| / d", class_="formula"),
                 ui.p("p = 0.9 puts most weight on the first few positions (p = 0.5 and 0.98 are reported as a check). Pair scores of a question share runs, so they are averaged within each question and the question is the unit of inference. "
                      "URLs are normalized first (lower case, no scheme or www, no trailing slash).", class_="small")),
            card("Test 2: independence of irrelevant alternatives",
                 ui.p("If choices follow a Luce / Plackett-Luce model, removing a third item should not change how the remaining items compare. For every pair (i, j) of remaining items the effect E is the mean absolute difference between the share of rankings "
                      "putting i above j in the base composition and in the leave-one-out composition."),
                 ui.div("E = mean over pairs and comparisons of |P_base(i ≻ j) − P_LOO(i ≻ j)|", class_="formula"),
                 ui.p("Because two samples of 20 rankings always differ by chance, the base and leave-one-out rankings are pooled and re-split at random 2,000 times; the reported effect is E minus the average chance E. "
                      "A one-sided 95% upper bound comes from resampling rankings within each composition. Following equivalence-testing logic, IIA is supported to within a tolerance when the bound is below a 10-point margin (a convention).", class_="small"),
                 ui.p("Robustness: Plackett-Luce likelihood-ratio tests with a display-slot effect, with a permutation null and a parametric-bootstrap null.", class_="small")),
            n=2),
        grid(
            card("Test 2 extension: transitivity",
                 ui.p("If A is preferred to B and B to C, A should be preferred to C. Pairwise answers are pooled by pair, ties are excluded, and cyclic triples are counted. The null is a transitive Bradley-Terry model with a position effect, "
                      "fitted to the same data, so cycles are separated from noise and position bias. The violation is reported as a noise-corrected excess over that null, with a one-sided 95% upper bound.")),
            card("Test 3: page features and controlled edits",
                 ui.p("Each page's score is its mean normalized rank over all Test 2 rankings. Associations are tested by permutation, shuffling labels only within the stratum compared. The composition-adjusted gap between page types comes "
                      "from a regression with a fixed effect for each queue composition and an interval clustered by page."),
                 ui.p("For the edits, each edited page is judged against its original in pairs and inside six-page rankings. Effects are measured against a length-matched placebo, with the page as the unit: 95% page-bootstrap intervals and "
                      "sign-flip tests across the 12 pages, Holm-corrected for the three planned edits.", class_="small")),
            n=2),
        card("Limitations and their effect on the conclusions", ui.div(html_table(pd.DataFrame(LIMITS, columns=["Limitation", "Effect on conclusions"])), class_="tbl-wrap")),
        card("Glossary", ui.div(html_table(pd.DataFrame(GLOSSARY, columns=["Term", "Meaning"])), class_="tbl-wrap")),
        callout(ui.tags.b("Responsible research. "), "Only aggregated results are shown in this app. Raw answers and page texts are not republished; the data bundle is shared on request (see the Code page). "
                "The statistic used in the Test 3 \"statistic\" edit is invented stimulus text, not a finding.", kind="info"),
        class_="page-wrap")


# ------------------------------------------------------------------------------------------ Code page
def code_page():
    groups = {}
    for g, f, d in FILES:
        groups.setdefault(g, []).append((f, d))
    tree = ui.div(*[ui.div(ui.div(g, class_="grp"), *[ui.div(ui.tags.a(f, href=f"{REPO_URL}/blob/main/{f}", target="_blank"), ui.span(" · " + d, class_="desc")) for f, d in items]) for g, items in groups.items()], class_="filetree")
    choices = {f: f for _, f, _ in FILES if f.endswith((".py", ".md", ".txt"))}
    return ui.div(
        section("Code and reproduce", "This app is built from the GitHub repository. The pages below read the repository live, so what you see is the code behind the numbers."),
        grid(card("Repository", ui.output_ui("repo_status"), ui.div(ui.tags.a(REPO, href=REPO_URL, target="_blank", class_="btn-gh", style="margin-top:.6rem;display:inline-block"), style="margin-top:.4rem")),
             card("Reproduce every result", ui.p("No API calls and no keys are needed once you have the data bundle."),
                  ui.tags.pre("pip install -r requirements.txt\njupyter nbconvert --to notebook --execute --inplace test1_results.ipynb\njupyter nbconvert --to notebook --execute --inplace test2_results.ipynb\njupyter nbconvert --to notebook --execute --inplace test3_results.ipynb", class_="code"),
                  note="Run from the repository folder. Each notebook runs in well under a minute and uses fixed seeds."),
             card("Data access", ui.p("The result data (about 21 MB) is not stored in the repository. Request access to the restricted bundle via the link in DATA.md, unzip it into the repository folder, then run the notebooks."),
                  ui.p(ui.tags.a("DATA.md", href=f"{REPO_URL}/blob/main/DATA.md", target="_blank"), " lists every file."), note="Please cite the project and do not republish the data without asking the author."), n=3),
        grid(card("What is where", tree, subtitle="grouped by test"),
             card("Read a file from the repository", ui.div(ui.input_select("code_file", "File", choices, selected="prompts.py"), class_="ctrl"), ui.output_ui("code_view"),
                  note="Fetched live from the main branch of the repository (cached for a few minutes)."), n=2),
        card("Rebuild this app's data", ui.p("The app reads compact aggregated tables built from the same notebooks. After unzipping the data bundle in the repository folder:"),
             ui.tags.pre("python shiny_app/build_app_data.py     # writes shiny_app/data/*.parquet\nshiny run shiny_app/app.py", class_="code"),
             note=f"Data in this app was built {bi.get('built', 'n/a')}."),
        callout(ui.tags.b("How to cite. "), "Gillani, M. A. (2026). Measuring What Drives Citation in AI Search Engines. DATA 698 Capstone, supervised by Prof. George Hagstrom. ", ui.tags.a(REPO_URL, href=REPO_URL, target="_blank"), kind="info"),
        class_="page-wrap")


# ------------------------------------------------------------------------------------------ UI
app_ui = ui.page_navbar(
    ui.nav_panel("Overview", overview_page()),
    ui.nav_panel("Data and design", data_page()),
    ui.nav_panel("Test 1 · Stability", test1_page()),
    ui.nav_panel("Test 2 · Consistency", test2_page()),
    ui.nav_panel("Test 3 · Features and edits", test3_page()),
    ui.nav_panel("Methods", methods_page()),
    ui.nav_panel("Code", code_page()),
    title=ui.span("Citation in AI Search", ui.tags.small("DATA 698 capstone")),
    id="main_nav",
    window_title="Measuring What Drives Citation in AI Search Engines",
    navbar_options=ui.navbar_options(bg="#14213d", theme="dark"),
    fluid=True,
    header=ui.head_content(ui.tags.link(rel="icon", href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='7' fill='%2314213d'/><path d='M8 22 L14 14 L18 18 L25 9' stroke='%23e9a23b' stroke-width='3' fill='none' stroke-linecap='round' stroke-linejoin='round'/></svg>"), ui.tags.link(rel="stylesheet", href="style.css"), ui.tags.meta(name="viewport", content="width=device-width, initial-scale=1")),
    footer=ui.div("Mehreen Ali Gillani", ui.tags.br(), "Supervised by Professor George Hagstrom", ui.tags.br(), "DATA 698 Capstone · ", ui.tags.a("Source on GitHub", href=REPO_URL, target="_blank"), class_="footer"),
)


# ------------------------------------------------------------------------------------------ server
def server(input, output, session):
    for _btn, _tab in (("go_data", "Data and design"), ("go_t1", "Test 1 · Stability"), ("go_code", "Code")):
        def _mk(btn=_btn, tab=_tab):
            @reactive.effect
            @reactive.event(input[btn])
            def _():
                ui.update_navset("main_nav", selected=tab)
        _mk()

    # ---- Data page
    @render.ui
    def t1_desc_table():
        L = load("t1_list_sizes")
        runs = load("t1_claude_runs").shape[0]
        rows = []
        for e in ENGINES:
            r = L[(L.engine == e) & (L.source_type == "retrieval")]
            if e == "openai":
                rows.append([ENG_LABEL[e], 115, runs, "n/a (no retrieval signal)", "n/a", "n/a"])
            else:
                nrun = r.groupby(["prompt", "run"]).ngroups
                rows.append([ENG_LABEL[e], 115, runs, f"{nrun} ({nrun / runs:.1%})", f"{r.n_pages.sum() / runs:.1f}", f"{r.n_pages.mean():.1f}"])
        return html_table(pd.DataFrame(rows, columns=["Engine", "Prompts", "Runs", "Runs with ≥1 retrieval URL", "Mean retrieval URLs per run (all runs)", "Mean (runs with retrieval)"]))

    @render.ui
    def t1_topic_counts():
        p = load("t1_prompts")
        t = p.groupby("category").intent.value_counts().unstack(fill_value=0)
        t["Total"] = t.sum(axis=1)
        t = t.reset_index().rename(columns={"category": "Topic"})
        return html_table(t)

    @render.data_frame
    def prompt_grid():
        p = load("t1_prompts").copy()
        if input.pb_cat() != "All":
            p = p[p.category == input.pb_cat()]
        if input.pb_int() != "All":
            p = p[p.intent == input.pb_int()]
        if input.pb_pol() != "All":
            p = p[p.policy == input.pb_pol()]
        p = p.rename(columns={"prompt": "Prompt", "category": "Topic", "intent": "Intent", "policy": "Claude search policy", "n_searched": "Claude searched (runs of 5)", "openai_runs_with_citation": "OpenAI runs with a citation (of 5)"})
        return render.DataGrid(p[["Prompt", "Topic", "Intent", "Claude search policy", "Claude searched (runs of 5)", "OpenAI runs with a citation (of 5)"]], filters=False, height="460px", width="100%")

    @render.ui
    def t2_design_table():
        d = load("t2_design").set_index("task")
        rows = [["Distinct items used", d.loc["long", "items"], d.loc["short", "items"]],
                ["Base compositions (items each)", f"{d.loc['long', 'base']} ({d.loc['long', 'base_size']})", f"{d.loc['short', 'base']} ({d.loc['short', 'base_size']})"],
                ["Leave-one-out variants (items each)", f"{d.loc['long', 'loo']} ({d.loc['long', 'loo_size']})", f"{d.loc['short', 'loo']} ({d.loc['short', 'loo_size']})"],
                ["Compositions", d.loc["long", "compositions"], d.loc["short", "compositions"]],
                ["Rankings per composition and engine", 20, 20],
                ["Rankings (3 engines)", f"{d.loc['long', 'planned']:,} planned, {d.loc['long', 'valid']:,} valid", f"{d.loc['short', 'planned']:,} planned, {d.loc['short', 'valid']:,} valid"]]
        return html_table(pd.DataFrame(rows, columns=["Quantity", "Long pages", "Short descriptions"]))

    @render.ui
    def t2_pair_table():
        d = load("t2_pairdesc").rename(columns={"quantity": "Quantity", "long": "Long pages", "short": "Short descriptions"})
        return html_table(d)

    @render.ui
    def pool_table():
        p = load("t3_pool").pivot_table(index="page_type", columns="tier", values="pages", aggfunc="sum", fill_value=0)
        p = p.reindex(columns=["high", "low", "never_cited"], fill_value=0)
        p["Total"] = p.sum(axis=1)
        p = p.reset_index().rename(columns={"page_type": "Page type", "high": "High tier", "low": "Low tier", "never_cited": "Never cited"})
        return html_table(p)

    # ---- Test 1
    @render_plotly
    def t1_bars():
        return figs.t1_bars(input.t1_metric())

    @render_plotly
    def t1_dist():
        m = input.t1_metric()
        return figs.t1_dist(input.t1_dist_sig(), "jac" if m == "top5" else m)

    @render_plotly
    def t1_topic():
        return figs.t1_topic(input.t1_tm(), input.t1_ts())

    @render_plotly
    def t1_scatter():
        return figs.t1_scatter(input.t1_tm())

    @render.data_frame
    def t1_prompt_grid():
        d = load("t1_prompt_stats")
        w = d.pivot_table(index=["prompt", "category", "intent"], columns="engine", values=["jac_cit", "jac_ret"]).round(3)
        w.columns = [f"{ENG_LABEL[e]} {dict(jac_cit='citation', jac_ret='retrieval')[m]}" for m, e in w.columns]
        w = w.reset_index().rename(columns={"prompt": "Question", "category": "Topic", "intent": "Intent"})
        keep = ["Question", "Topic", "Intent"] + [c for c in w.columns if c.endswith(("citation", "retrieval"))]
        return render.DataGrid(w[keep], filters=True, height="520px", width="100%",
                               styles=[{"cols": [0], "style": {"min-width": "380px", "white-space": "normal"}}, {"cols": [1], "style": {"min-width": "170px"}}, {"cols": list(range(3, len(keep))), "style": {"min-width": "120px", "text-align": "right"}}])

    @render_plotly
    def t1_claude():
        return figs.t1_claude_search()

    @render_plotly
    def t1_policy():
        return figs.t1_policy()

    @render_plotly
    def t1_openai():
        return figs.t1_openai_gap()

    @render_plotly
    def t1_pool():
        return figs.t1_pool()

    @render.ui
    def t1_blowups():
        p = load("t1_pool_size")
        b = p[p.blowup_2x][["prompt", "n_urls", "median"]].rename(columns={"prompt": "Question", "n_urls": "URLs in that run", "median": "Question's median"})
        n = len(p)
        return ui.div(ui.p(f"{len(b)} of {n} Perplexity runs ({len(b) / n:.1%}) returned a pool more than twice the question's median, all on commercial software questions; 110 of 115 questions returned the same number of URLs in all five runs.", class_="small"),
                      html_table(b, num_fmt={"Question's median": "{:.0f}"}))

    @render_plotly
    def t1_sens():
        return figs.t1_sens()

    @render_plotly
    def t1_sizes():
        return figs.t1_sizes()

    @render.ui
    def t1_eq_table():
        e = load("t1_equal_size").copy()
        e["engine"] = e.engine.map(ENG_LABEL)
        e = e.rename(columns={"engine": "Engine", "finding: top-5 overlap": "Finding (top 5)", "citing: top-5 overlap": "Citing (top 5)", "citing, only pairs where both runs cited": "Citing, pairs where both runs cited",
                              "random 5 from found pages": "Chance baseline", "questions (finding)": "Questions (finding)", "questions (citing)": "Questions (citing)", "questions (both cited)": "Questions (both cited)"})
        fm = {c: "{:.3f}" for c in ["Finding (top 5)", "Citing (top 5)", "Citing, pairs where both runs cited", "Chance baseline"]}
        return ui.div(html_table(e, num_fmt=fm), class_="tbl-wrap")

    # ---- Test 2
    @render_plotly
    def t2_rank1():
        return figs.t2_rank1(input.t2_task_a())

    @render_plotly
    def t2_position():
        return figs.t2_position(input.t2_task_a())

    @render_plotly
    def t2_iia():
        t = tuple(input.t2_iia_tasks()) or ("long",)
        return figs.t2_iia(t)

    @render_plotly
    def t2_power():
        return figs.t2_power()

    @render.ui
    def t2_iia_table():
        d = load("t2_iia")
        d = d[d.task.isin(input.t2_iia_tasks() or ("long",))].copy()
        out = pd.DataFrame({"Task": d.task.map(figs.TASK_LABEL), "Engine": d.engine.map(ENG_LABEL), "Effect (pts)": d.E_corr * 100, "95% upper bound (pts)": d.upper95 * 100,
                            "Permutation p": d.perm_p.map(fmt_p), "LRT, permutation p": d.p_LRT_permutation.map(fmt_p), "LRT, bootstrap p": d.p_LRT_bootstrap.map(fmt_p),
                            "Inside 10-pt margin": d.equivalent_at_margin.map(lambda v: "yes" if v else "no")})
        return ui.div(html_table(out, num_fmt={"Effect (pts)": "{:.1f}", "95% upper bound (pts)": "{:.1f}"}), class_="tbl-wrap")

    @render_plotly
    def t2_trans():
        return figs.t2_trans()

    @render_plotly
    def t2_heat():
        return figs.t2_heat(input.t2_h_task(), input.t2_h_eng())

    @render.ui
    def t2_trans_table():
        t = load("t2_transitivity").copy()
        t["Engine"] = t.Engine.replace({"Openai": "OpenAI"})
        t = t[["Task", "Engine", "Non-tie answers per pair", "Cyclic triples (recomputed)", "Null mean", "p cycles", "Violation, pts", "95% upper bound, pts", "LRT p"]]
        t = t.rename(columns={"Cyclic triples (recomputed)": "Cyclic triples", "Null mean": "Expected under null", "Violation, pts": "Violation (pts)", "95% upper bound, pts": "Upper bound (pts)"})
        t["p cycles"] = t["p cycles"].map(fmt_p)
        t["LRT p"] = t["LRT p"].map(fmt_p)
        return ui.div(html_table(t, num_fmt={"Non-tie answers per pair": "{:.1f}", "Expected under null": "{:.2f}", "Violation (pts)": "{:.1f}", "Upper bound (pts)": "{:.1f}"}), class_="tbl-wrap")

    @render.ui
    def t2_cycles_table():
        c = load("t2_cycles").copy()
        for k in ("a_beats_b", "b_beats_c", "c_beats_a"):
            c[k] = c[k].map(lambda v: f"{v:.0%}")
        c = c.rename(columns={"a": "A", "b": "B", "c": "C", "a_beats_b": "A over B", "b_beats_c": "B over C", "c_beats_a": "C over A"})
        return ui.div(html_table(c), class_="tbl-wrap")

    @render_plotly
    def t2_ranks():
        return figs.t2_ranks(input.t2_base())

    @render_plotly
    def t2_worth():
        return figs.t2_worth()

    # ---- Test 3
    @render_plotly
    def t3_strip():
        return figs.t3_strip()

    @render_plotly
    def t3_scatter():
        return figs.t3_scatter(input.t3_feat())

    @render.ui
    def t3_feat_table():
        d = load("t3_features").copy()
        d["p"] = d.p.map(lambda v: ("< 0.001" if v not in ("", None) and float(v) < 0.001 else v) if v not in ("", None) else "")
        d = d.rename(columns={"feature": "Feature", "estimate": "Association with rank score", "test": "Test", "p": "p"})
        return ui.div(html_table(d), class_="tbl-wrap")

    @render_plotly
    def t3_edits():
        sel = tuple(input.t3_eng()) or ("all engines",)
        return figs.t3_edits(sel)

    @render_plotly
    def t3_split():
        return figs.t3_split()

    @render.ui
    def t3_edit_table():
        d = load("t3_edit_effects").copy()
        d["Edit"] = d.edit.map(figs.LAB_EDIT)
        d["Engine"] = d.engine.map(lambda e: "All engines" if e == "all engines" else ENG_LABEL[e])
        d["95% interval"] = [f"{a:.1f} to {b:.1f}" for a, b in zip(d.ci_lo, d.ci_hi)]
        d["Sign-flip p"] = d.p_signflip.map(fmt_p)
        d["Holm p"] = d.p_holm.map(lambda v: "" if pd.isna(v) else fmt_p(v))
        d = d[["Engine", "Edit", "n_pages", "effect_pts", "95% interval", "Sign-flip p", "Holm p"]].rename(columns={"n_pages": "Pages", "effect_pts": "Effect (points)"})
        return ui.div(html_table(d, num_fmt={"Effect (points)": "{:+.1f}"}), class_="tbl-wrap")

    @render_plotly
    def t3_pages():
        eng = tuple(input.t3_pg_eng()) or tuple(ENGINES)
        return figs.t3_pages(input.t3_pg_edit(), eng)

    @render_plotly
    def t3_ties():
        return figs.t3_ties()

    @render_plotly
    def t3_rank():
        return figs.t3_rank()

    @render_plotly
    def t3_rankpages():
        return figs.t3_rankpages()

    @render_plotly
    def t3_checks():
        return figs.t3_checks()

    @render.ui
    def t3_checks_table():
        w = load("t3_checks_gap").rename(columns={"set": "Set", "vendors": "Vendor pages", "listicles": "Listicles", "vendor mean score": "Vendor mean score", "listicle mean score": "Listicle mean score", "gap": "Gap"})
        return html_table(w, num_fmt={"Vendor mean score": "{:.2f}", "Listicle mean score": "{:.2f}", "Gap": "{:+.2f}"})

    # ---- Code page (live GitHub)
    @render.ui
    def repo_status():
        c = latest_commit()
        if not c:
            return ui.div(ui.p("Latest commit could not be read right now. The repository is public on GitHub, branch ", ui.tags.code("main"), ".", class_="small"))
        return ui.div(ui.p(ui.span("Latest commit ", class_="muted"), ui.tags.a(c["sha"], href=c["url"], target="_blank"), f" · {c['date']}", class_="small", style="margin-bottom:.2rem"),
                      ui.p(c["message"], class_="small"))

    @render.ui
    def code_view():
        f = input.code_file()
        txt = repo_file(f)
        if txt is None:
            return ui.div(ui.p("Could not load the file from GitHub just now. ", ui.tags.a("Open it on GitHub", href=f"{REPO_URL}/blob/main/{f}", target="_blank"), class_="small"))
        lines = txt.split("\n")
        shown = "\n".join(lines[:300]) + (f"\n\n... {len(lines) - 300} more lines on GitHub" if len(lines) > 300 else "")
        return ui.div(ui.tags.pre(shown, class_="code"), ui.p(ui.tags.a(f"Open {f} on GitHub", href=f"{REPO_URL}/blob/main/{f}", target="_blank"), f" · {len(lines)} lines", class_="small"))


app = App(app_ui, server, static_assets=APP_DIR / "www")

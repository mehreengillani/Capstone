# Measuring What Drives Citation in AI Search Engines

**Author:** Mehreen Ali Gillani · **Supervisor:** Professor George Hagstrom · DATA 698 Capstone

**Links:** [Prompts](https://github.com/mehreengillani/Capstone/blob/main/prompts.py) · [Data bundle (request access)](https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq) · [DATA.md](DATA.md)

**ShinyApp:** https://0142ja-mehreen-gillani.shinyapps.io/citation_in_ai_search/

How stable are the sources an AI answer engine finds and cites, and what makes a page more likely to be chosen? The project compares three engines (Perplexity, Claude, OpenAI) in three tests.

| Test | Question | Results notebook |
|---|---|---|
| **1. Live-search stability** | Ask the same question five times. Are the pages the engine *finds* (retrieval) steadier than the pages it *cites*? | `test1_results.ipynb` |
| **2. Controlled choices** | Put a fixed set of pages in the prompt. Does removing one page change the order of the others (IIA)? Are pairwise choices consistent (transitivity)? | `test2_results.ipynb` |
| **3. Page features and edits** | Which page features go with a high rank, and which edits (title, recommendation block, statistic) change preference, compared with a length-matched placebo? | `test3_results.ipynb` |

## Get the data first

The result data (about 21 MB of `.csv` / `.json` files, including the Test 1 data `sanity_check.csv`) is not stored in this repo. It is in a [restricted Google Drive folder](https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq): click **Request access** and the author will approve. Download `capstone_data_bundle.zip` and unzip it into this folder (all files at the top level). `docs/` and `docs_trimmed/` (copied web page texts) are not shared; they are only needed to re-collect data with API calls. See [DATA.md](DATA.md).

## Quick start: reproduce every result (no API calls, no keys)

```bash
pip install -r requirements.txt     # pandas numpy scipy matplotlib statsmodels choix jupyter (Python 3.10+)
jupyter nbconvert --to notebook --execute --inplace test1_results.ipynb
jupyter nbconvert --to notebook --execute --inplace test2_results.ipynb
jupyter nbconvert --to notebook --execute --inplace test3_results.ipynb
```

Run from this folder. Each notebook reads only the saved `.csv` / `.json` files listed at its top, recomputes the cheap quantities from the raw runs, and reads the saved outputs of the slow ones (2,000-shuffle permutations, bootstraps, likelihood-ratio tests). Each runs in well under a minute. Random steps use fixed seeds. The notebooks print the corresponding numbers from the report next to their own where they can.

## Reproduce the report (Quarto)

The report is `quarto/report.qmd`. The rendered copies are `quarto/report.pdf` and `quarto/report.html`.

1. Install [Quarto](https://quarto.org) and do the `pip install` and data steps from the Quick start above.
2. Rebuild everything from the data (re-runs the three notebooks in `quarto/_nb/`, then renders HTML, PDF and Word):

   ```bash
   bash quarto/run_report.sh
   ```

3. Or re-render only the text, using the results already saved in the notebooks:

   ```bash
   cd quarto && quarto render report.qmd --to html,typst
   ```

## Headline results (final report)

- **Test 1.** Finding is steadier than citing, also at equal list size (top 5): Perplexity 0.96 vs 0.70; Claude 0.65 vs 0.48; OpenAI shows citations only, 0.23. Claude searched in about 4 of 10 runs, mostly on commercial questions; OpenAI recorded no citation in about 27% of runs.
- **Test 2.** Removing one page shifts the order of the others only slightly (0.5 to 3.3 points, every 95% upper bound below the 10-point margin). Choices are transitive except Perplexity on short product descriptions (violation 7.5 points, upper bound 10.1). Display position matters, differently for each engine.
- **Test 3.** Listicles rank above vendor pages (+0.43 on a 0-1 score). A title that repeats the question's words gains 18 points over a placebo title, a recommendation block 13, an invented statistic 2. In six-page rankings the title edit moves the page up about 1.1 places (12 of 12 pages).

## Folder map

**Notebooks:** `test1_results.ipynb`, `test2_results.ipynb`, `test3_results.ipynb`.

**Shared inputs:** `prompts.py` (115 questions with topic and intent), `docs_trimmed/` (the 400-word page texts the engines saw), `docs/` (fetched pages).

### Test 1 (live search)
| File | Role |
|---|---|
| `data_extract.py` | Collects 115 questions × 5 runs × 3 engines (needs API keys) |
| `claude_search_characterization.py` → `claude_search_characterization.csv` | Re-runs every Claude call with search on to record whether search was invoked |
| `sanity_check.csv` | **The Test 1 data**: one row per page per run (retrieval / citation / answer / none) |
| `test1_sample.json` | Which questions enter the run-pair table |

### Test 2 (controlled queues)
| Step | Files |
|---|---|
| Fetch and trim pages | `fetch_urls.py` |
| Build compositions | `build_compositions.py`, `build_compositions_long_extra.py`, `build_compositions_short.py` → `test2_compositions*.json` |
| Collect rankings (20 per composition and engine) | `collect_test2.py`, `collect_test2_long_extra.py`, `collect_test2_short.py`, `collect_test2_short_extra*.py` → `test2_runs*.csv`, `test2_short_runs*.csv`, merged into `test2_runs_merged20.csv`, `test2_short_runs_merged20.csv` |
| Collect pairwise judgments | `collect_transitivity.py`, `collect_transitivity_extra.py` → `test2_transitivity_runs_*.csv`, merged into `test2_transitivity_runs_merged_{long,short}.csv` |
| IIA analysis | `iia_common.py` (helpers), `iia_pairwise_equiv.py` (effect, noise floor, bound), `iia_lrt.py`, `iia_lrt_perm.py` (Plackett-Luce tests), `iia_power.py`, `iia_calibration.py`, `test2_iia_permutation.py` (first pass), `fit_plackett_luce*.py` |
| Transitivity analysis | `transitivity_pooled.py`, `transitivity_strong_v2.py` |
| Saved results read by the notebook | `test2_iia_*20.csv`, `test2_iia_permutation_results.csv`, `test2_iia_power.csv`, `test2_pl_worths*.csv`, `test2_transitivity_strong_long_merged.csv`, `test2_transitivity_strong_short_remerged.csv` |

### Test 3 (page features and edits)
| Step | Files |
|---|---|
| Features and labels | `t3_features.py`, `t3_perplexity.py`, `t3_relate_worths.py`, `test3_labels_final.csv`, `test3_doc_*.csv`, `test3_page_meta.csv` |
| Build edits | `t3_build_variants.py`, `t3_build_variants_title.py` → `test3_variants*.json` |
| Build six-page queues | `t3_build_queues.py` → `test3_rank_queues.json`, `test3_rank_queues_check.csv` |
| Collect | `t3_collect_pairs.py`, `t3_collect_pairs_title.py`, `t3_collect_rank.py` → `test3_pairs_*.csv`, `test3_pairs_title_*.csv`, `test3_rank_*.csv` |
| Analyse | `t3_analyze_pairs_v2.py`, `t3_analyze_title.py`, `t3_analyze_rank.py` → `test3_title_analysis.txt`, `test3_rank_analysis.txt`, `test3_rank_page_effects.csv` |


## Re-collecting data (optional; needs API keys and costs money)

Install `pip install -r requirements-collect.txt` (API clients, `playwright`, `trafilatura`; then run `playwright install` once). Create a `.env` file (never commit it) with `OPENAI_API_KEY`, `PERPLEXITY_API_KEY`, `CLAUDE_API_KEY`. The collection scripts resume from their output files and have `--dry-run` / `--limit` options (see each file's header). The notebooks do not need any of this.

## Data notes

- Models: Perplexity sonar-pro / sonar, later the Agent API ("fast"); Claude Haiku 4.5; OpenAI GPT-5.6 Luna in Test 1, gpt-4o-mini in Tests 2 and 3. Engine settings differ between tests (see report Section 2), so results are not compared across tests.
- `claude_search_characterization.csv` comes from a separate re-run of Claude; per-run agreement with the original runs is 531 of 575. See Section 2 of `test1_results.ipynb`.
- The statistic in the Test 3 "statistic" edit is invented stimulus text, not a finding.
- `t3_features.py` and `t3_relate_worths.py` contain absolute paths from the environment where they were first run; edit the path at the top before running them.
- CSV files, the data `.json` files and `docs*/` are listed in `.gitignore` on purpose. The data is shared through the restricted Drive bundle (see "Get the data first" above), so the repository holds code and notebooks only.
- `t3_perplexity.py` (text-perplexity feature) also needs `torch` and `transformers`; they are not in `requirements.txt` because they are large and the notebooks do not need them.

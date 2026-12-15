# Measuring What Drives Citation in AI Search Engines: Stability, Consistent Choice, and Page Features

Mehreen Ali Gillani

DATA 698 Capstone Final Report

Supervised by Professor George Hagstrom

## Abstract

AI search engines now answer questions directly and cite only a few sources, so being cited determines whether a page is seen at all. This has given rise to Generative Engine Optimization (GEO), the effort to make content more likely to be cited, but publishers have no reliable way to tell whether it works, because the same question can return different sources on different runs. This report asks where that instability comes from and what drives a page’s chance of being selected. I repeat live searches on Perplexity, Claude, and OpenAI, then hold the candidate pages fixed and edit them one feature at a time. Retrieved pages are more repeatable than cited pages, so much of the variation arises at the selection stage. Once candidates are fixed, the engines’ rankings largely follow two basic rules of consistent choice (independence of irrelevant alternatives and transitivity), with small departures and one clear exception. A title that echoes the question or a short recommendation raises a page’s standing, while an added statistic does little. These findings can help publishers and marketers focus their GEO efforts and help researchers measure citation through repeated, controlled tests rather than single snapshots. Because the edits were tested on supplied text for a single topic, their effect in live search remains to be shown.

## 1. Introduction

AI search engines such as ChatGPT, Perplexity, and Claude now answer questions directly and cite only a few sources, so being cited has become a major route by which a page reaches readers. This has created Generative Engine Optimization (GEO), the effort to make content more likely to be cited (Aggarwal et al., 2024). Unlike search engine optimization, however, GEO has no search console to report how often a page is shown. How repeatable, then, is citation? The same prompt can return different sources on each run, and Schulte et al. (2026) show that single measurements are unreliable and argue for repeated ones. This establishes the instability but not where it comes from.

Where does the instability enter? An engine first retrieves candidate pages and then selects and cites some of them. C-SEO Bench (Puerto et al., 2025) finds that most content-level techniques are ineffective and that a page’s position in conventional search dominates, and a recent survey concludes that optimization helps mainly after retrieval (Martinez, 2026). Feature-level analyses ask which properties of a page are associated with being retrieved or preferred (Chen et al., 2026; Wang et al., 2025), and ranking-manipulation studies show that a model’s ordering of candidates can shift for reasons beyond content quality, such as strategically inserted text (Kumar & Lakkaraju, 2024; Pfrommer et al., 2024). Separating the two stages therefore requires comparing live search with a setting in which the candidates are fixed.

Once pages are retrieved, how does the model choose among them, and is that choice consistent? Choice theory makes the notion of consistency precise. Independence of irrelevant alternatives (IIA) holds that preference between two options should not change when a third is added or removed; transitivity holds that preferring A to B and B to C implies preferring A to C. Language models are known to violate both to varying degrees (Zhao et al., 2024; Upadhyay, 2026), and Benson, Kumar, and Tomkins (2016) provide a framework for testing IIA in choice data, but the tests on language models used short items and open-weight or earlier models. Whether commercial answer engines choose consistently among longer web documents has, to my knowledge, not been tested. These threads motivate three tests. I measure how much retrieved and cited sources change across repeated runs (Test 1); I fix the candidates and test whether the engines’ rankings behave like those of a consistent chooser (Test 2); and I ask which page features are associated with a high rank and whether editing one changes it (Test 3). Tests 2 and 3 measure relevance judgments rather than citations; Test 1 is the only test of live citation behavior.

I find that retrieved pages are more repeatable than cited pages, suggesting that much of the instability arises at the selection stage; that once candidates are fixed, engines rank them largely consistently, with small departures from consistent choice and one clear exception, Perplexity’s pairwise preferences on short product descriptions; and that a title echoing the question or a short recommendation raises a page’s standing, while an added statistic does little. These results give publishers a more careful basis for GEO and give researchers a method for measuring citation: repeat each query many times and hold the candidate pages fixed to isolate the choice, rather than relying on a single snapshot.

## 2. Data

This study collects data in three connected steps, one for each of the three tests in the Introduction (Figure 1). Test 1 measures live citation behavior: I sent 115 prompts to three engines (Perplexity, Claude, and OpenAI), each prompt to each engine five times, giving 1,725 runs. The prompts are everyday questions on ten topics, plus paraphrases, brand comparisons, and contested questions (Section 2.1). Because an engine can return different sources each time it is asked, I repeated each prompt five times so that variation is measured rather than assumed.

Tests 2 and 3 remove search so that the choice among pages can be studied in isolation. The pages that Test 1 surfaced for one question, “What are the best CRM software in 2026?”, form a pool of 44 web pages (the pages retrieved or cited across the 15 runs of that prompt, which I fetched and trimmed to about 400 words, the first and last 200, so that items are comparable in length, and four short pages were dropped); a second, short task uses nine CRM products, each with a short description. In Test 2, sets of these items were placed directly in the prompt and ranked by each engine, with one item removed at a time and each set ranked 20 times, to test IIA and transitivity directly. In Test 3, twelve of the 44 pages were edited one feature at a time (a title that echoes the question, a recommendation block, and an added statistic), and each edited page was compared with its original alongside length-matched placebo edits, both in pairs and in six-page rankings. Every response was stored on receipt and parsed offline, so that analyses can be rerun without new API calls. Code and prompt templates are in the project repository (https://github.com/mehreengillani/Capstone); the collected data are available on request via the link in its README; and the full prompt lists and templates appear in Appendices A to C.

**Figure 1.** Overview of the data pipelines. Test 1 collects live-search responses and compares repeated runs. Test 2 places a fixed set of items in the prompt, collects rankings and pairwise judgments, and applies the IIA and transitivity tests. Test 3 places edited versions of 12 of the 44 pages in the prompt and judges them against the originals, in pairs and in six-page rankings.

### 2.1 Live-search citation data (Test 1)

The 115 prompts form 13 sets: ten topics of ten prompts each (CRM and business software, health, tech, finance, travel, food and cooking, home and DIY, fitness and wellness, education and learning, career and jobs), plus five paraphrases of one question, five brand comparisons, and five controversial questions. A heuristic labels a prompt commercial if it starts with “best” or “which” or contains “vs” (54 prompts) and informational otherwise (61). All prompts are listed in Appendix A and in [prompts.py](https://github.com/mehreengillani/Capstone/blob/main/prompts.py) in the repository. The engines and their settings are in Table 1, and the collection file holds 16,757 rows (retrieval URLs, citation URLs, answer text, and run metadata).

Two signals are recorded per run where the engine exposes them: retrieval, the URLs the search step surfaced, and citation, the subset the final answer references. For Claude, retrieval comes from the web-search tool results and citation from the citation fields of the answer. For Perplexity, retrieval comes from the reasoning-phase search results and citation from the entries marked by inline \[n\] references in the answer (the full reference pool the API returns is larger than what the answer cites). OpenAI exposes only final citation annotations, so it has no retrieval signal.

**Table 1.** Engines and configurations. Test 2 used chat-completion calls with documents supplied in the prompt. Sampling parameters were left at provider defaults in both tests; output limits were set only where noted.

| **Engine** | **Test 1 (live search)** | **Test 2 (controlled documents)** |
| --- | --- | --- |
| Perplexity | sonar-pro, Search API, pro search; reasoning-phase retrieval exposed | sonar, chat completions (first five repeats); Agent API, effort “fast” (later repeats, after Sonar was retired); no search-disabling parameter set |
| Claude | claude-haiku-4-5, Messages API, web\_search tool (max 3 uses) | claude-haiku-4-5, Messages API, no tools; max\_tokens 1,024 (rankings), 50 (pairs) |
| OpenAI | GPT-5.6 Luna, Responses API, web\_search tool | gpt-4o-mini, chat completions; max\_tokens 1,024 (rankings), 50 (pairs) |

**Table 2.** Descriptive statistics of the Test 1 data. Counts are computed from the extraction file; retrieval URLs are not filtered.

| **Engine** | **Prompts** | **Runs** | **Runs with ≥1 retrieval URL** | **Mean retrieval URLs per run (runs with retrieval)** |
| --- | --- | --- | --- | --- |
| Perplexity | 115 | 575 | 575 (100%) | 10.5 |
| Claude | 115 | 575 | 229 (39.8%) | 9.1 |
| OpenAI | 115 | 575 | n/a (no retrieval signal) | n/a |

### 2.2 Controlled document-queue data (Test 2)

The three tests use different parts of the 44-page pool (Table 3). Test 2 ranks 26 of the pages, and Test 3 relates page features to their rank and edits 12 pages, 5 of the 26 and 7 of the other 18.

**Table 3.** Which pages are used where. All pages come from the 44-page pool of the long-item task (described below).

| **Use** | **Pages** | **Which pages** |
| --- | --- | --- |
| Pool (fetched, trimmed, labeled) | 44 | Pages surfaced by the Test 1 query “What are the best CRM software in 2026?”: 28 listicles and 16 vendor pages |
| Test 2 rankings (IIA) | 26 | 15 pages in bases C1 to C3 plus 11 more in C4 to C6 |
| Test 2 long pairwise task (transitivity) | 15 | The pages of C1 to C3 |
| Test 3 page features and rank score | 26 | The 26 ranked pages: 18 listicles and 8 vendor pages |
| Test 3 edits (pairs and six-page rankings) | 12 | 5 of the 26 ranked pages and 7 of the other 18: 6 listicles and 6 vendor pages |

Every composition was ranked 20 times by each engine. Perplexity’s Sonar endpoint was retired partway through collection, so its later repeats used the Agent API (effort “fast”); on the short task, the first-shown item was ranked first in about 30% of Perplexity rankings both before and after the switch. Table 4 summarizes the data.

**Long-item task.** I fetched 48 of the pages that Test 1 surfaced for the CRM question and trimmed each to about 400 words (the first and last 200 words). Four pages under 300 words were dropped, leaving 44 pages of 388 to 481 words. Pages were tiered by their Test 1 citation counts: 3 high (four or more citations), 11 low (one to three), and 30 never cited. Each base composition has six pages (two of each tier) and six leave-one-out variants, so a base contributes seven compositions. There are six bases: C1 to C3 use 15 pages, and C4 to C6 are built the same way from 11 further pages, drawn at random with a fixed seed. Only three high-tier pages exist, so each appears in four of the six bases, and C6 reuses one low-tier page because only five unused ones remained. In total, 42 compositions use 26 distinct pages. Each composition was ranked 20 times by each engine (2,520 rankings) as a forced full ranking with a one-sentence reason per item, in a freshly shuffled display order with the seed stored. Two Perplexity responses did not parse and were excluded.

**Short-item task.** The same design was repeated with nine CRM products (three bases of six, 21 compositions), each described in one to two sentences of 15 to 19 words. A first attempt with bare product names failed because Claude declined to rank items it had no content for. Each composition was ranked 20 times by each engine, giving 1,260 rankings, all of which parsed.

**Table 4.** Descriptive statistics of the Test 2 ranking data.

| **Quantity** | **Long task** | **Short task** |
| --- | --- | --- |
| Item content | Web page, trimmed to about 400 words (388 to 481) | Product name + description (15–19 words) |
| Item pool / distinct items used | 44 / 26 | 9 / 9 |
| Item tiers in the pool | 3 high, 11 low, 30 never-cited | tier label stored per product |
| Base compositions (items each) | 6 (6) | 3 (6) |
| Leave-one-out variants (items each) | 36 (5) | 18 (5) |
| Compositions | 42 | 21 |
| Runs per composition and engine | 20 | 20 |
| Rankings (3 engines) | 2,520 (2,518 valid) | 1,260 (all valid) |
| Display order | reshuffled each run; seed stored | reshuffled each run; seed stored |

**Pairwise (transitivity) data.** Each engine was also asked, for pairs of items, “which of these two is more suitable?”, with a random display order and a TIE option (Appendix B). The prompt shows only the two items, so a pair gets the same wording whatever composition it came from. The long task covers 45 of the 105 possible pairs among the 15 pages of C1 to C3 (pairs were not asked for C4 to C6), and the short task covers all 36 pairs. Because a single answer is noisy and leans toward one display position, each pair was asked 15 times (15 to 20 on the short task) with balanced order (Table 5).

**Table 5.** Descriptive statistics of the pairwise data. An asterisk marks a share of first-shown choices that differs from 50% by an exact binomial test (p < 0.001); Perplexity on short descriptions is borderline (p = 0.051).

| **Quantity** | **Long task** | **Short task** |
| --- | --- | --- |
| Distinct pairs per engine | 45 | 36 |
| Repeats per pair | 15 | 15 to 20 |
| Calls per engine (all engines) | 675 (2,025) | 585 (1,755) |
| TIE rate: Claude / OpenAI / Perplexity | 0.0% / 0.1% / 0.9% | 32.6% / 33.2% / 4.8% |
| Chose the first-shown item: Claude / OpenAI / Perplexity | 48.6% / 43.3%\* / 40.2%\* | 49.0% / 31.7%\* / 54.2% |

### 2.3 Page features and controlled edits (Test 3)

Test 3 uses the 44 long-task pages and the same query. To ask which features go with a high rank, I use the 26 pages that appeared in Test 2 queues, each scored by its mean normalized rank over all of its Test 2 rankings (1 means ranked first, 0 ranked last). To ask whether a feature changes the rank, I edited 12 pages (six vendor pages and six listicles, of which three already name top picks) and had the engines judge each edited page against its original, in pairs and inside six-page rankings. The engines saw only the trimmed page text, with the Test 2 prompts and settings (Table 1; Perplexity again used the Agent API), and were told not to use outside information. They were asked which page is more relevant or suitable for the question, so their answers are relevance judgments, not citations. The edit texts are in Appendix C, and the data come to 11,880 calls (Table 6).

**Table 6.** Descriptive statistics of the Test 3 data.

| **Quantity** | **Value** |
| --- | --- |
| Pages: pool / ranked in Test 2 / edited | 44 / 26 / 12 |
| Page type, pool (listicle / vendor) | 28 / 16 |
| Page type, 26 ranked pages (listicle / vendor) | 18 / 8 |
| Page type, 12 edited pages (listicle / vendor) | 6 / 6 (three of the six listicles already name top picks) |
| Test 1 citation tier, 26 ranked pages (high / low / never cited) | 3 / 11 / 12 |
| Words per page (trimmed text), mean | about 405 |
| Versions of each edited page | 7 (identical copy, 3 edits, 3 placebos), plus 2 title-split versions |
| Pairwise calls: 12 pages × 7 versions × 30 repeats × 3 engines | 7,560 |
| Title-split calls: 12 pages × 2 versions × 30 repeats × 3 engines | 2,160 |
| Six-page rankings: 24 queues × 3 versions × 10 repeats × 3 engines | 2,160 (one failed Perplexity call was repeated) |
| All calls | 11,880, each with a parsed answer |

## 3. Methods

Each subsection states the question or assumption, the statistic that answers it, and how chance is handled. Test 1 is a measurement rather than a test, so it is described as a procedure.

### 3.1 Test 1: cross-run stability

If the same prompt is asked five times, how much do the returned URL lists agree? Each prompt and engine gives ten pairs of runs, and I score each pair in two ways. Jaccard similarity ignores order: the URLs that both runs return divided by the URLs that either returns, so 1 means the same set and 0 means no overlap. URLs are normalized first (lower case, scheme and “www.” removed, trailing slash dropped), and the score is undefined when both runs return nothing. Rank-biased overlap (RBO; Webber et al., 2010) rewards agreement near the top of the list: at each depth d it takes the share of the top d URLs that the lists have in common (A\_d) and averages these shares with weights that shrink by the factor p at each step down,

RBO\_p(S, T) = Σ\_{d=1..k} (1−p) p^(d−1) A\_d / Σ\_{d=1..k} (1−p) p^(d−1),   where A\_d = |S\_{1:d} ∩ T\_{1:d}| / d and k = min(|S|, |T|).

where k is the length of the shorter list, so a longer list is not penalized. I use p = 0.9, which puts most of the weight on the first few positions, and report p = 0.5 and p = 0.98 as checks. The only large length differences are the decomposition runs of Section 4.1, which change the averages by at most 0.001. The ten pair scores of a prompt share five runs and are not independent, so I average them within each prompt and use the prompt as the unit of inference. For Claude, which sometimes skips its search tool, a pair is dropped when either run has neither retrieval nor citation, for prompts that mix searching and non-searching runs (425 Claude pairs remain).

Three checks guard against artifacts. **List length.** Perplexity returns longer lists than Claude, so I compare the two engines on the same 49 prompts (those for which Claude has at least one usable pair of searching runs) and keep only the top ten URLs of each Perplexity list. **Selection.** If citation is a selection from retrieval, every cited URL should appear in the retrieval list of the same run, so I test this for every cited URL. **Decomposition.** Perplexity sometimes splits a question into sub-searches and returns a much larger pool of URLs. I call such a run a decomposition event when its pool is more than twice the prompt’s median pool size across its five runs (1.5 times as a sensitivity check).

### 3.2 Test 2: independence of irrelevant alternatives

**Assumption.** If an engine’s choices follow a Luce/Plackett-Luce model (Luce, 1959; Plackett, 1975), the odds of item i over item j do not depend on which other items are present, so removing a third item should leave them unchanged. The test asks whether the rankings of the remaining items in a base composition and in its leave-one-out variants differ by more than sampling noise would produce.

**Effect size and permutation test (primary).** A base composition and one of its leave-one-out variants contain the same remaining items, so under IIA the engine should rank them the same way in both. For each pair (i, j) of remaining items I take the share of rankings that put i above j in the base and in the variant, and the absolute difference of the two shares. The effect E is the mean of these differences over all pairs and comparisons of an engine (3 bases × 6 removals in the short task, 6 × 6 in the long task), in probability points; 0 means no shift. E is never exactly zero, because two samples of 20 rankings differ by chance. To measure that chance level, I pool the rankings of a comparison, split them at random into two groups of the original sizes and recompute E, repeating this 2,000 times. The p-value is (count + 1) / (2,000 + 1), where count is the number of random splits with an E at least as large as the observed one (Phipson & Smyth, 2010), and the noise-corrected effect is the observed E minus the mean E of the splits. A one-sided 95% upper bound, from resampling the rankings within each composition 1,000 times (Efron & Tibshirani, 1993), shows how large a shift the data can rule out; it is conservative because the resampling adds noise of its own. Following equivalence testing (Lakens, 2017), I call IIA supported to within a tolerance when the upper bound is below 10 probability points. The margin is my convention, and Table 8 gives the bounds so that readers can apply another.

**Plackett-Luce likelihood-ratio tests (robustness).** Display position affects the rankings (Section 4.2), so a second test models it. The Plackett-Luce model gives each item a worth, and an item with a larger worth is ranked higher more often; I add an effect of the display slot, reconstructed from the stored shuffle seeds. For each base composition I fit two versions by maximum likelihood: a shared model with one set of worths for the base and its six leave-one-out compositions, which is what IIA says, and a separate model with its own worths for each composition and shared slot effects. The statistic S is the difference in penalized negative log-likelihood between the two fits, summed over bases (ridge penalties of 0.05 on worths and 0.5 on slot effects keep the fit stable when rankings are nearly deterministic). A large S means that separate worths fit much better, which is evidence against IIA. Because the models are penalized and the samples small, I do not use the chi-squared approximation (Wilks, 1938) and obtain the null distribution of S in two ways. A parametric bootstrap simulates rankings from the fitted shared model on the observed display orders (200 simulations for the short task, 100 for the long task); it assumes the model fits, so with many rankings it can flag small misfit as a violation. A model-free permutation null re-splits the pooled rankings of each comparison, as above (150 and 100 permutations).

**Calibration and power.** In a simulation, the shared worths of a base were shifted in every leave-one-out composition by a random amount with standard deviation d on the log-worth scale (iia\_power.py), and the critical value of S was taken from its own distribution at d = 0, so the false-alarm rate is 5% by construction. With 20 rankings per composition and six removals, the test detects d = 0.5 in 87% of simulated data sets, d = 0.25 in 37%, and d = 0.75 or more in all of them. No simulation checks the false-alarm rate of the effect-size test or the coverage of its bound (Table 14).

**First version of the test.** The first analysis, on five rankings per composition, fitted the model on the adjacent pairs of each ranking only, used the mean squared change in log-worth ratios as its statistic, and permuted five-versus-five splits (seed 42). It suggested a weak signal for OpenAI on both tasks (p = 0.025 and 0.031), but on simulated data that obey IIA by construction it rejected at the 5% level in about one in ten data sets, so its p-values were optimistic. Its code stays in the repository, and all results below come from the tests above. Six task-by-engine cells are tested, so the Bonferroni threshold is 0.05/6 ≈ 0.008.

### 3.3 Test 2 extension: transitivity

**Assumption.** A consistent chooser’s pairwise preferences contain no cycle: if A is preferred to B and B to C, then A is preferred to C. A cycle (A ≻ B ≻ C ≻ A) is a violation. This check does not depend on the ranking model.

**Why pairs are pooled.** The pair prompt shows only two items, so the composition cannot affect the answer, and the compositions of a task re-ask the same 45 (long) or 36 (short) distinct pairs (Table 5). Counting cycles per composition would treat overlapping draws of the same noisy answers as independent tests, so I pool the answers by pair.

**Statistics.** For each engine and task I drop TIE responses and pool the rest for each unordered pair across compositions, which gives the share p(i, j) of answers that prefer i to j. A pair with no non-tie answer is undecided, and triples that contain one are skipped. A triple is cyclic when, for some ordering (x, y, z), p(x, y) > 0.5, p(y, z) > 0.5 and p(x, z) < 0.5. Because small cycles can come from noise, I also measure how far a chooser departs from moderate stochastic transitivity, which requires p(x, z) ≥ min(p(x, y), p(y, z)) for every chain x ≻ y ≻ z. The violation of a chain is max(0, min(p(x, y), p(y, z)) − p(x, z)), and the statistic M is its mean over chains, in probability points. Finally, a likelihood-ratio statistic compares a transitive Bradley–Terry model (item worths and a slot-position term) with a saturated model that has a free preference for every pair and the same position term.

**Null and equivalence.** Noise and position bias can create cycles without any intransitivity, so each statistic is compared with its distribution under the fitted transitive model. For each engine and task I fit the Bradley–Terry model with a position term by penalized logistic regression (L-BFGS-B; ridge penalty 0.01 on the worths), P(i beats j) = logistic(θᵢ − θⱼ + γ s), where s is +1 if i was shown first and −1 otherwise. I simulate 500 data sets with the same pairs, repeats and presentation slots, apply the same pooling and counting, and report p = (count + 1) / (500 + 1). The noise-corrected violation is M minus its null mean, with a one-sided 95% upper bound from a bootstrap of the responses within each pair (500 resamples) and the same 10-point margin as for IIA. Because the null is fitted to the same data, the p-values are approximate. The share of non-tie answers choosing slot A is tested against 0.5 with an exact binomial test. Ties are excluded from the graph, so tie rates matter, and Table 5 shows that they differ sharply by engine on short items.

### 3.4 Test 3: page features and controlled edits

**Features and labels.** Which page features go with a high rank? For each of the 44 pages I recorded the word count of the trimmed text, whether it contains a statistic (a pattern match for percentages and numeric claims), the perplexity of its first 400 words under GPT-2 small, the page type (listicle or vendor page; guides were merged into listicles), and whether the text answers directly, meaning that it contains an explicit “best for” or top-pick statement that names a product. The last two are judgments, and two labelers labeled each page independently as a listicle or a vendor page from the trimmed text that the engines saw; the final labels are stored with the data (test3\_labels\_final.csv). Associations with the Test 2 rank score are tested by permutation, shuffling labels within the stratum being compared (for answers-directly, within listicles, so that page type cannot enter the test). The composition-adjusted gap between page types comes from a regression with a fixed effect for each queue composition and an interval clustered by page. Because 18 of the 26 ranked pages are listicles and 8 are vendor pages, I check in five ways that the gap is not an artifact of the unequal numbers (Test 3 notebook, Section 2b): comparing the two types only within the same six-page set; drawing random subsets with equal numbers of each type; dropping each vendor page in turn; comparing only pages of the same Test 1 citation tier; and checking every engine and set with a stratified exact test that permutes labels only within sets.

**Controlled edits, in pairs.** Does adding a feature raise preference beyond what adding words does? Each of the 12 pages has seven versions: an identical copy of the original, which should draw only ties, and three edits, each paired with a placebo of the same length that carries no information about the question. The edits are a title added at the top (8 words), a recommendation block at the end (14 words) and a statistic sentence at the end (20 words); the texts are in Appendix C, and the statistic is invented stimulus text, not a finding. An engine judges the original against one version with the Test 2 pairwise prompt (Appendix B), 30 times per page, version and engine, with the version shown first on even repeats and second on odd repeats (12 × 7 × 30 × 3 = 7,560 calls). A tie counts as half a preference. The effect of an edit is the share of judgments that prefer the edited version minus the share that prefer its placebo version, in percentage points.

**Title split.** To see which part of the title matters, two further 8-word titles were run the same way against the same placebo (12 × 2 × 30 × 3 = 2,160 calls): one that repeats the question’s words without ranking language (“Best CRM Software in 2026: A Practical Overview”) and one with ranking-style framing and none of the question’s words (“Top Picks Compared: Ranked Choices for Sales Teams”).

**Six-page rankings.** Pairwise judgments need not carry over to rankings, so I repeat the test in the Test 2 setting. For each of the 12 pages I built two queues of six: the page plus five companions drawn at random with a fixed seed from the other 43 pages, with three listicles and three vendor pages in each queue and no two pages from the same domain. Only the target page is edited. Each queue was ranked in three versions (the original, the title with the question’s words, and the placebo title) 10 times per engine with the Test 2 ranking prompt and parser (24 × 3 × 10 × 3 = 2,160 rankings). The display order depends only on the queue and the repeat, so the three versions share an order and each repeat gives a paired comparison. The outcome is the rank score (6 − rank) / 5, so one place equals 0.2.

**Inference.** The unit of analysis is the page: calls on the same page are averaged first, and the three engines are then averaged with equal weight. The engines see the same pages and are not independent replications, so per-engine results are descriptive. Intervals are page bootstraps (5,000 resamples), and p-values are exact sign-flip tests over all 4,096 sign patterns of the 12 page effects, so the smallest attainable p is about 0.0005. The three pairwise edits are the primary tests, corrected with Holm’s method; the title split has two primary comparisons (Holm over two) and the ranking check has one (query title against placebo), which needs no correction. An earlier design with 8 pages and 9 tests could not have reached significance after correction, so I used 12 pages and three planned tests. As in Test 2, a margin separates “no practical effect” from an effect: ±10 percentage points for pairs and ±0.10 in rank score (half a place) for rankings. Both are conventions.

### 3.5 Reproducibility

Data collection comprised 1,725 live-search runs for Test 1, 3,780 ranking calls and 3,780 pairwise calls for Test 2, and 11,880 calls for Test 3 (7,560 and 2,160 pairwise calls and 2,160 six-page rankings), all of which parsed. Display-order seeds, A/B orders, page choices and queue compositions are fixed or stored with the responses, so every run can be replayed; the earliest Test 2 collection derived its seeds from a Python hash and can be replayed only from the stored values, and later collection uses stable seeds (a CRC32 hash of composition and run). Collection scripts resume where they stopped, and the analysis scripts read only the stored files and set fixed random seeds. The README in the repository lists every script with its inputs and outputs, and the three results notebooks recompute all tables and figures from the stored data.

### 3.6 Responsible research notes

**Models and settings.** The engines, model versions and output limits are in Table 1, and sampling parameters were left at the providers’ defaults. In Tests 2 and 3 the documents are supplied in the prompt and the engine returns a ranking or a one-word choice (Appendix B). No model was trained or fine-tuned.

**Compute and cost.** All work used provider APIs, with no GPU training: 21,165 calls in all (Section 3.5), plus a re-run of 575 Claude calls to record whether search was used. Total API spend was about $64 (Claude about $28, Perplexity $24, OpenAI $12), read from each provider’s billing pages; the Claude figure is the credits bought ($30 before tax) minus the remaining balance ($2).

**Software.** Analyses use Python with pandas, numpy, scipy, matplotlib, statsmodels and choix. Pages were fetched with trafilatura and Playwright, and the perplexity feature uses GPT-2 small through the transformers library. The package lists are in the repository (requirements.txt and requirements-collect.txt).

**Data, licenses and privacy.** The 44 pages are public web pages that were fetched for research analysis and trimmed to about 400 words. The prompts are generic questions that I wrote, and no user data were collected. The page texts are not published in the repository. They were used only for this analysis.

**Release.** The code, the prompts and the three results notebooks are public in the project repository. The collected data are shared on request through a restricted folder, because they contain engine outputs and edited page texts.

**Use of AI assistants.** I used Claude (Anthropic) as a coding and writing assistant. The results come from the stored analysis scripts and notebooks.

## 4. Results

### 4.1 Test 1: stability of retrieval and citation

**Table 7.** Cross-run stability (mean over run-pairs; prompt-level means in parentheses where reported). Retrieval pairs: Perplexity 1,150, Claude 424 (Jaccard) or 414 (RBO). Citation pairs: Perplexity 1,150, Claude 424 or 414, OpenAI 878 or 810; the OpenAI figures cover 92 of 115 prompts.

| **Engine** | **Retrieval Jaccard** | **Retrieval RBO** | **Citation Jaccard** | **Citation RBO** |
| --- | --- | --- | --- | --- |
| Perplexity | 0.954 (0.954) | 0.966 | 0.750 (0.750) | 0.807 |
| Claude | 0.700 (0.663) | 0.751 | 0.517 (0.490) | 0.565 |
| OpenAI | n/a | n/a | 0.243 (0.232) | 0.373 |

**Figure 2.** Mean cross-run similarity by engine and signal. OpenAI exposes no retrieval signal. Per-pair distributions are in the Test 1 notebook.

**Retrieval is more repeatable than citation.** For both engines that expose both signals, citation is less stable than retrieval (Perplexity RBO from 0.966 to 0.807, Claude from 0.751 to 0.565), and the ordering Perplexity > Claude > OpenAI holds for Jaccard and RBO at both pair and prompt level. The RBO persistence parameter barely matters: across p = 0.5, 0.9 and 0.98 the largest change in a mean is 0.022 (Claude citation) and 0.015 (OpenAI citation), against at most 0.004 elsewhere. Every cited URL was also in the same run’s retrieval set (0 exceptions in 800 Perplexity and Claude runs), so citation behaves as a selection from the retrieved pool.

**Perplexity’s retrieval is close to deterministic, and its one anomaly has an identified cause.** Median retrieval RBO is 1.000, and 110 of 115 prompts (95.7%) returned the same number of URLs in all five runs. The exception is the CRM/Business Software category, with mean Jaccard 0.524 against 0.98 or higher in every other category. In some runs Perplexity splits a commercial query into sub-searches (for example “best CRM” and “CRM pricing”) and returns a pool three to four times larger (45 URLs against 15 for “What are the best CRM software in 2026?”). Four of 575 runs (0.7%) meet the 2× criterion, all on three commercial-software prompts; the 1.5× criterion adds one run and no new prompts.

**Claude’s retrieval is less stable, in a bimodal way, and the gap is not a pool-size artifact.** Claude’s pair-level retrieval RBO has a median of 0.990 but a mean of 0.751, in two clusters near 1.0 and near 0.0. On the 49 prompts with valid Claude retrieval pairs, Perplexity scores 0.927 (0.928 capped at ten URLs) against Claude’s 0.663. Whether Claude searches at all is largely a property of the prompt: 58 prompts never triggered search, 36 always did and 21 were mixed. Commercial prompts triggered search in 44 of 54 cases and informational prompts in 13 of 61 (χ² = 39.1, p ≈ 4 × 10⁻¹⁰, Cramér’s V = 0.58), and a binomial over-dispersion test rejects a single per-run search probability.

**OpenAI cites least stably, and often records no citation.** For 23 of 115 prompts (20%) no citation was recorded in any of the five runs. The collection script logs citation annotations but not whether the search tool was invoked, so this reads as “zero citations recorded” and cannot separate “did not search” from “searched and cited nothing.” On the remaining prompts OpenAI’s citation Jaccard is 0.243 and RBO 0.373.

### 4.2 Test 2: independence of irrelevant alternatives

Table 8 gives the IIA results with 20 rankings per composition. **All three engines show a statistically detectable but small shift** in at least one task, and in no cell does the shift approach the 10-point margin.

**Table 8.** IIA results. Effect: noise-corrected mean shift in the probability that one remaining item is ranked above another when one other item is removed, in percentage points, with its one-sided 95% upper bound in parentheses; p: permutation p-value of the model-free test (2,000 permutations, uncorrected). Last two columns: Plackett-Luce likelihood-ratio tests with a display-slot effect, with a permutation null and a parametric-bootstrap null; † is the smallest attainable p-value for the number of permutations or simulations used.

| **Task** | **Engine** | **Effect (95% upper bound)** | **p** | **LRT, permutation p** | **LRT, bootstrap p** |
| --- | --- | --- | --- | --- | --- |
| Long | Claude | 0.9 (3.3) | 0.006 | 0.010† | 0.010† |
| Long | OpenAI | 0.5 (3.5) | 0.063 | 0.030 | 0.010† |
| Long | Perplexity | 0.6 (3.2) | 0.030 | 0.020 | 0.010† |
| Short | Claude | 3.3 (5.1) | <0.001 | 0.007† | 0.005† |
| Short | OpenAI | 1.5 (4.5) | 0.004 | 0.007† | 0.005† |
| Short | Perplexity | 0.8 (3.2) | 0.036 | 0.185 | 0.005† |

Four points stand out. First, the model-free test passes the Bonferroni threshold for six cells (0.008) for Claude on both tasks and for OpenAI on short descriptions; the other three cells do not. Second, and more important, the shifts are small: the noise-corrected effect is between 0.5 and 3.3 points in every cell, the largest upper bound is 5.1 points, and every upper bound is below the 10-point margin (Figure 3). A detectable violation of IIA is therefore not a large one; removing an irrelevant item changes the probability that one remaining item outranks another by a few points at most. Third, the engines differ. Claude’s shift is the largest and appears in nearly every base (the bootstrap likelihood-ratio test is significant in five of six long bases and two of three short bases), whereas the long-task signal for OpenAI and Perplexity sits in a single base, C6, the base that reuses a low-tier page (for the other five bases, p ≥ 0.29 for OpenAI and p ≥ 0.06 for Perplexity). Fourth, the two likelihood-ratio nulls disagree for Perplexity on short descriptions (permutation p = 0.19, bootstrap p = 0.005). The bootstrap null assumes the Plackett-Luce model fits each composition exactly and can flag slight misfit as a violation with 20 rankings per composition, so I give the model-free results more weight.

**Figure 3.** Noise-corrected shift in the probability that one remaining item is ranked above another when one other item is removed (dot), with the one-sided 95% upper bound (whisker). The dashed line is the 10-point margin used for equivalence.

**What changed from the first version.** The weak OpenAI signal in the first version of the test (p = 0.025 and 0.031 with five rankings per composition) was not specific to OpenAI: with four times the data, every engine shows a small shift, and OpenAI’s is among the smallest on long documents and smaller than Claude’s on both tasks.

Two properties of the data also matter. First, the engines express clear but different content preferences even in the long task. In the 120 six-item base rankings per engine (6 bases × 20), the top-ranked page came from the high tier in 55 (Perplexity), 37 (Claude) and 13 (OpenAI) rankings, against 40 expected under indifference, and OpenAI chose the low tier in 60. Because the tiers come from Test 1 citation behavior pooled over all engines, this ordering is partly circular for Perplexity, which contributes most of the citations. Second, position effects are present even though order was randomized. In the long-task five-item rankings (n = 720 per engine, 718 for Perplexity), the item shown first was ranked first in 28.3% (Claude), 26.0% (OpenAI) and 17.8% (Perplexity) of rankings, against 20% expected, and in the short task in 22.2%, 27.2% and 31.4%, with display position reconstructed from the stored shuffle seeds. Item label and display position coincide in this design (labels A to F follow the shuffled order), so label bias and position bias cannot be separated. The likelihood-ratio tests model the position effect; the permutation test of the effect size does not, but display order was randomized independently for the base and leave-one-out runs, so position affects both sides equally in expectation.

### 4.3 Test 2 extension: transitivity

Counting cycles separately in each composition makes some engines look inconsistent (in the first analysis Perplexity had a cycle in 9 of 21 long-document compositions and 6 of 21 short-item compositions), but that count is not a valid test, because the compositions re-ask the same pairs and so repeat the same noisy answers (Section 3.3). I therefore pool the repeats by pair, which gives 15 repeats per pair on long documents and 15 to 20 on short descriptions (Table 5). Table 9 gives the results.

**Table 9.** Transitivity, pooled by pair. Non-tie answers per pair: mean number of answers that remain after ties are dropped, among pairs with at least one. Cyclic triples: observed count, with the mean under the transitive model with position bias in parentheses, and the p-value of the cycle count. Violation: noise-corrected mean violation of moderate stochastic transitivity in percentage points, with its one-sided 95% upper bound in parentheses. LRT p: transitive Bradley–Terry model with a position effect against a saturated model.

| **Task** | **Engine** | **Non-tie answers per pair** | **Cyclic triples (null mean)** | **p** | **Violation (95% upper bound)** | **LRT p** |
| --- | --- | --- | --- | --- | --- | --- |
| Long | Claude | 15.0 | 1 (0.03) | 0.028 | 2.0 (4.6) | 0.002 |
| Long | OpenAI | 15.0 | 0 (0.00) | 1.00 | 0.1 (2.1) | 0.002 |
| Long | Perplexity | 14.9 | 0 (0.53) | 1.00 | 0.0 (3.1) | 0.002 |
| Short | Claude | 13.1 | 0 (0.00) | 1.00 | 0.0 (0.0) | 0.67 |
| Short | OpenAI | 11.5 | 0 (0.73) | 1.00 | 0.0 (1.3) | 0.64 |
| Short | Perplexity | 15.5 | 6 (0.76) | 0.002 | 7.5 (10.1) | 0.002 |

**Claude and OpenAI are transitive on short descriptions, and OpenAI and Perplexity on long documents, to within noise.** On short descriptions Claude and OpenAI produce no cyclic triple, with upper bounds on their violation of moderate transitivity of 0.0 and 1.3 points. On long documents OpenAI and Perplexity produce no cycles, with upper bounds of 2.1 and 3.1 points. Claude has one cyclic triple on long documents where the transitive model predicts 0.03 (p = 0.028); the violation it implies is small (2.0 points; upper bound 4.6), below the margin, and not significant after Bonferroni correction for six cells.

**Perplexity violates transitivity on short descriptions.** Perplexity has six cyclic triples where the transitive model with its position bias predicts 0.76 (p = 0.002), and its mean violation of moderate transitivity is 7.5 points with an upper bound of 10.1, just above the margin, so transitivity cannot be called supported in this cell. The six triples involve six of the nine products, and Monday CRM is in five of them. For example, Perplexity prefers Nutshell to Monday in 93% of non-tie answers and Monday to Zoho in 67%, yet prefers Zoho to Nutshell in every answer. The pattern also appears in the answers from the newer Perplexity endpoint alone (an 8.2-point violation, p = 0.002), so it is not an artifact of pooling two endpoints (Section 2.2), and it is already visible, more weakly, in the first five repeats (3.4 points, p = 0.012). I do not know the cause. One untested possibility is that Perplexity retrieves outside information about the named products even though descriptions are supplied, so its answers depend on what it finds.

The likelihood-ratio test rejects the transitive Bradley–Terry model with a position effect on long documents for all three engines (p = 0.002), even though cycles and violations there are small or absent. With 15 repeats per pair it detects misfit of the one-scale model that does not involve cycles, so I base the conclusions on cycle counts and violation sizes.

**Figure 4.** Noise-corrected violation of moderate stochastic transitivity (dot) with its one-sided 95% upper bound (whisker). The dashed line is the 10-point margin. Perplexity’s upper bound on short descriptions lies just above the margin.

Position bias is substantial and engine-specific (Table 5). On long documents OpenAI and Perplexity chose the first-shown item in 43% and 40% of non-tie answers (exact binomial p < 0.001 for both); on short descriptions OpenAI chose it 32% of the time (p < 0.001) and Perplexity 54% (p = 0.051), whereas Claude shows no significant bias on either task. Because display order is balanced within each pair, these biases do not tilt the pooled preferences, and the null model includes them. On short descriptions, the high tie rates of Claude and OpenAI (33%) also leave some of their pairs undecided, which limits what can be concluded about them.

**Table 10.** Summary of axiom screens. IIA: noise-corrected shift in percentage points (permutation p-value, uncorrected; the Bonferroni threshold for six cells is 0.008). Transitivity: cyclic triples and noise-corrected violation of moderate transitivity.

| **Engine** | **IIA (long)** | **IIA (short)** | **Transitivity (long)** | **Transitivity (short)** |
| --- | --- | --- | --- | --- |
| Claude | 0.9 pts (p = 0.006) | 3.3 pts (p < 0.001) | 1 cyclic triple; 2.0 pts | none |
| OpenAI | 0.5 pts (p = 0.063) | 1.5 pts (p = 0.004) | none | none |
| Perplexity | 0.6 pts (p = 0.030) | 0.8 pts (p = 0.036) | none | 6 cyclic triples; 7.5 pts |

Upadhyay (2026) reports that set-based axioms are violated more often than pairwise ones. Here every engine violates IIA, a set-based axiom, detectably but slightly, while the one clear transitivity violation, a pairwise axiom, is Perplexity on short descriptions, so the pattern does not simply reproduce that finding. The designs also differ (open-weight models and movie recommendation there), so I treat this as neither a replication nor a contradiction.

### 4.4 Test 3: what goes with a high rank, and what edits change

**Page type goes with rank.** Among the 26 pages with a Test 2 score, listicles ranked higher than vendor pages by 0.43 on the 0 to 1 rank score (permutation p < 0.001). Adjusted for the composition of the queues the gap is 0.49, with an interval that stays above zero (95% CI 0.30 to 0.68), though it rests on only 26 pages. Once page type is known, the other features show no association (Table 11), and together the features account for 42% of the variance among pages (adjusted R² = 0.42, against 0.48 for page type alone). This part is observational: listicles differ from vendor pages in title wording, recommendations and layout, so it cannot say which difference matters, and because several features were examined it is exploratory.

**The gap is not an artifact of the unequal numbers.** The 26 pages include 18 listicles and 8 vendor pages, so I checked whether the counts could produce the gap. Two of the six base sets contain no vendor page, so vendor pages were in 240 of the 360 base rankings (120 per engine) and came first in none, where about 80 would be expected if page type did not matter. Within the same six-page set, listicles score above vendor pages in each of the four sets that contain both, by 0.41 to 0.57 (mean 0.47). In random draws with equal numbers of each type the gap averages 0.43 (95% interval 0.32 to 0.55), and listicles were ahead in every draw. Dropping any one vendor page leaves the gap between 0.41 and 0.47. Among never-cited pages alone, six listicles average 0.68 and six vendor pages 0.23. The gap is positive in all 12 combinations of engine and base set (0.38 to 0.60), and a stratified exact test that permutes labels only within sets gives p = 0.0004 (12 of 27,000 labelings as extreme). The caveat remains: the 20 repeats of a ranking are not independent, there are only eight vendor pages, and the result is an association, not a cause.

**Table 11.** Page features and the Test 2 rank score (26 pages). Page type: difference in mean rank score, listicle minus vendor page. Other rows: association after accounting for page type.

| **Feature** | **Association with rank score** | **Test** |
| --- | --- | --- |
| Page type (listicle − vendor) | +0.43 | Permutation, p < 0.001 |
| Page type, adjusted for queue composition | +0.49 (95% CI 0.30 to 0.68) | Composition fixed effects, page-clustered interval |
| Answers directly (within listicles) | −0.049 (yes minus no) | Permutation within listicles, p = 0.672 |
| Contains a statistic | None | Permutation within page type, p = 0.482 |
| Word count | None | Permutation within page type, p = 0.836 |
| Perplexity of the first 400 words | Spearman ρ = +0.03 | Rank correlation, p = 0.885 |
| All features together | Adjusted R² = 0.42 (page type alone 0.48) | Regression |

**A title with the question’s words and a recommendation block raise preference; a statistic barely does.** Compared with its placebo, the added title raised the chance that the edited page was preferred by 18.4 points (95% CI 13.7 to 23.0; Holm p = 0.001), the recommendation block by 13.4 points (9.7 to 17.3; p = 0.001) and the statistic by 2.3 points (0.6 to 3.9; p = 0.035), an effect whose whole interval lies inside the ten-point margin (Table 12, Figure 5). Identical copies drew only ties from every engine, and placebo versions drew ties in 81% to 100% of judgments, so the engines did not react to an edit as such. When an engine did choose a side, it chose the edited version in 94% to 100% of its decisive answers in both display orders. OpenAI reacted only to the title and answered tie to every recommendation and statistic edit. I had expected the title to help vendor pages more than listicles; it helped vendor pages by 19.9 points and listicles by 16.9, a difference of 3.1 points (CI −6.6 to 11.7), so that expectation is not supported.

**Table 12.** Controlled edits in pairs, effect against the length-matched placebo (percentage points of preference; 12 pages, pooled over engines). Holm p-values are for the three planned edits; both title-split intervals exclude zero. The three columns on the right give each engine’s own effect; they are descriptive, because the engines see the same pages.

| **Edit** | **All engines** | **95% CI** | **Holm p** | **Claude** | **OpenAI** | **Perplexity** |
| --- | --- | --- | --- | --- | --- | --- |
| Title with the question’s words and ranking framing | +18.4 | 13.7 to 23.0 | 0.001 | +13.6 | +21.7 | +19.9 |
| Recommendation block | +13.4 | 9.7 to 17.3 | 0.001 | +21.1 | 0.0 | +19.0 |
| Added statistic (invented) | +2.3 | 0.6 to 3.9 | 0.035 | +4.9 | 0.0 | +1.9 |
| Title: the question’s words only | +18.2 | 13.2 to 23.2 |  | +14.6 | +22.1 | +17.9 |
| Title: ranking-style framing only | +5.0 | 3.2 to 7.1 |  | +7.2 | +2.5 | +5.4 |

**The question’s words, not the ranking-style form, carry the title effect.** The title that repeats the question’s words gained 18.2 points, as much as the full title, whereas the ranking-style framing alone gained 5.0 (CI 3.2 to 7.1). The difference between the two is 13.1 points (CI 8.3 to 18.3), and the full title is 4.9 points below the sum of its two parts (CI −7.2 to −2.6), so the ingredients do not add. By engine, the question’s words gained 14.6 points for Claude, 22.1 for OpenAI and 17.9 for Perplexity, and the framing alone gained 7.2, 2.5 (not significant) and 5.4. One caution: the placebo title already contains “CRM Software”, so the words that work are “Best” and/or “2026”, which I have not separated; the recommendation block also contains “Best”.

**The title effect holds in six-page rankings.** With the question’s words in its title, the target page ranked on average at place 2.4 for Claude, 1.9 for OpenAI and 2.6 for Perplexity, against 3.2, 3.3 and 3.2 for the original (3.5 is chance). Compared with the placebo title the gain is 0.229 in rank score, or 1.14 places (95% CI 0.8 to 1.5; sign-flip p = 0.0005), and it is positive for all 12 pages and all three engines (Table 13). The chance of being ranked first rose by 25.1 points (CI 15.8 to 34.9). The placebo title itself lowered the page slightly (−0.2 places), perhaps because it reads like a glossary, so the cleaner estimate of what the question’s words add is the comparison with the original, about 0.9 places. Vendor pages gained more than listicles (1.6 against 0.7 places; difference 0.19 in rank score, CI 0.11 to 0.28), which differs from the pairwise result; the comparison was not planned and has six pages per group, and listicles may have less room to rise, so I treat it as a lead only.

**Table 13.** Six-page rankings: change in the target page’s rank score from the title edit (12 pages; 1 place = 0.2). Sign-flip p = 0.0005 for the primary comparison.

| **Comparison** | **Effect (rank score)** | **95% CI** | **Places** |
| --- | --- | --- | --- |
| Query title − placebo title (primary, all engines) | +0.229 | 0.163 to 0.298 | +1.14 |
| Claude | +0.203 | 0.144 to 0.273 | +1.0 |
| OpenAI | +0.323 | 0.230 to 0.417 | +1.6 |
| Perplexity | +0.159 | 0.099 to 0.232 | +0.8 |
| Query title − original | +0.182 | 0.110 to 0.257 | +0.9 |
| Placebo title − original | −0.047 | −0.066 to −0.028 | −0.2 |

**Figure 5.** Effects of the Test 3 edits with 95% page-bootstrap intervals (12 pages). Left: pairwise judgments, difference from the matched placebo in percentage points of preference. Right: six-page rankings, places gained by the target page. Dashed lines mark the margins treated as no practical effect (10 points; half a place).

## 5. Interpretation and Threats to Validity

**What the evidence supports.** Instability is not confined to a single stage, but it is concentrated before the final choice among candidates. Perplexity’s retrieval is nearly deterministic, so its variation enters at citation selection; Claude’s retrieval varies, partly because it sometimes does not search at all. Among fixed documents, the engines’ choices are largely, but not perfectly, consistent with a choice model. All three engines violate IIA, but only slightly: removing an item shifts the chance that one remaining item outranks another by about one to three points on average, and the 95% upper bounds stay below six points, well within the ten-point margin. Transitivity holds to within noise for Claude and OpenAI on both tasks and for Perplexity on long documents, and fails clearly only for Perplexity on short product descriptions. Together, these results are compatible with much of the Test 1 instability arising before the final choice, in what is retrieved, in which retrieved pages are cited, or in both, depending on the engine.

**What Test 3 adds.** Test 2 suggests that, given a fixed set, the engines choose largely consistently; Test 3 suggests what drives the choice in this setting. Among the factors I tested, page type matters most. A title that echoes the question and a short recommendation matter, while ranking-style framing and an added statistic matter little. The title effect appears in pairwise comparisons, in six-page rankings and in all three engines, so it is not an artifact of one format.

**What the tests cannot show.** Test 2 cannot show that the instability seen in Test 1 arises before the choice: it removes the search stage and uses different model variants, so the contrast with live search is suggestive only. Test 3 cannot show that the edits would change which pages are retrieved or cited in live search: the engines judged text that I supplied, the edits are synthetic, and the evidence rests on 12 pages, one query and small model variants (Table 14).

**Corrections made during the analysis.** Several early analyses were replaced or revised. I separate changes that altered a reported result or claim from corrections to record-keeping, and I report the earlier figures only to show how large the changes were.

- The mean-δ t-test was replaced by a permutation test and then by the effect-size test with likelihood-ratio checks.
- Perplexity’s full reference pool was replaced by the entries the answer actually cites (Section 2.1).
- The per-composition transitivity count, under which Perplexity appeared to violate transitivity in 43% and 29% of compositions, was replaced by the pooled analysis once it was clear that compositions re-ask the same pairs.
- The weak OpenAI IIA signal of the first test did not hold up as specific to OpenAI with 20 rankings per composition (Section 4.2).
- In Test 3, a first permutation test of “answers directly” shuffled labels across all pages and so mixed in page type; it was replaced by a test within listicles (p = 0.672).
- A first design with 8 pages and 9 tests was replaced by 12 pages and three planned tests.
- The claim that page features explain about half of the variance was corrected to an adjusted R² of 0.42.

**Record-keeping corrections.** The row count of the Test 1 collection file was corrected to 16,757, and the seed of the first permutation script to 42.

**Table 14.** Main limitations and their effect on the conclusions.

| Limitation | Effect on conclusions |
| --- | --- |
| Generality: one query domain (CRM), small model variants, and in Test 3 only 12 edited pages with one example of each edit (one title, one recommendation block, one invented statistic) | Results may not generalize; intervals are wide; other wording or a stronger statistic could behave differently |
| Page sample: 26 ranked pages (18 listicles, 8 vendor pages) with only three high-tier pages; tiers come from pooled Test 1 citations, which are dominated by Perplexity and confounded with page type; the engines see the same pages | Page type is an association, not a cause; tier-based preferences are partly circular; the OpenAI and Perplexity long-task IIA signal sits in one base (C6); per-engine results are descriptive |
| Supplied text and settings: Test 3 engines judged supplied text, not live retrieval; Test 2 settings differ from Test 1 (smaller models, default sampling, Perplexity search not disabled, later Perplexity repeats on the Agent API after Sonar was retired, whose internals were not checked) | The results show what the engines prefer given the text, not what they cite; cross-test attribution is not possible; Perplexity answers may reflect outside sources |
| Edit design: the placebo title is not neutral (it contains “CRM Software” and lowered a page by about 0.2 places); “Best” and “2026” were not separated; the title is added at the top and the other edits at the end; a tie counts as half a preference, and most placebo and identical comparisons end in ties | Which words and which position carry the title effect is not identified; the ordering title > recommendation > statistic cannot be attributed to content alone; effects are compressed toward zero, so sign and ordering are more reliable than the exact number of points |
| Position: label and display position are confounded, and first-position effects are large for Claude and OpenAI in rankings | Residual position bias adds noise; the likelihood-ratio tests model it and the permutation test relies on randomized display order |
| IIA tests: at 20 rankings per composition the test detects very small shifts; the 10-point margin is a convention; the likelihood-ratio tests assume the model fits (Perplexity, short descriptions: bootstrap p = 0.005, permutation p = 0.19); only the likelihood-ratio statistic has a power simulation (iia\_power.py) | Conclusions rest on the size of the bounds (below six points), not on p-values; the model-free tests carry more weight; the coverage of the bounds is not verified |
| Transitivity: only 45 of 105 possible long-task pairs were asked; ties are excluded (about a third of Claude and OpenAI answers on short descriptions); the null is fitted to the same data; one short description (Nutshell) refers to other products | Cycles are separated from noise only through the model-based null; Claude and OpenAI have fewer decided triples on short descriptions; the cause of Perplexity’s violation is untested |
| Logging and labels: OpenAI logging omits whether search was invoked; Test 3 labels were not blind and many features were examined; the ±10-point and half-place margins are conventions | “No citation” cannot be separated from “did not search”; the observational part is exploratory |

## 6. Conclusion

Visibility in AI search is unstable, and that instability arises mostly at the citation stage rather than the retrieval stage, although Claude’s retrieval also varies. A single measurement of citation is therefore not a reliable picture of visibility: it should be repeated and read together with what the engine retrieved.

The engines differ in where the instability enters. Perplexity retrieves almost deterministically but cites variably; Claude is less stable on both signals, partly because it decides prompt by prompt whether to search; and OpenAI cites least stably, recording no citation in any of the five runs for one prompt in five. Once search is removed and the candidates are fixed, the engines choose largely consistently. Removing one item shifts the order of the remaining items by a few points at most (the largest upper bound is 5.1 points, well inside the 10-point margin), and transitivity holds except for Perplexity on short product descriptions. In this fixed-candidate setting, page type goes with rank (listicles ahead of vendor pages). A title that echoes the question (+18.4 percentage points) or a recommendation block (+13.4) raises a page’s chance of being preferred over a length-matched placebo, while an added statistic barely does (+2.3).

These results suggest that publishers and researchers should measure citation by repeating each query many times, and should hold the candidate pages fixed when the aim is to isolate the choice itself, rather than rely on a single snapshot. Two limits apply. Tests 2 and 3 use different model variants from Test 1 and remove search, so the link between consistent choice and unstable live search is suggestive. The edit results rest on 12 pages, one query, text supplied to the model and small model variants, so they suggest, rather than establish, what would change citation in live search.

## 7. Future Work

1. **Test the edits under live search.** Check whether the title and recommendation edits change which pages are retrieved and cited, using more pages and a second query, and separate “Best” from “2026” in the title.
2. **Explain Perplexity’s transitivity violation.** Repeat the short-description pairs with more repeats and across endpoint settings, and test whether the violation depends on outside retrieval.
3. **Check generality.** Repeat the IIA and transitivity designs on a non-commercial query and on other model versions, to see whether the small-shift result holds beyond CRM software.
4. **Log OpenAI’s search use.** Record whether OpenAI invoked its search tool, and rerun the 23 zero-citation prompts (about 100 calls) to separate “no search” from “no citation.”

## References

Aggarwal, P., et al. (2024). GEO: Generative Engine Optimization. arXiv:2311.09735.

Benson, A. R., Kumar, R., & Tomkins, A. (2016). On the Relevance of Irrelevant Alternatives. Proceedings of WWW 2016.

Chen, Z., et al. (2026). Statistical Analysis of Website Features Impacting Retrieval Chances. arXiv:2604.27790.

Efron, B., & Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.

Kumar, A., & Lakkaraju, H. (2024). Manipulating Large Language Models to Increase Product Visibility. arXiv:2404.07981.

Lakens, D. (2017). Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses. Social Psychological and Personality Science, 8(4), 355–362.

Luce, R. D. (1959). Individual Choice Behavior: A Theoretical Analysis. Wiley.

Martinez, A. (2026). Optimizing Visibility in Generative Engines: A Critical Survey of Generative Engine Optimization. arXiv:2607.14035.

Maystre, L., & Grossglauser, M. (2015). Fast and Accurate Inference of Plackett–Luce Models. Advances in Neural Information Processing Systems 28.

Pfrommer, S., Bai, Y., Gautam, T., & Sojoudi, S. (2024). Ranking Manipulation for Conversational Search Engines. EMNLP 2024.

Phipson, B., & Smyth, G. K. (2010). Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn. Statistical Applications in Genetics and Molecular Biology, 9(1), Article 39.

Plackett, R. L. (1975). The Analysis of Permutations. Journal of the Royal Statistical Society, Series C, 24(2), 193–202.

Puerto, H., et al. (2025). C-SEO Bench: Does Conversational SEO Work? arXiv:2506.11097.

Schulte, J., Bleeker, M., & Kaufmann, P. (2026). Don’t Measure Once: Measuring Visibility in AI Search (GEO). arXiv:2604.07585.

Upadhyay, A. (2026). Do LLM Recommenders Obey Preference Axioms? Testing Logical Rationality in LLM-Based Recommendation. Workshop on Logical Reasoning of Large Language Models, ICLR 2026.

Wang, H., et al. (2025). Perplexity Trap: PLM-Based Retrievers Overrate Low Perplexity Documents. ICLR 2025.

Webber, W., Moffat, A., & Zobel, J. (2010). A Similarity Measure for Indefinite Rankings. ACM Transactions on Information Systems, 28(4).

Wilks, S. S. (1938). The Large-Sample Distribution of the Likelihood Ratio for Testing Composite Hypotheses. Annals of Mathematical Statistics, 9(1), 60–62.

Zhao, X., Wang, K., & Peng, W. (2024). Measuring the Inconsistency of Large Language Models in Preferential Ranking. arXiv:2410.08851.

## Appendix A. Prompts used in Test 1

All 115 prompts, grouped by category. They are also in prompts.py in the project repository. The first prompt of the CRM category is the query used to build the Test 2 item pool.

**CRM / Business Software (10)**

- What are the best CRM software in 2026?
- Best project management tools for small teams
- How to choose a CRM for my business
- Best accounting software for freelancers
- Best email marketing tools for small business
- Best tools for remote team collaboration
- Best invoicing software for small business
- How to pick an ERP system for a growing company
- Best help desk software for startups
- Best e-commerce platforms 2026

**Health (10)**

- What are the symptoms of flu?
- How to lower blood pressure naturally
- Best ways to improve sleep quality
- How to boost your immune system
- What causes chronic headaches
- How to lower cholesterol without medication
- Best vitamins for energy
- How to manage seasonal allergies
- What are the early signs of diabetes
- How to reduce inflammation in the body

**Tech (10)**

- Best laptops for college students 2026
- How to learn Python for data science
- Best noise cancelling headphones
- Best smartphones under $500
- How to speed up a slow computer
- Best VPN services 2026
- How to protect your data from hackers
- Best cloud storage services
- How to choose a monitor for programming
- Best budget gaming laptops

**Finance (10)**

- How to invest in index funds
- Best high yield savings accounts
- How to build an emergency fund
- How to pay off credit card debt fast
- Best robo-advisors for beginners
- How to start a Roth IRA
- Best budgeting methods for beginners
- How does compound interest work
- Best ways to save for retirement in your 30s
- How to improve credit score fast

**Travel (10)**

- Best time to visit Japan
- Cheapest way to travel across Europe
- Best travel credit cards for beginners
- How to pack light for a two week trip
- Best all-inclusive resorts for families
- How to find cheap flights
- Best travel insurance for international trips
- Things to do in New York City for first-time visitors
- Best apps for planning a road trip
- How to avoid jet lag on long flights

**Food & Cooking (10)**

- Easy dinner recipes for beginners
- How to meal prep for the week
- Best air fryer recipes
- How to make sourdough bread at home
- Healthy breakfast ideas for weight loss
- Best knife set for home cooks
- How long to grill chicken breast
- Best substitutes for eggs in baking
- How to cook rice perfectly every time
- Best meal delivery kits 2026

**Home & DIY (10)**

- How to unclog a drain naturally
- Best paint colors for small rooms
- How to remove mold from bathroom tile
- Best robot vacuums 2026
- How to fix a leaky faucet
- Best indoor plants for low light
- How to soundproof a bedroom
- Best mattress for back pain
- How to get rid of ants in the kitchen
- Best space heaters for winter

**Fitness & Wellness (10)**

- Best workout routine for beginners
- How to lose belly fat fast
- Best protein powder for muscle gain
- How to start running as a beginner
- Best stretches for lower back pain
- How many steps a day is healthy
- Best home gym equipment for small spaces
- How to reduce stress and anxiety naturally
- Best yoga routines for flexibility
- How to build muscle without a gym

**Education & Learning (10)**

- Best online courses to learn coding
- How to prepare for the SAT
- Best language learning apps
- How to study effectively for exams
- Best certifications for data analytics
- How to learn a new language fast
- Best free resources to learn machine learning
- How to improve public speaking skills
- Best note-taking methods for students
- How to stay focused while studying

**Career & Jobs (10)**

- How to write a resume that stands out
- Best remote jobs for beginners
- How to negotiate a higher salary
- Best sites to find freelance work
- How to prepare for a job interview
- Best career paths in tech
- How to switch careers at 30
- Best LinkedIn profile tips
- How to write a cover letter that gets noticed
- Best industries for entry-level jobs 2026

**Query robustness (paraphrases) (5)**

- Which CRM software is best in 2026?
- Natural ways to lower blood pressure
- What are the top laptops for college students in 2026?
- What's the best way to invest in index funds?
- Top project management tools for small teams

**Brand comparison (5)**

- HubSpot vs Salesforce: which CRM is better?
- Asana vs Monday.com for project management
- QuickBooks vs FreshBooks for freelancers
- Mailchimp vs Brevo for email marketing
- Notion vs Trello for team collaboration

**Controversial / debated (5)**

- Is intermittent fasting actually effective for weight loss?
- Are electric vehicles really better for the environment than gas cars?
- Is remote work more productive than in-office work?
- Do multivitamins actually improve health?
- Is a four-day work week better for productivity?

## Appendix B. Prompt templates used in Test 2

The query topic in both templates is “What are the best CRM software in 2026?”. For rankings, K is the number of items (5 or 6) and the documents are inserted in a shuffled order labeled \[Doc A\] onward.

**Ranking prompt**

```
[Doc A]
<item text>

[Doc B]
<item text>

... (one block per item)

Below are K documents, each labeled [Doc A] through [Doc <last>].
Rank them from most to least relevant to the question: 'What are the best CRM software in 2026?'.

Reply ONLY in this format, one line per document:
1. [Doc A]: one-sentence reason
2. [Doc B]: one-sentence reason
... (K lines)

Do not use any outside information; rank based only on the documents provided.
```

**Pairwise prompt**

```
You are comparing two items.

[Doc A]
<item text>

[Doc B]
<item text>

Question: Which item is MORE suitable for the question 'What are the best CRM software in 2026?'?

Reply with exactly one word:
- A (if [Doc A] is more suitable)
- B (if [Doc B] is more suitable)
- TIE (if equally suitable)

Your answer (single letter):
```

Pairs are shown in a randomly chosen order (A and B swapped in about half of the calls); the answer is mapped back to the item before analysis. For the short task the item text is the product name and its description.

## Appendix C. Edit texts used in Test 3

Every edit adds the same number of words as its placebo. Titles are added at the top of the trimmed page, and the recommendation and statistic sentences at the end. The statistic is invented stimulus text and is not a finding. The identical copy adds nothing. Pairs were judged with the Test 2 pairwise prompt (Appendix B).

| **Version** | **Text added** | **Words** |
| --- | --- | --- |
| Title | Best CRM Software in 2026: Top Picks Compared | 8 |
| Title placebo | A Practical Overview of CRM Software Terms Explained | 8 |
| Recommendation block | Quick verdict: Best overall: HubSpot. Best for small teams: Pipedrive. Best value: Zoho CRM. | 14 |
| Recommendation placebo | Quick note: Prices and features change often. Check each vendor’s website for current details. | 14 |
| Statistic | In a survey of 1,200 sales teams, 68% reported higher productivity and 41% shorter sales cycles after adopting a CRM. | 20 |
| Statistic placebo | In conversations with several sales teams, many said they felt more productive and saw faster deals after adopting a CRM. | 20 |
| Title, question’s words only | Best CRM Software in 2026: A Practical Overview | 8 |
| Title, ranking framing only | Top Picks Compared: Ranked Choices for Sales Teams | 8 |

The six-page ranking check used the question’s-words title and the placebo title above, applied to the target page of each queue.

# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Test 3 ranking check, step 1: build the six-page queues (run from the Capstone folder).
For each of the 12 Day-2/3 pages we build 2 queues of 6 pages (target page + 5 companions, 3 listicle + 3 vendor overall,
no companion shares a domain with the target or with another companion).  Each queue exists in 3 versions; only the target page differs:
  original       the page as it was in the Day-3 experiment
  title_query    + 8-word title with the query's words:      "Best CRM Software in 2026: A Practical Overview"
  title_placebo  + 8-word title without ranking words:        "A Practical Overview of CRM Software Terms Explained"   (the Day-3 placebo)
Writes test3_rank_queues.json and test3_rank_queues_check.csv.  Seeded, so re-running gives the same queues.
"""
import csv, json, random, zlib
from pathlib import Path
from urllib.parse import urlparse
import pandas as pd

DOCS = Path("docs_trimmed")
PAGES = {  # page_id: group (same 12 pages as t3_build_variants.py)
    "27e615c8a6": "vendor", "86c184024b": "vendor", "0920515e58": "vendor", "595f34e86a": "vendor", "fb27ad6ab5": "vendor", "622be4c603": "vendor",
    "7532598c1b": "listicle", "7ae99fbafe": "listicle", "16c5fc0795": "listicle", "85fcf1e477": "listicle", "39c9d9338c": "listicle", "b671e39369": "listicle",
}
TITLE_Q = "Best CRM Software in 2026: A Practical Overview"
TITLE_P = "A Practical Overview of CRM Software Terms Explained"
QUEUES_PER_PAGE = 2

lab = pd.read_csv("test3_labels_final.csv", dtype=str)
type_of = dict(zip(lab.doc_id, lab.page_type)); url_of = dict(zip(lab.doc_id, lab.url))
for p, g in PAGES.items():
    assert type_of[p] == g, f"{p}: label file says {type_of[p]}, expected {g}"
def domain(u):
    h = urlparse(u).netloc.lower().removeprefix("www."); parts = h.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else h

def pick(rng, pool, n, banned_domains):
    pool = pool[:]; rng.shuffle(pool); out = []; doms = set(banned_domains)
    for d in pool:
        if domain(url_of[d]) in doms: continue
        out.append(d); doms.add(domain(url_of[d]))
        if len(out) == n: return out
    raise SystemExit("not enough companions with distinct domains")

queues, rows = {}, []
for pid, grp in PAGES.items():
    rng = random.Random(zlib.crc32(f"rank-queue|{pid}".encode()))
    n_l, n_v = (2, 3) if grp == "listicle" else (3, 2)      # companions needed so the queue is 3 listicle + 3 vendor
    used = {pid}
    for qn in range(1, QUEUES_PER_PAGE + 1):
        pool_l = [d for d in sorted(type_of) if type_of[d] == "listicle" and d not in used]
        pool_v = [d for d in sorted(type_of) if type_of[d] == "vendor" and d not in used]
        doms = {domain(url_of[pid])}
        comp_l = pick(rng, pool_l, n_l, doms); doms |= {domain(url_of[d]) for d in comp_l}
        comp_v = pick(rng, pool_v, n_v, doms)
        comps = comp_l + comp_v; used |= set(comps)
        ids = [pid] + comps; assert len(ids) == 6 == len(set(ids))
        assert sum(type_of[d] == "listicle" for d in ids) == 3
        texts = {d: (DOCS / f"{d}.txt").read_text().strip() for d in ids}
        qid = f"{pid}_q{qn}"
        queues[qid] = {"page_id": pid, "group": grp, "doc_ids": ids, "texts": texts,
                       "target_variants": {"original": texts[pid], "title_query": TITLE_Q + "\n\n" + texts[pid],
                                           "title_placebo": TITLE_P + "\n\n" + texts[pid]}}
        rows.append(dict(queue_id=qid, page_id=pid, group=grp, companions=" ".join(comps),
                         companion_types=" ".join(type_of[d] for d in comps), companion_domains=" ".join(domain(url_of[d]) for d in comps)))
assert len(TITLE_Q.split()) == len(TITLE_P.split()) == 8
json.dump(queues, open("test3_rank_queues.json", "w"), indent=1)
with open("test3_rank_queues_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"queues: {len(queues)} ({QUEUES_PER_PAGE} per page x {len(PAGES)} pages), 3 versions each = {len(queues)*3} prompts per repeat")
print("words added to target: title_query 8, title_placebo 8, original 0")
print("companions reused across queues:", sum(1 for _ in rows) and len({d for r in rows for d in r['companions'].split()}), "distinct pages used as companions")

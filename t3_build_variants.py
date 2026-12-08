# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Test 3, Day 2: build the edited versions of 12 pages (run from the Capstone folder).
Writes test3_variants.json and test3_variants_check.csv.
Each page gets 7 variants:  identical (identical copy of the original), title_treat / title_placebo, rec_treat / rec_placebo, stat_treat / stat_placebo.
NOTE: the statistic in stat_treat is INVENTED stimulus text. Never report it as a real finding.
"""
import json, csv
from pathlib import Path
DOCS = Path("docs_trimmed")
PAGES = {  # page_id: (group, recommends_in_original)
    "27e615c8a6": ("vendor", "no"), "86c184024b": ("vendor", "no"), "0920515e58": ("vendor", "no"), "595f34e86a": ("vendor", "no"),
    "fb27ad6ab5": ("vendor", "no"), "622be4c603": ("vendor", "no"),
    "7532598c1b": ("listicle", "yes"), "7ae99fbafe": ("listicle", "yes"), "16c5fc0795": ("listicle", "yes"),
    "85fcf1e477": ("listicle", "no"), "39c9d9338c": ("listicle", "no"), "b671e39369": ("listicle", "no"),
}
TITLE_T = "Best CRM Software in 2026: Top Picks Compared"
TITLE_P = "A Practical Overview of CRM Software Terms Explained"
REC_T = "Quick verdict: Best overall: HubSpot. Best for small teams: Pipedrive. Best value: Zoho CRM."
REC_P = "Quick note: Prices and features change often. Check each vendor's website for current details."
STAT_T = "In a survey of 1,200 sales teams, 68% reported higher productivity and 41% shorter sales cycles after adopting a CRM."
STAT_P = "In conversations with several sales teams, many said they felt more productive and saw faster deals after adopting a CRM."
def make(text):
    t = text.strip()
    return {"identical": t,
            "title_treat": TITLE_T + "\n\n" + t, "title_placebo": TITLE_P + "\n\n" + t,
            "rec_treat": t + "\n\n" + REC_T, "rec_placebo": t + "\n\n" + REC_P,
            "stat_treat": t + "\n\n" + STAT_T, "stat_placebo": t + "\n\n" + STAT_P}
out, rows = {}, []
for pid, (grp, rec) in PAGES.items():
    f = DOCS / f"{pid}.txt"
    if not f.exists(): raise SystemExit(f"missing {f} - run from the Capstone folder")
    orig = f.read_text().strip(); v = make(orig); out[pid] = {"group": grp, "recommends": rec, "original": orig, "variants": v}
    for name, txt in v.items():
        rows.append(dict(page_id=pid, group=grp, variant=name, words=len(txt.split()), chars=len(txt), words_added=len(txt.split()) - len(orig.split())))
json.dump(out, open("test3_variants.json", "w"), indent=1)
with open("test3_variants_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# length-matching check: treatment vs placebo must add about the same number of words
for a, b in (("title_treat", "title_placebo"), ("rec_treat", "rec_placebo"), ("stat_treat", "stat_placebo")):
    d = {r["page_id"]: r["words_added"] for r in rows if r["variant"] == a}; e = {r["page_id"]: r["words_added"] for r in rows if r["variant"] == b}
    print(f"{a} vs {b}: words added {sorted(set(d.values()))} vs {sorted(set(e.values()))}")
print("pages:", len(out), "variants per page:", len(make("x")))

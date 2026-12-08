# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Test 3 follow-up: split the title edit into its two ingredients (run from the Capstone folder, after t3_build_variants.py).
Writes test3_variants_title.json with 2 NEW variants per page (same 12 pages):
  title_query : the query's own words, no ranking words      "Best CRM Software in 2026: A Practical Overview"   (8 words)
  title_frame : listicle/ranking framing, none of the query's words   "Top Picks Compared: Ranked Choices for Sales Teams"   (8 words)
The full title (title_treat) and the matched placebo (title_placebo) are already in the Day 3 data, so they are not re-collected.
"""
import json
V = json.load(open("test3_variants.json"))
Q = "Best CRM Software in 2026: A Practical Overview"; F = "Top Picks Compared: Ranked Choices for Sales Teams"
out = {p: {"group": i["group"], "recommends": i["recommends"], "original": i["original"],
           "variants": {"title_query": Q + "\n\n" + i["original"], "title_frame": F + "\n\n" + i["original"]}} for p, i in V.items()}
assert len(Q.split()) == len(F.split()) == len(V[next(iter(V))]["variants"]["title_treat"].split("\n\n")[0].split()) == 8
json.dump(out, open("test3_variants_title.json", "w"), indent=1)
print("pages:", len(out), "| new variants per page: 2 | words added: 8 each (same as full title and placebo)")

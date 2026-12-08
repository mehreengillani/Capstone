# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
# build_compositions_long_extra.py
# Adds THREE new long-task bases (C4, C5, C6) built from the UNUSED documents in docs_trimmed/.
# Same design as build_compositions.py: each base = 2 high + 2 low + 2 never-cited docs, 1 base + 6 leave-one-out rows.
#  - the 3 high-tier docs are the only ones that exist, so the same three high pairs are reused (C4=H0,H1  C5=H1,H2  C6=H0,H2)
#  - low tier: only 5 unused docs exist -> C4 and C5 get 2 fresh each, C6 gets 1 fresh + 1 low doc already used in an original base
#  - never-cited: 6 fresh docs sampled at random (seed 43)
# Writes test2_compositions_long_extra.json (new bases only) and test2_compositions_long_all.json (original + new).
import json, os, random
from pathlib import Path
DOCS = Path("docs_trimmed"); SEED = 43
metas = [json.loads((DOCS / f).read_text()) for f in sorted(os.listdir(DOCS)) if f.endswith(".meta.json")]
for m in metas: m["tier"] = "never_cited" if m["n_citation"] == 0 else "low" if m["n_citation"] <= 3 else "high"
orig = json.loads(Path("test2_compositions.json").read_text())
used = {d for c in orig for d in c["doc_ids"]}
by = {m["doc_id"]: m for m in metas}
# the three high docs in the pattern used by the original bases
c1 = next(c for c in orig if c["composition_id"] == "C1_base"); c2 = next(c for c in orig if c["composition_id"] == "C2_base")
H0, H1 = [d for d, t in zip(c1["doc_ids"], c1["doc_tiers"]) if t == "high"]
H2 = [d for d, t in zip(c2["doc_ids"], c2["doc_tiers"]) if t == "high" and d != H1][0]
high_pairs = [[H0, H1], [H1, H2], [H0, H2]]
rnd = random.Random(SEED)
low_new = sorted(m["doc_id"] for m in metas if m["tier"] == "low" and m["doc_id"] not in used); rnd.shuffle(low_new)
never_new = sorted(m["doc_id"] for m in metas if m["tier"] == "never_cited" and m["doc_id"] not in used); rnd.shuffle(never_new)
low_old = sorted(d for d in used if by[d]["tier"] == "low"); reuse = rnd.choice(low_old)
lows = [low_new[0:2], low_new[2:4], [low_new[4], reuse]]
nevers = [never_new[0:2], never_new[2:4], never_new[4:6]]
extra = []
for i in range(3):
    base_id = f"C{i+4}"; ids = high_pairs[i] + lows[i] + nevers[i]
    assert len(ids) == 6 and len(set(ids)) == 6
    print(f"{base_id}:"); [print(f"   [{by[d]['tier']:11}] {d} {by[d]['url'][:80]}") for d in ids]
    def row(cid, vt, rem, docs):
        return {"composition_id": cid, "base_composition": base_id, "variant_type": vt, "removed_doc": rem, "doc_ids": docs,
                "doc_urls": [by[d]["url"] for d in docs], "doc_tiers": [by[d]["tier"] for d in docs]}
    extra.append(row(f"{base_id}_base", "base", None, ids))
    for r in ids: extra.append(row(f"{base_id}_minus_{r}", "leave_one_out", r, [d for d in ids if d != r]))
Path("test2_compositions_long_extra.json").write_text(json.dumps(extra, indent=2))
Path("test2_compositions_long_all.json").write_text(json.dumps(orig + extra, indent=2))
print(f"wrote {len(extra)} new rows; total {len(orig)+len(extra)}")

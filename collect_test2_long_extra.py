# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
# collect_test2_long_extra.py
# Long-document IIA expansion, ALL engines, uniform design:
#   (a) ORIGINAL bases C1-C3: runs 6..20   (brings them from 5 to 20 repeats per composition)
#   (b) NEW bases C4-C6 (test2_compositions_long_extra.json): runs 1..20
# Writes test2_runs_extra.csv (or test2_runs_extra_<engine>.csv with --engine); original test2_runs.csv is untouched.
# Stable seeds (crc32), shared across engines for a given (composition, run).  Perplexity uses the Agent API (Sonar retired).
# Usage: python collect_test2_long_extra.py --dry-run | [--engine claude|openai|perplexity]
import csv, json, os, sys, time, zlib
from datetime import datetime
from pathlib import Path
import collect_test2 as c

TARGET = 20
dry = "--dry-run" in sys.argv
engines = list(c.MODELS)
if "--engine" in sys.argv: engines = [sys.argv[sys.argv.index("--engine") + 1]]
OUT = "test2_runs_extra.csv" if len(engines) > 1 else f"test2_runs_extra_{engines[0]}.csv"
FAIL = "test2_runs_extra_parse_failures.csv"
FIELDS = ["composition_id","base_composition","variant_type","removed_doc","run","engine","doc_order_seed","n_docs",
          "rank_1_doc_id","rank_2_doc_id","rank_3_doc_id","rank_4_doc_id","rank_5_doc_id","rank_6_doc_id",
          "parse_ok","parse_error","prompt_tokens","completion_tokens","raw_response","timestamp"]

def call_perplexity_agent(prompt):
    r = c.get_client("perplexity").responses.create(effort="fast", input=prompt)
    u = getattr(r, "usage", None)
    return r.output_text or "", (getattr(u, "input_tokens", 0) if u else 0), (getattr(u, "output_tokens", 0) if u else 0)
c.ENGINE_FUNCS["perplexity"] = call_perplexity_agent

def stable_seed(cid, run): return 4000 + zlib.crc32(f"{cid}|{run}".encode()) % 10000

orig = json.loads(Path("test2_compositions.json").read_text())
new = json.loads(Path("test2_compositions_long_extra.json").read_text())
plan = [(comp, range(6, TARGET + 1)) for comp in orig] + [(comp, range(1, TARGET + 1)) for comp in new]
done = c.load_done(OUT)
jobs = [(comp, run, e) for comp, runs in plan for run in runs for e in engines if (comp["composition_id"], run, e) not in done]
print(f"{len(jobs)} calls to make ({len(done)} already saved) -> {OUT}")
for e in engines: print(f"  {e}: {sum(1 for j in jobs if j[2] == e)}")
if dry: sys.exit()
need = {"claude": "CLAUDE_API_KEY", "openai": "OPENAI_API_KEY", "perplexity": "PERPLEXITY_API_KEY"}
for e in engines:
    if not os.environ.get(need[e]): sys.exit(f"{need[e]} not set")
texts = {}
for n, (comp, run, eng) in enumerate(jobs, 1):
    cid = comp["composition_id"]; ids = comp["doc_ids"]; K = len(ids)
    for d in ids:
        if d not in texts: texts[d] = (c.DOCS_DIR / f"{d}.txt").read_text()
    seed = stable_seed(cid, run)
    prompt, lm, _ = c.build_prompt([texts[d] for d in ids], ids, seed)
    print(f"[{n}/{len(jobs)}] {cid} run {run} {eng}...", end=" ", flush=True)
    try:
        text, pt, ct = c.ENGINE_FUNCS[eng](prompt)
        labs, ok, err = c.parse_ranking(text, K)
        ranked = [lm.get(l, "") for l in labs] + [""] * (6 - len(labs))
        row = dict(composition_id=cid, base_composition=comp["base_composition"], variant_type=comp["variant_type"],
                   removed_doc=comp["removed_doc"] or "", run=run, engine=eng, doc_order_seed=seed, n_docs=K,
                   parse_ok=str(ok), parse_error=err or "", prompt_tokens=pt, completion_tokens=ct, raw_response=text,
                   timestamp=datetime.utcnow().isoformat())
        for j in range(6): row[f"rank_{j+1}_doc_id"] = ranked[j]
        c.append_row(OUT, row, FIELDS)
        if not ok: c.append_row(FAIL, row, FIELDS)
        print("OK" if ok else f"PARSE FAIL: {err}")
    except Exception as e2:
        print(f"API FAIL: {type(e2).__name__}: {e2}")
    time.sleep(0.5)
print("Done.")

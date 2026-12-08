# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
# collect_test2_short_extra.py
# EXTRA rankings for the short-item IIA test: runs 6..TARGET_RUNS for ALL engines and ALL compositions
# (uniform design, no data-dependent selection).  Writes to test2_short_runs_extra.csv (original data untouched).
# Seeds are STABLE (crc32), shared across engines for a given (composition, run), and reproducible.
#
# Usage:  python collect_test2_short_extra.py --dry-run     (counts calls, makes none)
#         python collect_test2_short_extra.py               (all engines, sequential; safe to rerun, resumes)
#         python collect_test2_short_extra.py --engine openai   (one engine; run 3 terminals in parallel to go faster)
import csv, json, os, sys, time, zlib
from datetime import datetime
from pathlib import Path
import collect_test2_short as c          # reuse prompt builder, parser, engine calls

TARGET_RUNS = 20
TARGETS = {e: ["S1", "S2", "S3"] for e in ["claude", "openai", "perplexity"]}   # 3 x 315 = 945 calls
if "--engine" in sys.argv:
    TARGETS = {e: b for e, b in TARGETS.items() if e == sys.argv[sys.argv.index("--engine") + 1]}
OUT = "test2_short_runs_extra.csv" if len(TARGETS) > 1 else f"test2_short_runs_extra_{next(iter(TARGETS))}.csv"
FAIL = "test2_short_extra_parse_failures.csv"

def call_perplexity_agent(prompt):
    """Sonar chat-completions was retired (403); the Agent API with effort="fast" is Perplexity's documented replacement."""
    cl = c.get_client("perplexity")
    r = cl.responses.create(effort="fast", input=prompt)
    u = getattr(r, "usage", None)
    pt = getattr(u, "input_tokens", 0) if u else 0
    ct = getattr(u, "output_tokens", 0) if u else 0
    return r.output_text or "", pt, ct

c.ENGINE_FUNCS["perplexity"] = call_perplexity_agent

def stable_seed(comp_id, run):
    return 3000 + zlib.crc32(f"{comp_id}|{run}".encode()) % 10000

def main():
    dry = "--dry-run" in sys.argv
    comps = json.loads(Path(c.COMPOSITIONS_FILE).read_text())
    done = c.load_done(OUT)
    jobs = [(comp, run, eng) for comp in comps for eng, bases in TARGETS.items()
            if comp["base_composition"] in bases
            for run in range(6, TARGET_RUNS + 1) if (comp["composition_id"], run, eng) not in done]
    print(f"{len(jobs)} calls to make ({len(done)} already saved)")
    for eng in TARGETS: print(f"  {eng}: {sum(1 for j in jobs if j[2]==eng)}")
    if dry: return
    for k in [{"claude":"CLAUDE_API_KEY","openai":"OPENAI_API_KEY","perplexity":"PERPLEXITY_API_KEY"}[e] for e in TARGETS]:
        if not os.environ.get(k): sys.exit(f"{k} not set")
    fields = ["composition_id","base_composition","variant_type","removed_doc","run","engine","doc_order_seed","n_docs",
              "rank_1_doc_id","rank_2_doc_id","rank_3_doc_id","rank_4_doc_id","rank_5_doc_id","rank_6_doc_id",
              "parse_ok","parse_error","prompt_tokens","completion_tokens","raw_response","timestamp"]
    for i, (comp, run, eng) in enumerate(jobs, 1):
        cid, K = comp["composition_id"], len(comp["doc_ids"])
        seed = stable_seed(cid, run)
        prompt, lm = c.build_prompt(comp["doc_ids"], comp["doc_descriptions"], seed)
        print(f"[{i}/{len(jobs)}] {cid} run {run} {eng}...", end=" ", flush=True)
        try:
            text, pt, ct = c.ENGINE_FUNCS[eng](prompt)
            labs, ok, err = c.parse_ranking(text, K)
            prods = [lm.get(l, "") for l in labs] + [""] * (6 - len(labs))
            row = dict(composition_id=cid, base_composition=comp["base_composition"], variant_type=comp["variant_type"],
                       removed_doc=comp["removed_doc"] or "", run=run, engine=eng, doc_order_seed=seed, n_docs=K,
                       parse_ok=str(ok), parse_error=err or "", prompt_tokens=pt, completion_tokens=ct,
                       raw_response=text, timestamp=datetime.utcnow().isoformat())
            for j in range(6): row[f"rank_{j+1}_doc_id"] = prods[j]
            c.append_row(OUT, row, fields)
            if not ok: c.append_row(FAIL, row, fields)
            print("OK" if ok else f"PARSE FAIL: {err}")
        except Exception as e:
            print(f"API FAIL: {type(e).__name__}: {e}")
        time.sleep(0.5)
    print("Done.")

if __name__ == "__main__":
    main()

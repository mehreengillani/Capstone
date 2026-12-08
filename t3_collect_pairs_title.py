# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
"""Test 3 follow-up: pairwise judgements, ORIGINAL page vs title_query / title_frame variants.
Run from the Capstone folder (needs collect_transitivity.py, .env keys, test3_variants.json).
  python t3_collect_pairs.py --dry-run
  python t3_collect_pairs.py --engine claude --limit 6      # smoke test first
  python t3_collect_pairs.py --engine claude                # then full run; use 3 terminals, one per engine
Design: 12 pages x 2 variants x 30 reps x 3 engines = 2,160 calls.  Rep k odd: original shown as [Doc A]; even: variant shown as [Doc A]
(exactly balanced).  Prompt, models and answer parser are the same as the Test 2 pairwise collector.  Resumes safely.
Output: test3_pairs_title_<engine>.csv
"""
import csv, json, os, sys, time
from datetime import datetime, timezone
import collect_transitivity as ct
REPS = 30
dry = "--dry-run" in sys.argv
engines = list(ct.MODELS)
if "--engine" in sys.argv: engines = [sys.argv[sys.argv.index("--engine") + 1]]
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
V = json.load(open("test3_variants_title.json"))
FIELDS = ["page_id", "group", "variant", "rep", "engine", "doc_a_role", "raw_answer", "preferred", "parse_ok", "parse_error",
          "prompt_tokens", "completion_tokens", "raw_response", "timestamp"]
def call_perplexity_agent(prompt):
    r = ct.get_client("perplexity").responses.create(effort="fast", input=prompt)
    u = getattr(r, "usage", None)
    return r.output_text or "", (getattr(u, "input_tokens", 0) if u else 0), (getattr(u, "output_tokens", 0) if u else 0)
def out_path(e): return f"test3_pairs_title_{e}.csv"
done = set()
for e in engines:
    if os.path.exists(out_path(e)):
        for r in csv.DictReader(open(out_path(e))):
            if r["parse_ok"].lower() == "true": done.add((r["page_id"], r["variant"], int(r["rep"]), r["engine"]))
jobs = [(k, p, v, e) for kk in range(1, REPS // 2 + 1) for k in (2 * kk - 1, 2 * kk) for p in V for v in V[p]["variants"] for e in engines if (p, v, k, e) not in done]
print(f"{len(V)} pages x {len(next(iter(V.values()))['variants'])} variants x {REPS} reps x {len(engines)} engine(s) = "
      f"{len(V)*len(next(iter(V.values()))['variants'])*REPS*len(engines)} calls; {len(jobs)} still to do")
if limit: jobs = jobs[:limit]
if dry: sys.exit()
need = {"claude": "CLAUDE_API_KEY", "openai": "OPENAI_API_KEY", "perplexity": "PERPLEXITY_API_KEY"}
for e in engines:
    if not os.environ.get(need[e]): sys.exit(f"{need[e]} not set")
for n, (k, p, v, e) in enumerate(jobs, 1):
    orig, var = V[p]["original"], V[p]["variants"][v]
    variant_first = (k % 2 == 0)
    a_text, b_text = (var, orig) if variant_first else (orig, var)
    prompt, _, _ = ct.build_pair_prompt("A", a_text, "B", b_text, "long", False)
    print(f"[{n}/{len(jobs)}] {p[:8]} {v} r{k} {e}...", end=" ", flush=True)
    try:
        text, pt, ctk = call_perplexity_agent(prompt) if e == "perplexity" else ct.call_engine(e, prompt)
        ans, ok, err = ct.parse_answer(text)
        if ans == "TIE": pref = "TIE"
        elif ans == "A": pref = "variant" if variant_first else "original"
        elif ans == "B": pref = "original" if variant_first else "variant"
        else: pref = ""
        row = dict(page_id=p, group=V[p]["group"], variant=v, rep=k, engine=e, doc_a_role="variant" if variant_first else "original",
                   raw_answer=ans or "", preferred=pref, parse_ok=str(ok), parse_error=err or "", prompt_tokens=pt, completion_tokens=ctk,
                   raw_response=text, timestamp=datetime.now(timezone.utc).isoformat())
        ex = os.path.exists(out_path(e))
        with open(out_path(e), "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if not ex: w.writeheader()
            w.writerow(row)
        print("OK" if ok else f"FAIL: {err}")
    except Exception as e2:
        print(f"API FAIL: {type(e2).__name__}: {e2}")
    time.sleep(0.5)
print("Done.")
